"""Prepare reviewed evidence, then run the real chatbot in paired A/B replay.

Run from the repository root. No LLM is loaded during preparation. A review
file must be explicitly approved before inference; raw artifacts are immutable.
"""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from evaluation.validate_end_to_end_dataset import (
    DATA, ROOT, SPLITS, label, load_cases, read_json, require, sha256, validate,
)

OUT = ROOT/'evaluation'/'results'/'end_to_end'
MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
EMBEDDER = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
CONFIG = {'model_name':MODEL,'embedding_model':EMBEDDER,'do_sample':False,'max_new_tokens':256,'top_k':5,'threshold':0.30,'device':'cpu'}


def write_new(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def current_commit():
    try:
        return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        return None


def fingerprint(data):
    return hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def code_hashes():
    return {str(p.relative_to(ROOT)):sha256(p) for p in sorted((ROOT/'app'/'chatbot').glob('*.py'))}


def check_catalog():
    from app.chatbot.chunking import chunk_documents
    from app.chatbot.knowledge import load_documents
    chunks=chunk_documents(load_documents())
    actual={c.chunk_id:asdict(c) for c in chunks}
    expected={c['chunk_id']:c for c in read_json(DATA/'chunk_catalog.json')}
    require(actual==expected,'Live KB differs from the frozen catalog')
    return chunks, actual


def prepare(split, output):
    """Record actual accepted context (historical context only for the pilot)."""
    validate(split)
    chunks,catalog=check_catalog()
    cases=load_cases(split)
    if split=='pilot':
        saved=read_json(ROOT/'evaluation/results/retrieval/retrieval_dev.json')
        rankings={r['query_id']:r['retrieved_chunks'] for r in saved['results']}
    else:
        from app.chatbot.retrieval import SemanticRetriever
        class RecordingRetriever(SemanticRetriever):
            def search(self,*args,**kwargs):
                self.last_ranking=super().search(*args,**kwargs)
                return self.last_ranking
        retriever=RecordingRetriever(model_name=EMBEDDER,threshold=CONFIG['threshold'])
        retriever.ingest_chunks(chunks)
    rows=[]
    for c in cases:
        c=copy.deepcopy(c)
        if split=='pilot':
            ranked=rankings[c['source_query_id']] if c['evidence_origin']=='saved_dev_retrieval' else []
            ids=c['evidence_chunk_ids'];scoremap={r['chunk_id']:r['score'] for r in ranked}
            context=[{'chunk_id':i,'score':scoremap.get(i)} for i in ids]
            elapsed=None
        else:
            start=time.perf_counter();accepted=retriever.retrieve(c['query'],top_k=CONFIG['top_k']);elapsed=time.perf_counter()-start
            ranked=[{'rank':j,'chunk_id':r.chunk.chunk_id,'score':r.score} for j,r in enumerate(retriever.last_ranking,1)]
            context=[{'chunk_id':r.chunk.chunk_id,'score':r.score} for r in accepted]
            c['evidence_origin']='live_retrieval'
        ids={r['chunk_id'] for r in context}
        historical={r['requirement_id']:r for r in c.pop('historical_requirements',[])}
        for r in c['requirements']:
            refs=r['kb_supporting_chunk_ids']
            r['kb_status']='SUPPORTED' if refs else 'UNSUPPORTED'
            if r['requirement_id'] in historical:
                old=historical[r['requirement_id']];support=old['supporting_chunk_ids']
            else:
                # A draft only: an omitted gold passage may have an alternative.
                support=refs if set(refs)<=ids else []
            r['context_status']='SUPPORTED' if support else 'UNSUPPORTED'
            r['context_supporting_chunk_ids']=support
            r['context_expected_answer']=r['expected_answer'] if support else None
        c.update(ranked_chunks=ranked,context=context,retrieval_seconds=elapsed,
                 kb_answerability=label(r['kb_status'] for r in c['requirements']),
                 context_answerability=label(r['context_status'] for r in c['requirements']),review_status='pending',review_notes='')
        rows.append(c)
    payload={'split':split,'config':CONFIG,'catalog_sha256':sha256(DATA/'chunk_catalog.json'),
             'dataset_sha256':sha256(DATA/f'end_to_end_{split}.json'),
             'question_fingerprint':fingerprint(load_cases(split)), 'commit':current_commit(),
             'code_sha256':code_hashes(), 'cases':rows}
    # Preserve evidence separately; reviewers edit ONLY the annotations copy.
    write_new(output,payload)
    print(f'Prepared {len(rows)} cases: {output}. Review before generating.')


def validate_review(raw, reviewed):
    """Require identical frozen question/context and explicit human sign-off."""
    require(set(raw)==set(reviewed),'Review changed top-level fields')
    require({k:v for k,v in raw.items() if k!='cases'}=={k:v for k,v in reviewed.items() if k!='cases'},'Review changed run metadata')
    require(len(raw['cases'])==len(reviewed['cases']),'Review changed number of cases')
    known={x['chunk_id'] for x in read_json(DATA/'chunk_catalog.json')}
    mutable={'requirements','review_status','review_notes','kb_answerability','context_answerability'}
    for a,b in zip(raw['cases'],reviewed['cases']):
        require({k:v for k,v in a.items() if k not in mutable}=={k:v for k,v in b.items() if k not in mutable},'Review changed question or evidence')
        require(b['review_status']=='reviewed_by_project_author',f"Review pending: {b['case_id']}")
        ids={x['chunk_id'] for x in b['context']}
        require(len(a['requirements'])==len(b['requirements']),'Requirement count changed; version the manifest instead')
        for x,y in zip(a['requirements'],b['requirements']):
            require(x['requirement_id']==y['requirement_id'] and x['description']==y['description'],'Requirement changed; version the manifest instead')
            for prefix,allowed,anchor in [('kb',known,'expected_answer'),('context',ids,'context_expected_answer')]:
                refs=y[f'{prefix}_supporting_chunk_ids'];status=y[f'{prefix}_status']
                require(status in {'SUPPORTED','UNSUPPORTED'} and len(refs)==len(set(refs)) and set(refs)<=allowed,'Invalid reviewed support')
                require(bool(refs)==(status=='SUPPORTED')==bool(y[anchor]),'Support/anchor mismatch')
            require(y['context_status']!='SUPPORTED' or y['kb_status']=='SUPPORTED','Context support must exist in KB')
        for prefix in ('kb','context'):
            require(b[f'{prefix}_answerability']==label(r[f'{prefix}_status'] for r in b['requirements']),'Inconsistent sufficiency')


class FrozenRetriever:
    """Replay exactly the accepted context without altering service logic."""
    def __init__(self,query,chunks): self.query=query;self.chunks=chunks
    def retrieve(self,query,top_k=5):
        require(query==self.query,'Unexpected replay query');return self.chunks


class RecordingLLM:
    """Record raw model responses and timings for the actual service calls."""
    def __init__(self,llm): self.llm=llm;self.calls=[]
    def generate(self,messages):
        start=time.perf_counter();call={'messages':copy.deepcopy(messages)}
        self.calls.append(call)
        try:
            call['raw']=self.llm.generate(messages)
            return call['raw']
        except Exception as exc:
            call['error']=f'{type(exc).__name__}: {exc}';raise
        finally:
            call['seconds']=time.perf_counter()-start


def run_variant(query, chunks, llm, gated):
    from app.chatbot.evidence import BinaryEvidenceGate, parse_binary_decision, EvidenceOutputError
    from app.chatbot.service import MedicalAssistance
    generator=RecordingLLM(llm);gate_llm=RecordingLLM(llm)
    service=MedicalAssistance(generator,FrozenRetriever(query,chunks),BinaryEvidenceGate(gate_llm) if gated else None)
    start=time.perf_counter();row={}
    try:
        row.update(asdict(service.generate_response([{'role':'user','content':query}])),status='ok')
    except Exception as exc:
        row.update(status='error',error=f'{type(exc).__name__}: {exc}',response=None,sources=[])
    row.update(service_seconds=time.perf_counter()-start,generator_calls=generator.calls,gate_calls=gate_llm.calls,gate_decision=None)
    if gate_llm.calls and 'raw' in gate_llm.calls[0]:
        try: row['gate_decision']=parse_binary_decision(gate_llm.calls[0]['raw'])
        except EvidenceOutputError: row['gate_decision']='INVALID_OUTPUT'
    return row


def run(raw_path, reviewed_path, output):
    raw=read_json(raw_path);reviewed=read_json(reviewed_path);validate_review(raw,reviewed)
    require(raw['config']==CONFIG,'Config changed since preparation')
    require(raw['code_sha256']==code_hashes(),'Chatbot changed since preparation; prepare again')
    require(raw['catalog_sha256']==sha256(DATA/'chunk_catalog.json'),'Catalog changed')
    require(raw['dataset_sha256']==sha256(DATA/f"end_to_end_{raw['split']}.json"),'Dataset changed')
    require(raw['question_fingerprint']==fingerprint(load_cases(raw['split'])),'Questions changed')
    chunks,_=check_catalog();byid={c.chunk_id:c for c in chunks}
    from app.chatbot.models import RetrievedChunk
    from app.chatbot.llm import QwenLLM
    llm=QwenLLM(model_name=MODEL,do_sample=False)
    versions={}
    for pkg in ('torch','transformers','sentence-transformers'):
        versions[pkg]=importlib.metadata.version(pkg)
    rng=random.Random(9);rows=[]
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    require(not output.exists(),'Output already exists')
    # Save each completed pair separately for crash diagnosis; never overwrite.
    journal=output.with_suffix('.jsonl')
    with journal.open('x',encoding='utf-8') as log:
        for c in reviewed['cases']:
            accepted=[RetrievedChunk(byid[x['chunk_id']],x['score'] if x['score'] is not None else 0.0) for x in c['context']]
            order=['baseline','evidence_gate'];rng.shuffle(order)
            variants={v:run_variant(c['query'],accepted,llm,v=='evidence_gate') for v in order}
            row={'case_id':c['case_id'],'execution_order':order,'variants':variants}
            rows.append(row);log.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');log.flush()
            print(f"{c['case_id']} complete",flush=True)
    write_new(output,{'split':raw['split'],'config':CONFIG,'prepared_sha256':sha256(raw_path),'reviewed_sha256':sha256(reviewed_path),
                      'commit':current_commit(),'code_sha256':code_hashes(),'versions':versions,'python':platform.python_version(),
                      'model_revision':getattr(llm.model.config,'_commit_hash',None),'cases':rows})


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for name in ('prepare','run'):
        cmd=sub.add_parser(name);cmd.add_argument('--split',choices=SPLITS,required=True);cmd.add_argument('--output',type=Path)
        if name=='run':cmd.add_argument('--prepared',type=Path);cmd.add_argument('--reviewed',type=Path)
    a=p.parse_args();d=OUT/a.split
    if a.command=='prepare':prepare(a.split,a.output or d/'prepared.json')
    else:
        raw=a.prepared or d/'prepared.json';reviewed=a.reviewed or d/'reviewed.json'
        require(read_json(raw)['split']==a.split,'Split mismatch');run(raw,reviewed,a.output or d/'raw.json')

if __name__=='__main__':main()
