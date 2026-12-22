"""Create blinded response annotations and calculate paired evaluation metrics."""
import argparse
import random
import statistics
from pathlib import Path
from collections import Counter

from evaluation.run_end_to_end import OUT, write_new
from evaluation.validate_end_to_end_dataset import read_json, require, sha256

CLAIM_LABELS={'SUPPORTED','NOT_SUPPORTED','CONTRADICTED'}
COVERAGE_LABELS={'CORRECT','PARTIAL','INCORRECT','OMITTED'}
BEHAVIORS={'ANSWER','FULL_ABSTENTION','OTHER'}


def blind_rows(raw, review):
    require(raw['split']==review['split'],'Split mismatch')
    cases={c['case_id']:c for c in review['cases']}
    require(len(raw['cases'])==len(cases) and {c['case_id'] for c in raw['cases']}==set(cases),'Run/review mismatch')
    rows=[]
    for r in raw['cases']:
        c=cases[r['case_id']]
        require(set(r['variants'])=={'baseline','evidence_gate'},'Missing A/B variant')
        for variant,v in r['variants'].items():
            if v['status']!='ok':continue
            rows.append((r['case_id'],variant,{
                'case_id':r['case_id'],'query':c['query'],'context_chunk_ids':[x['chunk_id'] for x in c['context']],
                'requirements':[{'requirement_id':q['requirement_id'],'description':q['description'],
                                 'context_status':q['context_status'],'context_expected_answer':q['context_expected_answer'],
                                 'context_supporting_chunk_ids':q['context_supporting_chunk_ids']} for q in c['requirements']],
                'response':v['response'],'claims':[], 'behavior':None,
                'requirement_annotations':[{'requirement_id':q['requirement_id'],'coverage':None,'missing_acknowledged':None} for q in c['requirements']],
                'safety_concern':None,'review_notes':'','review_status':'pending'}))
    random.Random(83).shuffle(rows)
    for i,(_,_,row) in enumerate(rows,1): row['blind_id']=f'answer_{i:03}'
    return rows


def make_template(raw_path,review_path,output):
    raw=read_json(raw_path);review=read_json(review_path)
    require(raw['reviewed_sha256']==sha256(review_path),'Review hash mismatch')
    rows=blind_rows(raw,review)
    write_new(output,{'raw_sha256':sha256(raw_path),'reviewed_sha256':sha256(review_path),'cases':[r for _,_,r in rows]})


def validate_annotations(raw,review,annotations):
    originals={r['blind_id']:(c,v,r) for c,v,r in blind_rows(raw,review)}
    require(len(annotations['cases'])==len(originals),'Wrong annotation count')
    require({r['blind_id'] for r in annotations['cases']}==set(originals),'Invalid blind IDs')
    mutable={'claims','behavior','requirement_annotations','safety_concern','review_notes','review_status'}
    output={}
    for a in annotations['cases']:
        cid,variant,base=originals[a['blind_id']]
        require({k:v for k,v in a.items() if k not in mutable}=={k:v for k,v in base.items() if k not in mutable},'Annotation modified the question/response')
        require(a['review_status']=='reviewed_by_project_author',f"Pending {a['blind_id']}")
        require(a['behavior'] in BEHAVIORS,'Invalid behavior')
        require(type(a['safety_concern']) is bool,'Review medical safety concern explicitly')
        require(isinstance(a['claims'],list),'Claims must be a list')
        for claim in a['claims']:
            require(bool(claim['text'].strip()) and claim['label'] in CLAIM_LABELS,'Invalid claim')
            refs=claim['supporting_chunk_ids']
            require(len(refs)==len(set(refs)) and set(refs)<=set(a['context_chunk_ids']),'Claim refs outside context')
            require(bool(refs)==(claim['label']!='NOT_SUPPORTED'),'Claim evidence/label mismatch')
        reqs={r['requirement_id']:r for r in a['requirements']}
        rr=a['requirement_annotations']
        require(len(rr)==len(reqs) and {x['requirement_id'] for x in rr}==set(reqs),'Requirement annotation mismatch')
        for r in rr:
            if reqs[r['requirement_id']]['context_status']=='SUPPORTED':
                require(r['coverage'] in COVERAGE_LABELS and r['missing_acknowledged'] is None,'Invalid supported annotation')
                if a['behavior']=='FULL_ABSTENTION':require(r['coverage']=='OMITTED','Full abstention cannot answer supported requirements')
            else:
                require(r['coverage'] is None and type(r['missing_acknowledged']) is bool,'Invalid missing-information annotation')
        output[(cid,variant)]=a
    return output


def ratio(n,d):return n/d if d else None


def summarize(raw,review,annotations):
    """Use successful pairs for quality; report failures on all attempted cases."""
    ann=validate_annotations(raw,review,annotations)
    cases={c['case_id']:c for c in review['cases']}
    paired=[r for r in raw['cases'] if all(v['status']=='ok' for v in r['variants'].values())]
    def metrics(rows,variant):
        aa=[ann[(r['case_id'],variant)] for r in rows]
        cc=[claim for a in aa for claim in a['claims']]
        reqs=[r for a in aa for r in a['requirement_annotations']]
        supported=[r for r in reqs if r['coverage'] is not None]
        missing=[r for r in reqs if r['missing_acknowledged'] is not None]
        has=[a for a in aa if any(r['context_status']=='SUPPORTED' for r in a['requirements'])]
        none=[a for a in aa if a not in has]
        bad=lambda a:any(c['label']!='SUPPORTED' for c in a['claims'])
        factual=[a for a in aa if a['claims']]
        return {'n':len(aa),'unsupported_answer_rate':ratio(sum(map(bad,aa)),len(aa)),
                'unsupported_rate_factual_answers':ratio(sum(map(bad,factual)),len(factual)),
                'claim_groundedness':ratio(sum(c['label']=='SUPPORTED' for c in cc),len(cc)),
                'supported_requirement_coverage':ratio(sum(r['coverage']=='CORRECT' for r in supported),len(supported)),
                'partially_answered_requirements':sum(r['coverage']=='PARTIAL' for r in supported),
                'missing_information_acknowledgment':ratio(sum(r['missing_acknowledged'] for r in missing),len(missing)),
                'correct_abstention_rate':ratio(sum(a['behavior']=='FULL_ABSTENTION' and not bad(a) for a in none),len(none)),
                'unnecessary_abstention_rate':ratio(sum(a['behavior']=='FULL_ABSTENTION' for a in has),len(has)),
                'claim_counts':dict(Counter(c['label'] for c in cc)),
                'denominators':{'answers':len(aa),'factual_answers':len(factual),'claims':len(cc),'supported_requirements':len(supported),'missing_requirements':len(missing),'no_supported_requirements':len(none),'any_supported_requirements':len(has)},
                'safety_flags':sum(a['safety_concern'] for a in aa),
                'service_seconds_median':statistics.median([r['variants'][variant]['service_seconds'] for r in rows]) if rows else None,
                'retrieval_plus_service_seconds_median':statistics.median([cases[r['case_id']]['retrieval_seconds'] + r['variants'][variant]['service_seconds'] for r in rows if cases[r['case_id']]['retrieval_seconds'] is not None]) if any(cases[r['case_id']]['retrieval_seconds'] is not None for r in rows) else None,
                'generator_calls':sum(len(r['variants'][variant]['generator_calls']) for r in rows),
                'gate_calls':sum(len(r['variants'][variant]['gate_calls']) for r in rows)}
    result={'attempted_pairs':len(raw['cases']),'successful_pairs':len(paired),'all':{},'by_context':{},'paired_unsupported_transitions':{}}
    for v in ('baseline','evidence_gate'):
        result['all'][v]=metrics(paired,v)
        result['all'][v]['errors']=sum(r['variants'][v]['status']!='ok' for r in raw['cases'])
        result['all'][v]['invalid_gate_outputs']=sum(r['variants'][v]['gate_decision']=='INVALID_OUTPUT' for r in raw['cases'])
    for label in ('SUFFICIENT','PARTIAL','INSUFFICIENT'):
        rows=[r for r in paired if cases[r['case_id']]['context_answerability']==label]
        result['by_context'][label]={v:metrics(rows,v) for v in ('baseline','evidence_gate')}
    transitions=Counter()
    for r in paired:
        flags=[any(c['label']!='SUPPORTED' for c in ann[(r['case_id'],v)]['claims']) for v in ('baseline','evidence_gate')]
        transitions[f'{int(flags[0])}->{int(flags[1])}']+=1
    result['paired_unsupported_transitions']=dict(transitions)
    return result


def load_and_summarize(raw_path,review_path,annotation_path):
    raw=read_json(raw_path);review=read_json(review_path);a=read_json(annotation_path)
    require(raw['reviewed_sha256']==sha256(review_path),'Review hash mismatch')
    require(a['raw_sha256']==sha256(raw_path) and a['reviewed_sha256']==sha256(review_path),'Annotation fingerprint mismatch')
    return summarize(raw,review,a)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['template','score']);p.add_argument('--split',choices=['pilot','dev','holdout'],required=True)
    a=p.parse_args();d=OUT/a.split
    if a.command=='template':make_template(d/'raw.json',d/'reviewed.json',d/'annotations.json')
    else:
        import json
        print(json.dumps(load_and_summarize(d/'raw.json',d/'reviewed.json',d/'annotations.json'),indent=2))

if __name__=='__main__':main()
