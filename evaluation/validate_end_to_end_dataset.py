"""Structural validation and expansion of the end-to-end question manifests."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'evaluation' / 'datasets'
SPLITS = ('pilot', 'dev', 'holdout')
COUNTS = {'pilot': 12, 'dev': 29, 'holdout': 36}
# Draft scoring anchors for reused development requirements, in their original order.
ANCHORS = {
    1: ['37 °C alone does not establish fever.'],
    3: ['A CBC alone generally needs no special preparation; fasting may be required for other simultaneous tests.'],
    8: ['Examples of infection, contaminated food/water, medicines, intolerance or digestive disease.', 'Examples of dehydration, blood/pus/black stool, severe pain, high fever or prolonged diarrhea.', 'Replace lost fluids and electrolytes; oral rehydration solutions may help.'],
    10: ['At least 24 hours before visit.', 'Within seven business days for a complete verified request, as a target.'],
    2: ['Examples of confusion, fainting, very little/no urination, rapid breathing or fast heartbeat; urgent care.'],
    4: ['Typically within two business days after finalized report received; no exact release guarantee.'],
    5: ['Examples of fever/chills, cough, aches, fatigue, sore throat or headache.', 'Examples of sneezing, runny/blocked nose, sore throat, cough or headache.'],
    6: ['Red cells, white cells, platelets; may also report hemoglobin, hematocrit and MCV.', 'Routine checkup, investigation of symptoms or monitoring of illness/treatment; examples of conditions.'],
    7: ['At least four weeks.'],
    9: ['Stress, lack of sleep, missed meals or other lifestyle factors.', 'Sudden very severe pain, head injury, stiff neck, fever, confusion, loss of consciousness or significant eye/ear pain; urgent assessment.'],
    11: ['At least 24 hours.', None],
    13: ['Stress, lack of sleep, missed meals or other lifestyle factors.', 'Examples of sudden severe pain, injury, stiff neck, fever, confusion or loss of consciousness; prompt/immediate assessment as appropriate.'],
    15: ['Red cells, white cells, platelets; may also report hemoglobin, hematocrit and MCV.', None],
    17: ['Swab back of throat and tonsils.', 'Usually one to two days.', None],
    **{i:[None] for i in range(21,30)},
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def label(statuses):
    """Derive sufficiency from binary requirement support, never model decisions."""
    statuses = list(statuses)
    require(bool(statuses) and set(statuses) <= {'SUPPORTED','UNSUPPORTED'}, 'Unresolved requirement support')
    n = statuses.count('SUPPORTED')
    return 'SUFFICIENT' if n == len(statuses) else 'PARTIAL' if n else 'INSUFFICIENT'


def load_cases(split, data=DATA):
    """Resolve source IDs against frozen historical annotations; keep their provenance."""
    data = Path(data)
    manifest = read_json(data / f'end_to_end_{split}.json')
    require(manifest['dataset_id'] == f'end_to_end_{split}_v1', 'Unexpected dataset ID')
    prior = {r['case_id']:r for r in read_json(data/'sufficiency_dev.json')['cases']} if split != 'holdout' else {}
    cases = []
    for i, sid in enumerate(manifest['source_sufficiency_ids'],1):
        old = prior[sid]
        anchors = ANCHORS[int(sid.rsplit('_',1)[1])]
        require(len(anchors)==len(old['requirements']), f'Anchor count mismatch: {sid}')
        reqs=[]
        for r, anchor in zip(old['requirements'],anchors):
            ids = r['supporting_chunk_ids']
            # Controlled pilot intentionally removed this passage; it exists in the KB.
            if sid=='suff_dev_013' and r['requirement_id']=='r1':
                ids=['medlineplus_headache_001']
            reqs.append({'requirement_id':r['requirement_id'],'description':r['description'],
                         'expected_answer':anchor,'kb_supporting_chunk_ids':ids})
        c={'case_id':f'e2e_{split}_{i:03}','query':old['query'],'requirements':reqs,
           'source_sufficiency_id':sid}
        if split=='pilot':
            c.update(evidence_origin=old['evidence_origin'], evidence_chunk_ids=old['evidence_chunk_ids'],
                     source_query_id=old.get('source_query_id'), historical_requirements=old['requirements'])
        cases.append(c)
    cases += manifest['cases']
    return cases


def validate(split, data=DATA):
    """Check counts, unique IDs, reference integrity, and exact holdout duplication."""
    data=Path(data)
    catalog=read_json(data/'chunk_catalog.json')
    known={x['chunk_id'] for x in catalog}
    cases=load_cases(split,data)
    require(len(cases)==COUNTS[split],f'{split}: unexpected count')
    require(len({c['case_id'] for c in cases})==len(cases),'Duplicate case ID')
    require(len({c['query'].strip().casefold() for c in cases})==len(cases),'Duplicate question within split')
    counts=Counter()
    for c in cases:
        require(bool(c['query'].strip()),'Empty query')
        require(bool(c['requirements']),'Empty requirements')
        statuses=[]
        for i,r in enumerate(c['requirements'],1):
            require(r['requirement_id']==f'r{i}' and bool(r['description'].strip()),'Bad requirement')
            ids=r['kb_supporting_chunk_ids']
            require(len(ids)==len(set(ids)) and set(ids)<=known,'Invalid KB references')
            require(bool(ids)==bool(r['expected_answer']), 'KB evidence/anchor mismatch')
            statuses.append('SUPPORTED' if ids else 'UNSUPPORTED')
        counts[label(statuses)]+=1
    if split=='holdout':
        old=[]
        for f in ('retrieval_dev.json','retrieval_test.json'):
            old.extend(x['query'] for x in read_json(data/f))
        old.extend(c['query'] for c in load_cases('dev',data)+load_cases('pilot',data))
        require(not ({q.strip().casefold() for q in old}&{c['query'].strip().casefold() for c in cases}), 'Exact holdout duplication')
        require(counts==Counter({'SUFFICIENT':12,'PARTIAL':12,'INSUFFICIENT':12}),'Unexpected holdout balance')
    return counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=(*SPLITS,'all'),default='all')
    args=p.parse_args()
    for split in SPLITS if args.split=='all' else [args.split]:
        print(split, dict(validate(split)), '— structural checks only; semantic review required')

if __name__=='__main__':
    main()
