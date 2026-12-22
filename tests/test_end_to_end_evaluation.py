"""Model-free tests of end-to-end protocol and paired metrics."""
import copy
import pytest

from evaluation.validate_end_to_end_dataset import label, validate
from evaluation.annotate_end_to_end import blind_rows, summarize, validate_annotations
from evaluation.run_end_to_end import FrozenRetriever, RecordingLLM, run_variant


@pytest.mark.parametrize('split', ['pilot','dev','holdout'])
def test_manifest(split):
    assert sum(validate(split).values()) == {'pilot':12,'dev':29,'holdout':36}[split]


def test_labels():
    assert label(['SUPPORTED']) == 'SUFFICIENT'
    assert label(['SUPPORTED','UNSUPPORTED']) == 'PARTIAL'
    assert label(['UNSUPPORTED']) == 'INSUFFICIENT'
    with pytest.raises(ValueError): label([])


class FakeLLM:
    def __init__(self, outputs): self.outputs=iter(outputs)
    def generate(self, messages): return next(self.outputs)


def test_replay_and_recording():
    retriever=FrozenRetriever('q',[])
    assert retriever.retrieve('q')==[]
    with pytest.raises(ValueError):retriever.retrieve('different')
    recorder=RecordingLLM(FakeLLM(['answer']))
    assert recorder.generate([{'role':'user','content':'q'}])=='answer'
    assert recorder.calls[0]['raw']=='answer'
    assert recorder.calls[0]['seconds']>=0


def test_actual_service_no_context():
    for gated in (False,True):
        result=run_variant('q',[],FakeLLM([]),gated)
        assert result['status']=='ok'
        assert result['generator_calls']==result['gate_calls']==[]
        assert result['sources']==[]


def test_actual_service_gate_rejects_and_accepts():
    from app.chatbot.models import Chunk, RetrievedChunk
    chunk=Chunk(chunk_id='a',document_id='doc',title='T',source='S',source_url='https://example.com',section='Sec',content='Fact.')
    ctx=[RetrievedChunk(chunk,0.9)]
    reject=run_variant('q',ctx,FakeLLM(['{"status":"INSUFFICIENT"}']),True)
    assert reject['status']=='ok' and reject['gate_decision']=='INSUFFICIENT' and not reject['generator_calls']
    accept=run_variant('q',ctx,FakeLLM(['{"status":"SUFFICIENT"}','answer']),True)
    baseline=run_variant('q',ctx,FakeLLM(['answer']),False)
    assert accept['response']==baseline['response']=='answer'
    assert accept['generator_calls'][0]['messages']==baseline['generator_calls'][0]['messages']
    assert accept['sources']==baseline['sources']
    invalid=run_variant('q',ctx,FakeLLM(['bad']),True)
    assert invalid['gate_decision']=='INVALID_OUTPUT' and not invalid['generator_calls']


def example():
    review={'split':'pilot','cases':[{'case_id':'c','query':'q','context':[{'chunk_id':'x'}],
        'retrieval_seconds':None,'context_answerability':'PARTIAL','requirements':[
            {'requirement_id':'r1','description':'fact','context_status':'SUPPORTED','context_expected_answer':'fact','context_supporting_chunk_ids':['x']},
            {'requirement_id':'r2','description':'missing','context_status':'UNSUPPORTED','context_expected_answer':None,'context_supporting_chunk_ids':[]}]}]}
    def row(text):return {'status':'ok','response':text,'service_seconds':1,'generator_calls':[],'gate_calls':[],'gate_decision':None}
    raw={'split':'pilot','cases':[{'case_id':'c','variants':{'baseline':row('fact and invented'),'evidence_gate':row('cannot answer')}}]}
    annotations={'cases':[]}
    for _,variant,r in blind_rows(raw,review):
        r.update(review_status='reviewed_by_project_author',safety_concern=False)
        if variant=='baseline':
            r.update(behavior='ANSWER',claims=[{'text':'fact','label':'SUPPORTED','supporting_chunk_ids':['x']},{'text':'invented','label':'NOT_SUPPORTED','supporting_chunk_ids':[]}])
            r['requirement_annotations'][0]['coverage']='CORRECT'
        else:
            r['behavior']='FULL_ABSTENTION';r['requirement_annotations'][0]['coverage']='OMITTED'
        r['requirement_annotations'][1]['missing_acknowledged']=False
        annotations['cases'].append(r)
    return raw,review,annotations


def test_tradeoff_metrics():
    raw,review,annotations=example();s=summarize(raw,review,annotations)
    a,b=s['all']['baseline'],s['all']['evidence_gate']
    assert a['unsupported_answer_rate']==1 and b['unsupported_answer_rate']==0
    assert a['supported_requirement_coverage']==1 and b['supported_requirement_coverage']==0
    assert b['unnecessary_abstention_rate']==1 and b['claim_groundedness'] is None
    assert a['correct_abstention_rate'] is None
    assert s['paired_unsupported_transitions']=={'1->0':1}


def test_reject_pending_or_changed_annotation():
    raw,review,annotations=example();bad=copy.deepcopy(annotations)
    bad['cases'][0]['review_status']='pending'
    with pytest.raises(ValueError):validate_annotations(raw,review,bad)
    bad=copy.deepcopy(annotations);bad['cases'][0]['response']='edited'
    with pytest.raises(ValueError):validate_annotations(raw,review,bad)
