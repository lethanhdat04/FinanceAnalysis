from collections import Counter
import json

import pytest

from scripts.run_hybrid import schedule
from src.evidence_agent import EvidenceAgent
from src.hybrid import HybridAgent, mandatory
from src.hybrid_eval import build, evaluate, KINDS, PARTS
from src.heldout import PARTS as OLD, build as v4
from tests.test_agent import fake_client, RETRIEVER


def test_holdout_is_disjoint_balanced_and_as_of():
    assert list(Counter(seq for part, seq in schedule()).values()) == [7] * 6
    past = {t for p in OLD for t in v4(*p)[0].df.txn_id}
    actions = Counter()
    for p in PARTS:
        eng, _, g = build(*p)
        present = set(eng.df.txn_id)
        assert not present & past
        past.update(present)
        assert not present.intersection(g['hidden'])
        assert g['hidden'] and set(g['refs']+[g['trigger']]) <= present
        assert g['article'] in {c.id for c in RETRIEVER.required_for([g['rule']],[],[])}
        actions[g['action']] += 1
    assert sorted(actions.values()) == [21,21]


def oracle(g):
    ids = [g['trigger'], *g['refs']]
    return dict(observed_ids=ids, report=dict(final_assessment=g['verdict'],
                recommended_action=g['action'], citations=[dict(article_id=g['article'])],
                findings=[dict(evidence=ids.copy(),assessment=g['verdict'])]))


@pytest.mark.parametrize('kind', KINDS)
def test_score_rejects_missing_fields_and_late_evidence(kind):
    _, _, g = build(kind,0)
    run = oracle(g)
    assert evaluate(g,run)['strict']
    assert not evaluate(g,dict(run,warnings=['invalid']))['passed']
    assert not evaluate(g,{})['passed']
    for key in ['final_assessment','recommended_action','citations','findings']:
        r = oracle(g)
        del r['report'][key]
        assert not evaluate(g,r)['passed']
    run['observed_ids'].extend(g['hidden'])
    run['report']['findings'][0]['evidence'].extend(g['hidden'])
    assert not evaluate(g,run)['passed']


def test_direct_opposing_evidence_counts_but_context_and_unseen_do_not():
    _, _, g = build('wrong_order',0)
    run = oracle(g)
    r = run['report']
    t = r['findings'][0]['evidence'].pop()
    r['context_ids'] = [t]
    assert not evaluate(g,run)['passed']
    r['findings'].append(dict(evidence=[t],assessment='chua_du_thong_tin'))
    assert not evaluate(g,run)['passed']
    r.pop('context_ids')
    assert evaluate(g,run)['passed'] and not evaluate(g,run)['aligned']
    run['observed_ids'].remove(t)
    assert not evaluate(g,run)['passed']


@pytest.mark.parametrize('kind,route', [('full_mixed',True), ('routine',False), ('short_history',True)])
def test_routing_is_bounded_and_separates_credit(kind,route):
    eng, level, g = build(kind,0)
    tid = g['trigger']
    keys = mandatory(eng.case(tid))
    chunks = RETRIEVER.required_for([g['rule']],[],[])
    quote = next(c.text for c in chunks if c.id==g['article'])
    counter = g['refs'][1:] if kind=='full_mixed' else []
    amount = int(eng.row(tid)['amount'])
    data = dict(final_assessment=g['verdict'],action=g['action'],summary='Kiểm tra',
                support=[tid]+g['refs'][:1],counter=counter,
                counterargument=f'Khoản hoàn -${amount}.' if counter else '',
                reason='Đối chiếu',check='Xin chứng từ',documents=[],
                citations=[dict(article_id=g['article'],quote=quote)])
    calls = [json.dumps(dict(queries=['bad','history','history','profile','cung_ngay']))] if route else []
    client = fake_client(*calls,json.dumps(data))
    result = HybridAgent(eng,RETRIEVER,client=client).run(tid,[g['action']],case_txn_ids=[tid],level=level)
    assert not result['warnings']
    assert result['routed'] == route
    assert result['expanded'] == (['history','profile'] if route else [])
    assert result['n_tool_calls'] == len(keys) + 2*route <= 8
    assert len(client.sent) == 1 + route
    assert not set(g['hidden']).intersection(result['observed_ids'])
    if counter:
        assert result['report']['findings'][1]['role']=='counter'


@pytest.mark.parametrize('strategy', ['agent','fixed','hybrid','evidence'])
def test_application_runs_chosen_strategy(monkeypatch, strategy):
    from contextlib import nullcontext
    from types import SimpleNamespace as NS
    import app.services as svc
    from app.main import InvestigateIn
    from src.agent import InvestigationAgent

    assert InvestigateIn(user='kt').strategy == 'fixed'      # phương án có kết quả tốt và ổn định nhất
    with pytest.raises(ValueError):
        InvestigateIn(user='kt',strategy='invalid')
    calls = []

    def fake_run(self, tid, *args, **kwargs):
        calls.append((type(self),kwargs))
        return dict(model='fake',n_tool_calls=0,revisions=0)

    monkeypatch.setattr(svc,'SessionLocal', lambda: nullcontext(NS(add=lambda v: None,commit=lambda:None)))
    monkeypatch.setattr(svc.threading,'Thread', lambda target, **kwargs: NS(start=target))
    for factory in (HybridAgent,InvestigationAgent,EvidenceAgent):
        monkeypatch.setattr(factory, 'run', fake_run)
    service = NS(engine=NS(representative=lambda ids: ids[0]),retriever=RETRIEVER)
    jobs = svc.InvestigationJobs()
    uid, created = jobs.start(service,'test',['t1'],[],{},'kt',strategy=strategy)
    job = jobs.jobs[uid]
    assert created and job['status']=='xong',job['error']
    assert job['result']['strategy']==strategy
    assert calls[0][0] is {'agent':InvestigationAgent,'fixed':InvestigationAgent,
                           'hybrid':HybridAgent,'evidence':EvidenceAgent}[strategy]
    assert len(calls[0][1].get('fixed_queries',[]))==(6 if strategy=='fixed' else 0)


BROKEN = ['', None, '{"final_assessment": "dang', '[]']


@pytest.mark.parametrize('broken', BROKEN)
@pytest.mark.parametrize('name', ['hybrid', 'evidence', 'reconcile'])
def test_unreadable_reply_is_retried_then_reported(name, broken):
    from types import SimpleNamespace as NS
    from src.evidence_eval import build as evidence_case
    from src.reconciliation_agent import ReconciliationAgent
    from tests.test_evidence import reply
    factory = {'hybrid': HybridAgent, 'evidence': EvidenceAgent, 'reconcile': ReconciliationAgent}[name]
    engine, level, g = evidence_case('two_credits', 0)
    good = dict(reply(g), credit_review='Kiểm tra số tiền.')
    if name == 'hybrid':                                           # chỉ v5 để mô hình tự chọn mã giao dịch
        good.update(support=[g['trigger']], counter=[], counterargument='')

    def run(*contents):
        client = fake_client(*[NS(content=c, tool_calls=None) for c in contents])
        return factory(engine, RETRIEVER, client=client).run(g['trigger'], [g['action']], level=level), client

    routed = ['{"queries": []}'] if name == 'hybrid' else []       # v5 có một lượt chọn truy vấn trước khi viết
    out, client = run(*routed, broken, json.dumps(good), json.dumps(good))
    assert out['report']['summary'] == 'Kiểm tra' and out['usage']['llm_calls'] == 2 + len(routed)
    assert any('bị cắt' in str(m['content']) for m in client.sent[-1]['messages'])
    with pytest.raises(RuntimeError, match='không trả về hồ sơ hợp lệ'):
        run(*routed, broken, broken)


def test_broken_revision_keeps_the_first_report():
    from src.evidence_eval import build as evidence_case
    from tests.test_evidence import reply
    engine, level, g = evidence_case('two_credits', 0)
    first = dict(reply(g), credit_review='')                       # thiếu giải thích khoản hoàn: phải sửa
    out = EvidenceAgent(engine, RETRIEVER, client=fake_client(json.dumps(first), '{"cut')).run(
        g['trigger'], [g['action']], level=level)
    assert out['report']['summary'] == 'Kiểm tra' and out['warnings']
