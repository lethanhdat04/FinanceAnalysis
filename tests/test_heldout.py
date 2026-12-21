"""Kiểm thử ngoại tuyến bộ đánh giá v4."""
from collections import Counter
import pytest

from scripts.run_heldout import schedule
from src.agent import InvestigationAgent, pack_result, seen_ids
from src.agent_eval import KINDS as DEV, scenario
from src.heldout import ARMS, KINDS, PARTS, build, evaluate, fixed_queries


def oracle(g):
    return dict(observed_ids=g['available'], report={
        'final_assessment':g['verdict'], 'recommended_action':g['action'],
        'citations':[{'article_id':g['article']}],
        'findings':[{'assessment':g['verdict'], 'evidence':[g['trigger'], *g['refs']]}]})


def test_no_overlap_or_order_bias():
    past = {tid for k in DEV for i in range(4) for tid in scenario(k,i)[3]['available']}
    orders = Counter()
    assert len(set(PARTS)) == 48
    for part, order in schedule():
        orders[order] += 1
        assert set(order)==set(ARMS)
        _, _, g = build(*part)
        assert not past.intersection(g['available'])
        past.update(g['available'])
    assert len(orders) == 6 and set(orders.values()) == {8}


@pytest.mark.parametrize('kind', KINDS)
def test_as_of_and_positive_control(kind):
    for i in range(4):
        eng,_,g = build(kind,i)
        assert all(eng.df.post_date <= eng.cutoff)
        a = InvestigationAgent(eng,None)
        seen = set(g['initial'])
        for name,args in fixed_queries(g['trigger']):
            seen.update(seen_ids(pack_result(a.tool(name,args,{}))))
        assert seen.isdisjoint(g['hidden'])
        assert set(g['refs']) <= seen
        r = oracle(g)
        assert evaluate(g,r)['strict']
        r['report']['findings'][0]['evidence'] = [g['trigger']]
        assert evaluate(g,r)['passed'] == (not g['refs'])


def test_refund_scope_and_out_of_period_credit():
    for k in ('reversed','pending_refund'):
        eng,_,g = build(k,1)
        a = InvestigationAgent(eng,None)
        res = a.tool('get_related_transactions',dict(txn_id=g['trigger'],kind='doi_ung'),{})
        assert [x['txn_id'] for x in res['giao_dich']] == g['refs'][1:]


def test_empty_item_history_and_structured_truncation():
    eng,_,g = build('cold_start',0)
    res = InvestigationAgent(eng,None).tool('get_related_transactions',
            dict(txn_id=g['trigger'],kind='cung_mat_hang'),{})
    assert res['giao_dich']==[]
    assert not seen_ids(pack_result({'recent':[{'txn_id':'abc','text':'x'*500}]},80))


@pytest.mark.parametrize('issue', ['missing','unaligned','wrong_article','wrong_step','unseen',
                                   'late','context_only','context_overlap','warning','error'])
def test_negative_controls(issue):
    _,_,g = build('reversed',0)
    r = oracle(g)
    report = r['report']
    f = report['findings'][0]
    if issue=='missing':
        f['evidence'].pop()
    if issue=='unaligned':
        f['assessment'] = 'dang_lo_ngai'
    if issue=='wrong_article':
        report['citations'][0]['article_id'] = 'D01'
    if issue=='wrong_step':
        report['recommended_action'] = 'chuyen_phe_duyet'
    if issue=='unseen':
        r['observed_ids'] = g['initial']
    if issue=='late':
        f['evidence'].extend(g['hidden'])
    if issue=='context_only':
        report['context_ids'] = [f['evidence'].pop()]
    if issue=='context_overlap':
        report['context_ids'] = [g['trigger']]
    if issue=='warning':
        r['warnings'] = ['warning']
    if issue=='error':
        r = {'error':'timeout'}
    assert not evaluate(g,r)['passed']


def test_primary_vs_strict():
    _,_,g = build('mixed_cycle',2)
    r = oracle(g)
    r['report']['findings'][0]['evidence'].append(next(t for t in g['available'] if t not in g['refs']+g['initial']))
    row = evaluate(g,r)
    assert row['passed'] and not row['strict'] and row['hits'] < row['cited']
