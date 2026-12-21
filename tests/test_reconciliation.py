import json

from src.realistic_eval import PARTS, build, evaluate
from src.reconciliation import reasoning_flags, reconcile
from src.reconciliation_agent import ReconciliationAgent
from tests.test_agent import RETRIEVER, fake_client


def test_conflicting_pairs_are_not_proof():
    case = dict(transaction=dict(item_desc='GENERAL PURCHASE', amount=10.23, date='01/01/2026'),
                txn_id='main', rule_hits=[])
    rows = {str(i): dict(item='', date='02/01/2026', amount=a)
            for i, a in enumerate([-0.04, -10.19, -5, -5.23, -10.23])}
    origins = {k: {'doi_ung'} for k in rows}
    _, credits, signals = reconcile(case, rows, origins)
    assert signals['ambiguous'] and signals['pair_count'] == 2
    assert signals['same_reference_credit_amount'] == 0
    assert credits['4']['basis'] == 'candidate_only'
    assert credits['0']['basis'] == 'candidate_pair'


def test_unverified_credit_claim():
    report = dict(findings=[dict(text='Hai lần cùng số tiền bị thu trùng, chưa có mã nhưng đã hoàn đủ.')])
    assert reasoning_flags(report, ['R03'], unverified=True)


def test_heldout_no_future_rows():
    for part in PARTS:
        e, _, g = build(*part)
        assert set(g['refs']).issubset(g['available'])
        assert not set(g['available']).intersection(g['hidden'])
        assert (e.df.post_date <= e.cutoff).all()


def test_generic_explanation_fails_even_with_oracle_decisions():
    for part in PARTS:
        e, level, g = build(*part)
        q = next(c.text for c in RETRIEVER.required_for([g['rule']], [], []) if c.id == g['article'])
        data = json.dumps(dict(final_assessment=g['verdict'], action=g['action'], summary='Xem xét',
                               reason='Cần kiểm tra', credit_review='Cần xác minh', check='Kiểm tra',
                               documents=[], citations=[dict(article_id=g['article'], quote=q)]))
        run = ReconciliationAgent(e, RETRIEVER, client=fake_client(data, data)).run(
            g['trigger'], [g['action']], case_txn_ids=[g['trigger']], level=level)
        assert run['report'] and not evaluate(g, run)['prose']

    # Unrelated member present only in the case, never returned by the capped tools.
    extra = e.df.loc[e.df.merchant.str.startswith('Outlet '), 'txn_id'].iloc[0]
    group = ReconciliationAgent(e, RETRIEVER, client=fake_client(data, data)).run(
        g['trigger'], [g['action']], case_txn_ids=[g['trigger'], extra], level=level)
    assert group['evidence_sources'][extra] == ['case']
