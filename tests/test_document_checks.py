from datetime import timedelta

import pytest

from app.models import RuleHit, Transaction, Case, Explanation
from tests.test_api import app, client, get_session

URL = '/api/cases/T|t2/'
DOC = dict(txn_id='t2', user='kt', role='ke_toan', kind='hoa_don', reference='A123',
           note='Đã đối chiếu', confirmed=True)


def prepare(client, days=0, rule=True, legacy=False):
    db = app.dependency_overrides[get_session]()
    s = next(db)
    t = s.get(Transaction, 't2')
    t.post_date = t.tx_date + timedelta(days=days)
    if rule:
        t.amount = 1350
        s.get(Case, 'T|t2').rules = 'R01'
        if not legacy:
            s.add(RuleHit(txn_id='t2', rule_id='R01', severity='Trung bình', message='x', related_txn_ids=''))
    s.commit()
    db.close()
    assert action(client, 'nhan_xu_ly') == 200


def action(c, name):
    role = 'quan_ly' if name == 'phe_duyet' else 'ke_toan'
    return c.post(URL+'actions', json=dict(user=role, role=role, action=name)).status_code


def verify(c, **kw):
    return c.post(URL+'verify-document', json={**DOC, **kw}).status_code


@pytest.mark.parametrize('bad', [dict(role='quan_ly'), dict(txn_id='t1'), dict(confirmed=False),
                                 dict(reference=' '), dict(kind='giai_trinh'), dict(receipt_id=42)])
def test_reject_missing_or_wrong_proof(client, bad):
    prepare(client)
    assert verify(client, **bad) == 409
    assert action(client, 'chap_nhan') == 409


@pytest.mark.parametrize('proof', [dict(kind='bang_ke'), dict(kind='giai_trinh', approver='TT'), {}])
def test_manual_document_audit(client, proof):
    prepare(client)
    assert action(client, 'chap_nhan') == 409
    if not proof:
        db = app.dependency_overrides[get_session]()
        s = next(db)
        for number, tid, result in [(7, 't2', 'khop'), (8, 't1', 'khop'), (9, 't2', 'can_xem')]:
            s.add(Explanation(id=number, case_id='T|t2', kind='chung_tu', model='mock',
                              payload={'txn_id': tid, 'ket_luan': result}))
        s.commit()
        db.close()
        assert action(client, 'chap_nhan') == 409  # OCR alone
        assert verify(client, receipt_id=8) == 409
        assert verify(client, receipt_id=9) == 409
        proof = dict(receipt_id=7)
    assert verify(client, **proof) == 200
    assert client.get(URL+'detail').json()['document_checks'][0]['verification']['reference'] == 'A123'
    assert action(client, 'chap_nhan') == 200
    assert verify(client) == 409


def test_case_rule_without_hits(client):
    prepare(client, legacy=True)
    assert action(client, 'chap_nhan') == 409


def test_exactly_thirty_days(client):
    prepare(client, 30, rule=False)
    assert action(client, 'chap_nhan') == 200


@pytest.mark.parametrize('rule', [True, False])
def test_late_requires_original_before_approval(client, rule):
    prepare(client, 31, rule=rule)
    assert action(client, 'chuyen_phe_duyet') == 200
    assert action(client, 'phe_duyet') == 409
    assert verify(client, period='2026-06') == 409
    assert verify(client, period='2026-13', original_checked=True) == 409
    assert verify(client, kind='bang_ke', period='2026-06', original_checked=True) == 409
    assert verify(client, period='2026-06', original_checked=True) == 200
    assert action(client, 'phe_duyet') == 200
