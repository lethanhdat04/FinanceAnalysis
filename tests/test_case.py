"""Kiểm thử hồ sơ nhiều giao dịch: chọn giao dịch đại diện, gộp vi phạm, dùng mức đã hiệu chỉnh."""
import pandas as pd

from src.case import CaseEngine


def engine():
    e = CaseEngine.__new__(CaseEngine)                 # bỏ qua __init__ (nạp dữ liệu, mô hình)
    e.df = pd.DataFrame({'txn_id': ['a', 'b', 'c'], 'amount': [900.0, 100.0, 50.0]})
    e.by_id = pd.Series(e.df.index, index=e.df['txn_id'])
    e.hits = pd.DataFrame({'txn_id': ['a', 'a', 'b'], 'rule_id': ['R01', 'R07', 'R02'],
                           'severity': ['Trung bình', 'Trung bình', 'Cao'], 'message': ['m1', 'm2', 'm3'],
                           'related_txn_ids': [None, None, None]})
    e.hits_by_txn = e.hits.groupby('txn_id')
    e.case = lambda t: {'txn_id': t, 'rule_hits': [{'rule_id': h.rule_id, 'severity': h.severity}
                                                   for h in e.hits[e.hits.txn_id == t].itertuples()],
                        'risk': {'rule_level': 'Cần review', 'final_level': 'Cần review'}}
    return e


def test_one_high_rule_beats_two_medium_rules():
    assert engine().representative(['a', 'b', 'c']) == 'b'          # tổng điểm: a = 4 > b = 3, nhưng b có vi phạm Cao


def test_case_for_merges_hits_of_all_transactions_and_uses_case_level():
    c = engine().case_for(['a', 'b', 'c'], 'Bình thường', ['R07 với cửa hàng mới: hạ mức'])
    assert c['txn_id'] == 'b'
    assert sorted((h['rule_id'], h['txn_id']) for h in c['rule_hits']) == [('R01', 'a'), ('R02', 'b'), ('R07', 'a')]
    assert c['risk']['final_level'] == 'Bình thường' and c['risk']['calibrations']
