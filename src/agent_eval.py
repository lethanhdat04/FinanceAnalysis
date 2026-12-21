"""Thí nghiệm ghép cặp v3. Dữ liệu hoàn toàn giả lập, tách nhãn khỏi ngữ cảnh."""
import random
import pandas as pd
from src.case import CaseEngine

CONCERN = 'dang_lo_ngai'
EXPLAINED = 'co_the_giai_thich'
UNKNOWN = 'chua_du_thong_tin'
ASK = 'yeu_cau_bo_sung'
ESCALATE = 'chuyen_phe_duyet'
KINDS = ('split_early', 'split_late', 'recurring', 'price_jump', 'new_supplier', 'burst')
ARMS = ('prefetch', 'agent')


def score(gold, run):
    """Chấm một kết luận, hành động, ID và kiểm chứng riêng. Lượt lỗi vẫn ở mẫu số."""
    report = run.get('report') or {}
    decision = report.get('final_assessment')
    findings = report.get('findings', [])
    cited = {i for f in findings for i in f['evidence']}
    support = {i for f in findings if f['assessment'] == decision for i in f['evidence']}
    allowed = set(run.get('observed_ids', [])) & set(gold['available'])
    related = cited - {gold['trigger']}
    refs = set(gold['refs'])
    new = refs - set(gold['initial'])
    found = related & refs & allowed
    correct = decision == gold['verdict']
    action = report.get('recommended_action') in gold['actions']
    evidence = (bool(support) and cited <= allowed and
                len((support & refs) - {gold['trigger']}) >= gold['minimum']
                and set(gold['required']) <= support and related <= refs)
    checked = bool(report.get('citations')) and not run.get('warnings') and not run.get('error')
    return dict(verdict=correct, action=action, support=evidence, checked=checked,
                passed=correct and action and evidence and checked,
                hits=len(found), cited=len(related), gold=len(refs),
                new_hits=len(found & new), new_total=len(new), error=not bool(report) or bool(run.get('error')))


class ScenarioEngine(CaseEngine):
    """Dùng công cụ thật và cảnh báo đầu vào cố định. Không đọc PCard, model, DB hay log."""
    def __init__(self, frame, hits, burst, as_of):
        self.df = frame[frame.post_date <= as_of].copy()
        self.by_id = pd.Series(self.df.index, index=self.df.txn_id)
        self.hits = pd.DataFrame(hits, columns=['txn_id','rule_id','severity','message','related_txn_ids'])
        self.hits_by_txn = self.hits.groupby('txn_id')
        self.approved = set()
        self.cluster = burst
        self.cutoff = str(as_of.date())

    def budget(self, *args):
        return None

    def anomaly(self, r):
        return dict(reasons=[], signals=['burst'] if self.cluster else [], burst_day=self.cluster)

    def case(self, txn_id):
        return dict(super().case(txn_id), as_of=self.cutoff)


def scenario(kind, replica):
    """Sáu khuôn × bốn lần tạo, mỗi ca dùng một bảng giao dịch độc lập."""
    j = 6 * replica + KINDS.index(kind)
    rng = random.Random(71031 + j)
    date = pd.Timestamp(2026, 8, 4 + 4 * replica)
    split = kind.startswith('split')
    seller = f'SHOP {rng.randint(1000,9999)}'
    rows, hits, refs, required = [], [], [], []
    level = 'Cảnh báo cao' if split else 'Cần review'
    cutoff = date + pd.Timedelta(days=1 if kind == 'split_early' else 10)

    def add(day, amount, vendor=seller, item='Office supplies', risk='Bình thường'):
        posted = day + pd.Timedelta(days=1)
        tid = f'{posted:%Y%m}-{rng.randrange(100000,999999)}'
        rows.append(dict(txn_id=tid,tx_date=day,post_date=posted,month=posted.to_period('M'),
                         agency='Unit A',agency_id='100',cardholder_id='A|P|X',merchant=vendor,
                         merchant_norm=vendor,item_desc=item,amount=amount,mcc_desc='OFFICE SUPPLIES',
                         expense_group='OFFICE_PRINT',rule_level=risk,final_level=risk))
        return tid

    for k in range(1, 15):
        add(date - pd.Timedelta(days=9*k),rng.randrange(40,290),f'OTHER {k%5}')
    cluster = None
    linked = []
    actions = [ASK, ESCALATE]
    verdict = CONCERN
    if split:
        a, b = rng.randint(2550,2880), rng.randint(2700,2930)
        prior = add(date - pd.Timedelta(days=1),a)
        trigger = add(date,b,risk=level)
        later = add(date + pd.Timedelta(days=5),rng.randint(2120,2430))
        linked = [prior]
        refs = linked + ([later] if kind == 'split_late' else [])
        required = refs
        minimum = len(refs)
        hits.append((trigger,'R04','Cao',f'Hai giao dịch cùng cửa hàng trong 2 ngày, tổng ${a+b:,.2f}.',prior))
    elif kind == 'burst':
        trigger = add(date,497,risk=level)
        refs = [add(date, rng.randint(200,465),f'STORE {k}',risk=level) for k in range(6)]
        cluster = dict(txn_ids=[trigger]+refs,description='7 giao dịch trong một ngày, trước đây tối đa 1 giao dịch mỗi ngày.')
        minimum = 2
    else:
        base = rng.randint(630,810)
        if kind != 'new_supplier':
            refs = [add(date-pd.DateOffset(months=m),base+rng.randint(-6,6),item='Monthly office service')
                    for m in range(1,6)]
        trigger = add(date,base*(4 if kind=='price_jump' else 1),item='Monthly office service',risk=level)
        hits.append((trigger,'R07','Trung bình','Nhà cung cấp chưa có trong danh sách được duyệt.',''))
        if kind == 'recurring':
            verdict, actions = EXPLAINED, [ASK,'khong_de_xuat']
        if kind == 'new_supplier':
            verdict, actions, required = UNKNOWN, [ASK,'khong_de_xuat'], [trigger]
        minimum = 2 if refs else 0
    ids = cluster['txn_ids'] if cluster else [trigger]
    eng = ScenarioEngine(pd.DataFrame(rows),hits,cluster,cutoff)
    current = set(eng.df.txn_id)
    assert current.issuperset(ids+refs) and eng.df.txn_id.is_unique
    gold = dict(id=f'{kind}_{replica}',kind=kind,verdict=verdict,actions=actions,minimum=minimum,
                required=required,trigger=trigger,initial=ids+linked,refs=refs,available=sorted(current),
                as_of=eng.cutoff)
    return eng, ids, level, gold


def queries(trigger):
    return [('get_related_transactions',dict(txn_id=trigger,kind=k))
            for k in ('cung_ngay','cung_cua_hang_30_ngay','cung_cua_hang_6_thang')] + [
                ('get_cardholder_history',dict(txn_id=trigger))]
