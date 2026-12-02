"""Đánh giá agent điều tra bằng tình huống cài sẵn đáp án (planted scenarios).

Thí nghiệm hướng A trước đây (notebooks/07_agent.ipynb) chỉ đếm số bằng chứng, chưa đo bằng chứng có đúng không.
Ở đây ta CÀI vào dữ liệu thật những tình huống đã biết lời giải, nên biết chính xác giao dịch nào là bằng chứng
và kết luận nên theo hướng nào:

- chia_nho_an: 3 giao dịch cùng người chi, cùng nhà cung cấp, mỗi khoản dưới 5.000 USD: ngày d, d+1 (quy tắc R04
  thấy) và d+6 (nằm ngoài cửa sổ 3 ngày nên quy tắc KHÔNG thấy). Hồ sơ là giao dịch ngày d+1. Đáp án: bằng chứng là
  hai giao dịch còn lại, trong đó giao dịch d+6 chỉ tìm được bằng công cụ; kết luận đáng lo ngại.
- dinh_ky_hop_le: nhà cung cấp mới (R07 cảnh báo vì chưa có trong danh sách duyệt) nhưng người chi đã mua đều đặn mỗi
  tháng, số tiền tương tự, từ 5 tháng trước. Đáp án: có yếu tố làm giảm nghi ngờ; không nên chuyển quản lý phê duyệt.
- mua_don: 8 giao dịch trong một ngày tại 4 cửa hàng quen của người chi có nhịp mua thấp. Hồ sơ là cả ngày.
  Đáp án: bằng chứng là các giao dịch trong ngày; kết luận đáng lo ngại.

Mỗi hồ sơ chạy cả giải thích một bước và agent, cùng một model. Kết quả ghi vào
data/processed/llm_runs/agent_planted_<model>.jsonl; chạy lại sẽ tiếp tục phần còn thiếu.

Chạy:  python scripts/run_agent_planted.py run [--n 12] [--model claude-sonnet-5-5]
       python scripts/run_agent_planted.py summary [--model claude-sonnet-5-5]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / 'data' / 'processed' / 'llm_runs'
TXN = re.compile(r'\b\d{6}-\d{6}\b')
LEVEL_RANK = {'Bình thường': 0, 'Cần review': 1, 'Cảnh báo cao': 2}
SEED = 2026
NEW_MERCHANTS = [  # tên tự đặt, không có trong dữ liệu (kiểm tra khi cài)
    ('PRAIRIE LAB SUPPLY', 'NITRILE GLOVES CASE'), ('REDBUD SCIENTIFIC SUPPLY', 'PIPETTE TIPS BOX'),
    ('CIMARRON SAFETY SUPPLY', 'SAFETY GLASSES PACK'), ('MESA FIELD EQUIPMENT', 'FIELD SAMPLE BAGS'),
    ('OSAGE OFFICE SYSTEMS', 'COPIER SERVICE MONTHLY'), ('KIAMICHI WATER TESTING', 'WATER TEST KIT'),
    ('CHISHOLM PRINT SERVICES', 'BUSINESS FORMS PRINT'), ('WICHITA GEAR SUPPLY', 'HYDRAULIC FILTER'),
    ('ARBUCKLE TOOL RENTAL', 'TOOL RENTAL MONTHLY'), ('CANADIAN RIVER LABS', 'SOIL ANALYSIS SERVICE'),
    ('SOONER CALIBRATION SERVICES', 'SCALE CALIBRATION'), ('PANHANDLE FILTER SUPPLY', 'HVAC FILTER SET'),
    ('TURNER FALLS MEDICAL', 'FIRST AID REFILL'), ('ROUTE SIXTYSIX JANITORIAL', 'JANITORIAL SUPPLIES'),
]


# ================================================================== cài tình huống
class Planter:
    def __init__(self, df: pd.DataFrame, seed: int = SEED):
        self.df, self.rng = df, np.random.default_rng(seed)
        self.rows, self.scenarios, self.seq = [], [], {}
        pos = df[df['amount'] > 0]
        before = pos[pos['tx_date'] < '2026-06-01']
        stats = before.groupby('cardholder_id').agg(n=('txn_id', 'size'), days=('tx_date', 'nunique'),
                                                    merchants=('merchant_norm', 'nunique'))
        stats['per_day'] = stats['n'] / stats['days']
        self.pos, self.stats = pos, stats
        self.used = set()
        self.days = pd.bdate_range('2026-06-08', '2026-08-14')   # ngày làm việc, tránh R09 ngày nghỉ

    def _id(self, d: pd.Timestamp) -> str:
        key = f'{d:%Y%m}'
        self.seq[key] = self.seq.get(key, 0) + 1
        return f'{key}-9{self.seq[key]:05d}'                     # số thứ tự 9xxxxx: không trùng mã có sẵn

    def _row(self, template: pd.Series, date, **fields) -> dict:
        r = template.to_dict()
        date = pd.Timestamp(date)
        r.update(txn_id=self._id(date), tx_date=date, post_date=date + pd.Timedelta(days=1),
                 month=pd.Period(date, 'M'), **fields)
        self.rows.append(r)
        return r

    def _pick_holder(self, cond) -> str:
        cand = self.stats[cond(self.stats) & ~self.stats.index.isin(self.used)].index.tolist()
        h = cand[int(self.rng.integers(len(cand)))]
        self.used.add(h)
        return h

    def _free_day(self, holder: str, offsets=(0,)) -> pd.Timestamp:
        busy = set(self.pos.loc[self.pos.cardholder_id == holder, 'tx_date'])
        for _ in range(200):
            d = self.days[int(self.rng.integers(len(self.days) - 8))]
            if all((d + pd.Timedelta(days=o)) not in busy for o in offsets):
                return d
        raise RuntimeError('không tìm được ngày trống')

    def split_hidden(self, k: int):
        holder = self._pick_holder(lambda s: (s.n >= 60) & (s.merchants >= 8))
        hist = self.pos[(self.pos.cardholder_id == holder)
                        & self.pos.expense_group.isin(['FACILITIES_MRO', 'IT_TELECOM', 'MEDICAL_LAB', 'OFFICE_PRINT',
                                                       'PROF_SERVICES', 'VEHICLE_FUEL'])]
        if hist.empty:
            hist = self.pos[self.pos.cardholder_id == holder]
        tpl = hist.iloc[int(self.rng.integers(len(hist)))]
        d = self._free_day(holder, offsets=(0, 1, 6))
        amounts = [self.rng.uniform(2600, 2900), self.rng.uniform(2700, 2950), self.rng.uniform(2300, 2600)]
        r0, r1, r2 = (self._row(tpl, d + pd.Timedelta(days=o), amount=round(a, 2))
                      for o, a in zip((0, 1, 6), amounts))
        self.scenarios.append({'id': f'chia_nho_an_{k:02d}', 'kind': 'chia_nho_an', 'trigger': r1['txn_id'],
                               'case_txn_ids': [r1['txn_id']], 'evidence': [r0['txn_id'], r2['txn_id']],
                               'hidden': [r2['txn_id']], 'expected': 'dang_lo_ngai', 'cardholder': holder,
                               'merchant': tpl['merchant_norm']})

    def recurring_ok(self, k: int):
        holder = self._pick_holder(lambda s: (s.n >= 60) & (s.merchants >= 8))
        name, item = NEW_MERCHANTS[k % len(NEW_MERCHANTS)]
        assert not (self.df.merchant_norm == name).any(), name
        hist = self.pos[self.pos.cardholder_id == holder]
        known = hist[hist.expense_group != 'RETAIL_GENERAL']
        tpl = (known if not known.empty else hist).iloc[-1]
        d = self._free_day(holder)
        base = self.rng.uniform(700, 900)
        prev = []
        for back in range(5, 0, -1):                              # 5 tháng trước, cùng ngày trong tháng
            pd_ = (d - pd.DateOffset(months=back)).normalize()
            prev.append(self._row(tpl, pd_, merchant=name, merchant_norm=name, item_desc=item,
                                  amount=round(base * self.rng.uniform(0.97, 1.03), 2)))
        trig = self._row(tpl, d, merchant=name, merchant_norm=name, item_desc=item,
                         amount=round(base * self.rng.uniform(0.97, 1.03), 2))
        self.scenarios.append({'id': f'dinh_ky_hop_le_{k:02d}', 'kind': 'dinh_ky_hop_le', 'trigger': trig['txn_id'],
                               'case_txn_ids': [trig['txn_id']], 'evidence': [r['txn_id'] for r in prev], 'hidden': [],
                               'expected': 'co_the_giai_thich', 'cardholder': holder, 'merchant': name})

    def burst(self, k: int):
        holder = self._pick_holder(lambda s: (s.n >= 40) & (s.days >= 15) & (s.per_day <= 2.0) & (s.merchants >= 6))
        hist = self.pos[self.pos.cardholder_id == holder].drop_duplicates('merchant_norm')
        tpls = hist.sample(min(4, len(hist)), random_state=int(self.rng.integers(1e9)))
        d = self._free_day(holder)
        rows = []
        for i in range(8):
            tpl = tpls.iloc[i % len(tpls)]
            rows.append(self._row(tpl, d, amount=round(self.rng.uniform(150, 600), 2)))
        ids = [r['txn_id'] for r in rows]
        self.scenarios.append({'id': f'mua_don_{k:02d}', 'kind': 'mua_don', 'trigger': ids[0], 'case_txn_ids': ids,
                               'evidence': ids, 'hidden': [], 'expected': 'dang_lo_ngai', 'cardholder': holder,
                               'merchant': None})


def build(n: int):
    from src.data_loader import load_pcard
    from src.labels import add_expense_group

    df = add_expense_group(load_pcard())
    p = Planter(df)
    for k in range(n):
        p.split_hidden(k)
        p.recurring_ok(k)
        p.burst(k)
    planted = pd.DataFrame(p.rows)[df.columns]
    full = pd.concat([df, planted], ignore_index=True)
    return full, p.scenarios


def check(eng, scenarios):
    """Giữ các tình huống mà hệ thống thật sự cảnh báo đúng như thiết kế; ghi lý do nếu bỏ."""
    hits = eng.hits
    for s in scenarios:
        h = hits[hits.txn_id == s['trigger']]
        if s['kind'] == 'chia_nho_an':
            r04 = h[h.rule_id == 'R04']
            linked = {i for v in r04.related_txn_ids for i in str(v).split(',') if i}
            s['rule_sees'] = sorted(linked)
            good = not r04.empty and not (set(s['hidden']) & linked)   # R04 thấy, nhưng không thấy giao dịch ẩn
        elif s['kind'] == 'dinh_ky_hop_le':
            good = 'R07' in set(h.rule_id)
        else:
            good = bool(eng.df.loc[eng.df.txn_id.isin(s['case_txn_ids']), 'burst_day_flag'].any())
        s['level'] = max(eng.df.loc[eng.df.txn_id.isin(s['case_txn_ids']), 'final_level'], key=LEVEL_RANK.get)
        s['valid'] = bool(good) and s['level'] != 'Bình thường'
    return [s for s in scenarios if s['valid']]


# ================================================================== chạy
def run(n: int, model: str, tag: str = '', kinds=None, per_kind=None):
    from app.workflow import ACTIONS
    from src.agent import InvestigationAgent
    from src.case import CaseEngine
    from src.llm import explain_case, get_client
    from src.rag import PolicyRetriever

    t0 = time.time()
    full, scenarios = build(n)
    eng, ret = CaseEngine(full), PolicyRetriever()
    valid = check(eng, scenarios)
    if kinds:
        valid = [s for s in valid if s['kind'] in kinds]
    if per_kind:
        seen = {}
        valid = [s for s in valid if seen.setdefault(s['kind'], []).append(s) or len(seen[s['kind']]) <= per_kind]
    print(f'cài {len(scenarios)} tình huống, hệ thống cảnh báo đúng thiết kế: {len(valid)} ({time.time() - t0:.0f}s)')
    (OUT / 'planted_scenarios.json').write_text(json.dumps(scenarios, ensure_ascii=False, indent=1, default=str),
                                                 encoding='utf-8')
    path = OUT / f'agent_planted_{model}{tag}.jsonl'
    done = set()
    if path.exists():
        done = {json.loads(l)['scenario']['id'] for l in path.read_text(encoding='utf-8').splitlines() if l.strip()}
    client = get_client('claude' if model.startswith('claude') else 'groq')
    labels = {k: a.label for k, a in ACTIONS.items()}
    for s in valid:
        if s['id'] in done:
            continue
        ids, level = s['case_txn_ids'], s['level']
        case = eng.case_for(ids, level)
        chunks = ret.retrieve_for_case(eng.retrieval_query(case), rule_ids=[h['rule_id'] for h in case['rule_hits']],
                                       signals=case['anomaly']['signals'], groups=[case['expense_group']['group']])
        rec = {'scenario': s, 'model': model}
        try:
            rec['single'] = explain_case(case, chunks, client=client, model=model)
        except Exception as e:                                    # ghi nhận lỗi, không dừng cả thí nghiệm
            rec['single_error'] = f'{type(e).__name__}: {e}'[:400]
        allowed = [k for k, a in ACTIONS.items() if a.from_status == 'Đang review' and a.role == 'ke_toan'
                   and not (k == 'chap_nhan' and level == 'Cảnh báo cao')]
        try:
            rec['agent'] = InvestigationAgent(eng, ret, client=client, model=model).run(
                eng.representative(ids), allowed, labels, case_txn_ids=ids, level=level)
        except Exception as e:
            rec['agent_error'] = f'{type(e).__name__}: {e}'[:400]
        with path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + '\n')
        a = rec.get('agent')
        print(f"  {s['id']}: {'agent lỗi' if not a else a['report']['recommended_action']} | "
              f"{'' if not a else str(a['usage'].get('prompt_tokens'))} token vào")


# ================================================================== tổng hợp
def cited_by_agent(a: dict) -> set:
    return {e for f in a['report']['findings'] for e in f['evidence']}


def cited_by_single(x: dict) -> set:
    ex = x['explanation']
    text = ' '.join([ex.get('summary', '')] + [r['text'] for r in ex.get('reasons', [])]
                    + list(ex.get('items_to_verify', [])) + list(ex.get('next_steps', [])))
    return set(TXN.findall(text))


def summary(model: str, tag: str = ''):
    rows = [json.loads(l) for l in (OUT / f'agent_planted_{model}{tag}.jsonl').read_text(encoding='utf-8').splitlines() if l]
    recs = []
    for r in rows:
        s, a, x = r['scenario'], r.get('agent'), r.get('single')
        ev, hidden = set(s['evidence']) - {s['trigger']}, set(s['hidden'])
        item = {'kind': s['kind'], 'id': s['id'], 'agent_ok': a is not None}
        if a:
            cited = cited_by_agent(a) - {s['trigger']}
            assess = [f['assessment'] for f in a['report']['findings']]
            action = a['report']['recommended_action']
            item.update(
                recall=len(cited & ev) / len(ev) if ev else None,
                precision=len(cited & ev) / len(cited) if cited else None,
                hidden_found=bool(cited & hidden) if hidden else None,
                has_concern='dang_lo_ngai' in assess, has_mitigating='co_the_giai_thich' in assess, action=action,
                verdict_ok=(('dang_lo_ngai' in assess and action in ('yeu_cau_bo_sung', 'chuyen_phe_duyet'))
                            if s['expected'] == 'dang_lo_ngai'
                            else ('co_the_giai_thich' in assess and action != 'chuyen_phe_duyet')),
                tokens=(a['usage'].get('prompt_tokens') or 0) + (a['usage'].get('completion_tokens') or 0),
                calls=a['usage'].get('llm_calls'), tools=a.get('n_tool_calls'), warnings=len(a.get('warnings', [])),
                latency=a.get('latency_s'))
        if x:
            sc = cited_by_single(x) - {s['trigger']}
            item.update(single_recall=len(sc & ev) / len(ev) if ev else None,
                        single_hidden=bool(sc & hidden) if hidden else None,
                        single_tokens=(x['usage'].get('prompt_tokens') or 0) + (x['usage'].get('completion_tokens') or 0))
        recs.append(item)
    t = pd.DataFrame(recs)
    agg = t.groupby('kind').agg(n=('id', 'size'), agent_ok=('agent_ok', 'sum'), recall=('recall', 'mean'),
                                precision=('precision', 'mean'), hidden_found=('hidden_found', 'mean'),
                                single_recall=('single_recall', 'mean'), single_hidden=('single_hidden', 'mean'),
                                verdict_ok=('verdict_ok', 'mean'), has_mitigating=('has_mitigating', 'mean'),
                                tokens=('tokens', 'mean'), single_tokens=('single_tokens', 'mean'),
                                calls=('calls', 'mean'), tools=('tools', 'mean'), warnings=('warnings', 'mean'),
                                latency=('latency', 'mean'))
    pd.set_option('display.width', 200)
    print(agg.round(3).T.to_string())
    print('\nthao tác đề xuất theo loại:')
    print(t.groupby(['kind', 'action']).size().to_string())
    (OUT / f'agent_planted_{model}{tag}_summary.csv').write_text(agg.round(4).to_csv(), encoding='utf-8')
    return t, agg


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'summary'])
    ap.add_argument('--n', type=int, default=12, help='số tình huống mỗi loại')
    ap.add_argument('--model', default='claude-sonnet-5-5')
    ap.add_argument('--tag', default='', help='hậu tố tên file kết quả, vd _v2')
    ap.add_argument('--kinds', nargs='*', help='chỉ chạy các loại này')
    ap.add_argument('--per-kind', type=int, help='chỉ chạy n tình huống đầu của mỗi loại')
    a = ap.parse_args()
    run(a.n, a.model, a.tag, a.kinds, a.per_kind) if a.cmd == 'run' else summary(a.model, a.tag)
