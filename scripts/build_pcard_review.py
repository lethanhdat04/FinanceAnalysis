"""Build two blind review packets from the closed PCard snapshot. No network or model."""
import hashlib
import html
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_loader import load_pcard
from src.features import GENERIC_DESC
from src.labels import add_expense_group
from src.rules import load_reference, run_rules

SEED = 4152026
QUOTA = dict(R03=15, R04=15, R05=10, R02=10, R07=10, R01=15, ML=15, control=10)
DEMO = ['202507-009051', '202608-017161', '202608-009044', '202508-034525', '202605-012426']
FLAGS = ['anomaly_tx_flag', 'burst_day_flag', 'in_review']


def sample(d, pools, excluded, quotas=QUOTA):
    rng = random.Random(SEED)
    used = set(excluded)
    rows = []
    for layer, n in quotas.items():
        candidates = sorted(pools[layer])
        rng.shuffle(candidates)
        chosen = []
        for t in candidates:
            owner = d.at[t, 'cardholder_id']
            if owner in used:
                continue
            used.add(owner)
            chosen.append(t)
            if len(chosen) == n:
                break
        if len(chosen) != n:
            raise ValueError(f'{layer}: only {len(chosen)} independent owners')
        for i, t in enumerate(chosen):
            rows.append(dict(txn_id=t, stratum=layer, split='dev' if i < n*2//5 else 'test'))
    return pd.DataFrame(rows)


def select(df, hits, flags):
    if flags.txn_id.duplicated().any() or not flags.txn_id.isin(df.txn_id).all():
        raise ValueError('Snapshot IDs do not match')
    if flags[FLAGS].isna().any().any() or not all(flags[k].dtype == bool for k in FLAGS):
        raise ValueError('Expected boolean flags')
    d = df.set_index('txn_id', verify_integrity=True).join(flags.set_index('txn_id')[FLAGS])
    d[FLAGS] = d[FLAGS].eq(True)
    burst = d.burst_day_flag
    total = len(d[burst & d.in_review].drop_duplicates(['cardholder_id', 'tx_date'])) + int((~burst & d.in_review).sum())
    if len(d) != 485616 or total != 39560 or str(d.post_date.max().date()) != '2026-08-31':
        raise ValueError(f'Unexpected snapshot {len(d)}, {total}, {d.post_date.max()}')
    previous = list(DEMO)
    for rule in ['R03', 'R04']:
        previous.extend(hits[hits.rule_id == rule].sort_values('txn_id').sample(100, random_state=415).txn_id)
    excluded = set(d.loc[previous].cardholder_id) | set(d[d.last_name.str.upper() == 'BAUDENDISTEL'].cardholder_id)
    eligible = d.amount.gt(0) & d.post_date.ge('2026-06-01') & d.cardholder_id.ne('')
    pools = {}
    for rule in QUOTA:
        if rule.startswith('R'):
            h = hits[hits.rule_id == rule]
            if rule == 'R05':
                h = h[h.severity == 'Cao']
            pools[rule] = set(h.txn_id) & set(d.index[eligible & d.in_review])
    clear = eligible & ~d.index.isin(hits.txn_id) & (d.post_date-d.tx_date).dt.days.le(30)
    ml = burst | d.anomaly_tx_flag
    pools['ML'] = d.index[clear & ml & d.in_review]
    pools['control'] = d.index[clear & ~ml & ~d.in_review]
    plan = sample(d, pools, excluded)
    plan['rules'] = plan.txn_id.map(hits.groupby('txn_id').rule_id.agg(','.join)).fillna('')
    return d, plan.join(d[FLAGS], on='txn_id')


GUIDE = """<meta charset="utf-8"><title>Đối chiếu PCard</title><style>
body{font:17px/1.5 system-ui;margin:3% auto;width:94%;max-width:1180px;color:#142f47}
summary{cursor:pointer;padding:10px;font-weight:bold;background:#e6f4f2;margin:6px 0}
table{font:14px system-ui;border-collapse:collapse;width:100%}th,td{padding:6px;border:1px solid #c4d3dc}
th{background:#183c54;color:white}tbody tr:first-child{background:#fff0ca}details{overflow:auto}
</style><h1>Đối chiếu giao dịch PCard</h1>
<p>Mở từng mã và điền đúng dòng trong Phieu.csv (UTF-8). Chấm độc lập trước khi trao đổi.
Dòng G01 màu vàng là giao dịch cần xem. Các dòng khác cùng mã người chi quy ước, có thể trùng người do viết tắt.
Mã cửa hàng và mô tả chỉ so sánh trong một hồ sơ. Mã mô tả trùng chưa chứng minh cùng đơn.
Giá trị âm chỉ là ứng viên hoàn tiền. Dữ liệu chốt 31/08/2026, có thể thiếu khoản ghi sổ sau đó.
Ngữ cảnh chọn lọc tối đa 20 dòng bổ sung ngoài các dòng liên kết trực tiếp. Tên và nội dung gốc đã được lược bỏ.
Không cố xác định danh tính hay liên kết lại với nguồn công khai.</p>
<p><b>Quy ước giả định của đồ án</b> · Đề nghị kiểm tra nếu mô tả chung từ 1.000 USD, mỗi khoản vượt 5.000 USD,
các khoản từ 1.000 đến dưới 5.000 USD cùng cửa hàng cộng từ 5.000 trong ba ngày liên tiếp,
hoặc hai khoản bằng nhau từ 100 USD cách nhau tối đa ba ngày tại cùng cửa hàng (lưu ý ngoại lệ lưu trú và hàng không).
So sánh lũy kế tháng của đơn vị theo nhóm với ngân sách giả định. Đối chiếu danh sách cửa hàng từ 500 USD.
Xem xét cả bất thường về giá, tần suất và chứng từ còn thiếu. Đây là tín hiệu để kiểm tra, không phải nhãn gian lận.</p>
<p><b>Điền phiếu</b> · risk = 0 nếu chưa thấy dấu hiệu, 1 nếu cần làm rõ, 2 nếu cần ưu tiên xem, U nếu thiếu căn cứ để xếp mức.
action = xem_lai, xin_chung_tu, chuyen_quan_ly hoặc khong_them. evidence = mã ngoài G01 cần đối chiếu, cách nhau bởi dấu cách
(ví dụ G02 G04), NONE nếu không có hoặc U nếu chưa rõ. reason = một câu nêu căn cứ và điều chưa biết.
Không bỏ trống ô. Gửi lại riêng file CSV cho người tổng hợp.</p>"""


def context(d, panel, t, linked):
    anchor = d.loc[t]
    days = (panel.tx_date - anchor.tx_date).dt.days
    same = panel.merchant_norm.eq(anchor.merchant_norm)
    nearby = days.eq(0) | (same & (days.abs().le(30) | (days.between(0, 60) & panel.amount.lt(0))
                             | (days.between(-183, -1) & panel.item_desc.eq(anchor.item_desc))))
    pool = panel.loc[nearby].drop(index=list(linked | {t}), errors='ignore').copy()
    pool['gap'] = days.abs()
    others = [uid for uid in pool.sort_values(['gap', 'txn_id']).index if uid != t and uid not in linked]
    ids = [t] + sorted(linked | set(others[:20]), key=lambda i: (d.at[i, 'tx_date'], i))
    if set(ids)-set(panel.index) or len(ids) != len(set(ids)):
        raise ValueError('Unexpected linked transaction')
    return ids, max(0, len(others)-20)


def build(df, hits, flags_path, out):
    flags = pd.read_csv(flags_path, true_values=['t'], false_values=['f'])
    d, plan = select(df, hits, flags)
    budgets, approved = load_reference()
    keys = ['agency_id', 'expense_group', 'month']
    budgets['month'] = pd.PeriodIndex(budgets.month, freq='M')
    d = d.join(budgets.set_index(keys, verify_integrity=True).budget, on=keys)
    d['cum'] = d.sort_values(['tx_date', 'txn_id']).groupby(keys).amount.cumsum()
    panels = d.groupby('cardholder_id').indices
    details = {}
    lookup = []
    out.mkdir(parents=True, exist_ok=False)
    for t in plan.txn_id:
        anchor = d.loc[t]
        links = set(filter(None, ','.join(hits.loc[hits.txn_id == t, 'related_txn_ids'].dropna()).split(',')))
        ids, omitted = context(d, d.iloc[panels[anchor.cardholder_id]], t, links)
        merchants, items, table = {}, {}, []
        for j, uid in enumerate(ids, 1):
            r = d.loc[uid]
            code = f'G{j:02}'
            lookup.append(dict(anchor=t, alias=code, txn_id=uid))
            merchant = merchants.setdefault(r.merchant_norm, f'C{len(merchants)+1}')
            item = 'Chung' if r.item_desc.upper() in GENERIC_DESC else items.setdefault(r.item_desc, f'M{len(items)+1}')
            table.append([code, r.tx_date.date(), r.post_date.date(), f'{r.amount:,.2f}', merchant, item,
                          r.expense_group, 'Có' if r.merchant_norm in approved else 'Không'])
        budget = f'{anchor.budget:,.2f}' if pd.notna(anchor.budget) else 'chưa có'
        info = f'<p>Tháng {anchor.month} · Lũy kế đến G01 {anchor["cum"]:,.2f} USD · Ngân sách {budget} USD · Lược bớt {omitted} dòng.</p>'
        details[t] = info + pd.DataFrame(table, columns=['Mã','Ngày chi','Ghi sổ','USD','Cửa hàng','Mô tả','Nhóm','Trong danh sách']).to_html(index=False)
    pd.DataFrame(lookup).to_csv(out/'links.csv', index=False)
    for i in (1, 2):
        folder = out/f'R{i}'
        folder.mkdir()
        order = plan.sample(frac=1, random_state=SEED+i).index
        labels = [f'P{i}-{j+1:03}' for j in range(len(order))]
        plan.loc[order, f'R{i}'] = labels
        chunks = [GUIDE]
        for k, label in zip(order, labels):
            t = plan.at[k, 'txn_id']
            chunks.append(f'<details><summary>{html.escape(label)}</summary>{details[t]}</details>')
        (folder/'Ho_so.html').write_text('\n'.join(chunks), encoding='utf-8')
        pd.DataFrame(dict(id=labels, risk='', action='', evidence='', reason='')).to_csv(
            folder/'Phieu.csv', encoding='utf-8-sig', index=False)
    plan.to_csv(out/'key.csv', index=False)
    meta = dict(seed=SEED, quotas=QUOTA, cutoff='2026-08-31', n=len(df), cases=39560,
                flags_sha256=hashlib.sha256(flags_path.read_bytes()).hexdigest(),
                files={str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(out.rglob('*')) if p.is_file()})
    (out/'manifest.json').write_text(json.dumps(meta, indent=2))
    print(pd.crosstab(plan.stratum, plan.split), 'multi-rule', plan.rules.str.contains(',').sum())


if __name__ == '__main__':
    data = add_expense_group(load_pcard())
    b, a = load_reference()
    build(data, run_rules(data, budgets=b, approved=a), Path(sys.argv[1]), Path(sys.argv[2]))
