"""Hồ sơ số liệu của dữ liệu giao dịch, làm căn cứ cho LLM dựng quy chế chi tiêu và phản hồi kế toán mô phỏng.

Dữ liệu thật không có quy chế hay kết luận của kế toán, nên hai thứ đó sẽ do LLM sinh ra. Để quy chế sát với dữ liệu
(mức chi, danh mục, nhà cung cấp, thời gian, các hành vi đáng ngờ có thật), script này tóm tắt dữ liệu thành
data/reference/data_profile.json – file đưa vào prompt ở bước sau – và in bản tóm tắt.

  .venv/Scripts/python scripts/build_data_profile.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_loader import load_pcard  # noqa: E402
from src.features import GENERIC_DESC  # noqa: E402
from src.labels import GROUPS, add_expense_group  # noqa: E402
from src.window import window_stats  # noqa: E402

OUT = ROOT / 'data' / 'reference' / 'data_profile.json'
QS = [0.5, 0.75, 0.9, 0.95, 0.99]
SENSITIVE = {
    'tiền mặt / chuyển tiền': r'WIRE TRANSFER|MONEY ORDER|POI FUNDING|QUASI CASH|FINANCIAL INSTITUTION',
    'rượu bia, quán bar': r'PACKAGE STORES|DRINKING PLACES',
    'cờ bạc, cá cược': r'BETTING|GAMBLING|LOTTER',
    'khách sạn có casino': r'CASINO',
    'trang sức, đá quý': r'JEWELRY|PRECIOUS STONES',
    'thuốc lá, xì gà': r'CIGAR|TOBACCO',
    'massage, spa': r'MASSAGE|HEALTH AND BEAUTY SPA',
    'thẻ quà tặng': r'GIFT CARD|STORED VALUE',
}


def q(s: pd.Series) -> dict:
    return {f'p{int(k * 100)}': round(float(v), 2) for k, v in s.quantile(QS).items()} | {'max': round(float(s.max()), 2)}


def bunching(amount: pd.Series, limits=(1000, 2500, 5000, 10000), width=0.02) -> list[dict]:
    """Số giao dịch ngay dưới / ngay trên một mức tròn (±2%). Dưới nhiều hơn hẳn trên là dấu hiệu có hạn mức thật."""
    out = []
    for L in limits:
        below = int(((amount >= L * (1 - width)) & (amount < L)).sum())
        above = int(((amount > L) & (amount <= L * (1 + width))).sum())
        out.append({'limit': L, 'below_2pct': below, 'above_2pct': above, 'ratio': round(below / max(above, 1), 2)})
    return out


def agency_type(name: str) -> str:
    n = name.upper()
    if 'UNIVERSITY' in n or 'COLLEGE' in n or 'UNIV' in n or 'SCHOOL' in n:
        return 'giáo dục (đại học, cao đẳng)'
    if 'HOSPITAL' in n or 'HEALTH' in n or 'MEDICAL' in n:
        return 'y tế'
    return 'cơ quan, sở, ban ngành'


def main():
    df = add_expense_group(load_pcard())
    pos = df[df['amount'] > 0].copy()
    neg = df[df['amount'] < 0]
    p = {}

    p['overview'] = {
        'transactions': len(df), 'purchases': len(pos), 'refunds': len(neg),
        'period': f"{df['tx_date'].min():%Y-%m-%d} – {df['tx_date'].max():%Y-%m-%d}",
        'months': int(df['month'].nunique()), 'agencies': int(df['agency_id'].nunique()),
        'cardholders': int(df['cardholder_id'].nunique()), 'merchants': int(df['merchant_norm'].nunique()),
        'total_spend_usd': round(float(pos['amount'].sum()), 2), 'refund_total_usd': round(float(-neg['amount'].sum()), 2),
        'currency': 'USD', 'fiscal_year_note': 'Năm tài chính của bang Oklahoma: 1/7 – 30/6',
    }
    p['amount'] = {'quantiles': q(pos['amount']), 'bunching_below_round_limits': bunching(pos['amount']),
                   'share_round_dollar': round(float((pos['amount'] % 1 == 0).mean()), 3),
                   'share_multiple_of_100': round(float((pos['amount'] % 100 == 0).mean()), 3)}

    ag = pos.groupby(['agency_id', 'agency']).agg(n=('amount', 'size'), spend=('amount', 'sum'), median=('amount', 'median'),
                                                   cardholders=('cardholder_id', 'nunique')).reset_index()
    ag['type'] = ag['agency'].map(agency_type)
    p['agencies'] = {
        'by_type': ag.groupby('type').agg(agencies=('agency', 'size'), spend=('spend', 'sum')).round(2).reset_index().to_dict('records'),
        'top15_by_spend': ag.nlargest(15, 'spend').round(2).drop(columns='agency_id').to_dict('records'),
        'share_top10_spend': round(float(ag.nlargest(10, 'spend')['spend'].sum() / ag['spend'].sum()), 3),
    }

    grp = []
    for g, d in pos.groupby('expense_group'):
        grp.append({'group': g, 'name': GROUPS.get(g, g), 'n': len(d), 'share_n': round(len(d) / len(pos), 3),
                    'spend': round(float(d['amount'].sum()), 2), 'share_spend': round(float(d['amount'].sum() / pos['amount'].sum()), 3),
                    'quantiles': q(d['amount']), 'weekend_share': round(float((d['tx_date'].dt.dayofweek >= 5).mean()), 3),
                    'top_merchants': d['merchant_norm'].value_counts().head(5).index.tolist()})
    p['expense_groups'] = sorted(grp, key=lambda x: -x['spend'])

    # mức chi theo người chi mỗi tháng
    ch = pos.groupby(['cardholder_id', 'month']).agg(n=('amount', 'size'), spend=('amount', 'sum'))
    p['per_cardholder_month'] = {'transactions': q(ch['n'].astype(float)), 'spend': q(ch['spend'])}
    day = pos.groupby(['cardholder_id', 'tx_date']).agg(n=('amount', 'size'), spend=('amount', 'sum'))
    p['per_cardholder_day'] = {'transactions': q(day['n'].astype(float)), 'spend': q(day['spend'])}

    # thời gian
    holidays = set(USFederalHolidayCalendar().holidays(pos['tx_date'].min(), pos['tx_date'].max()))
    monthly = pos.groupby('month')['amount'].agg(['size', 'sum'])
    p['time'] = {
        'weekday_share': {d: round(float(v), 3) for d, v in
                          pos['tx_date'].dt.day_name().value_counts(normalize=True).items()},
        'weekend_share': round(float((pos['tx_date'].dt.dayofweek >= 5).mean()), 3),
        'federal_holiday_share': round(float(pos['tx_date'].isin(holidays).mean()), 4),
        'monthly_spend': [{'month': str(m), 'n': int(r['size']), 'spend': round(float(r['sum']), 2)} for m, r in monthly.iterrows()],
        'posting_lag_days': q((pos['post_date'] - pos['tx_date']).dt.days.astype(float)),
        'share_posted_after_30_days': round(float(((pos['post_date'] - pos['tx_date']).dt.days > 30).mean()), 4),
    }

    # nhà cung cấp
    mc = pos.groupby('merchant_norm').agg(n=('amount', 'size'), spend=('amount', 'sum'), agencies=('agency_id', 'nunique'),
                                          cardholders=('cardholder_id', 'nunique'))
    first_month = pos.groupby('merchant_norm')['month'].min()
    p['merchants'] = {
        'top15_by_n': mc.nlargest(15, 'n').round(2).reset_index().to_dict('records'),
        'share_top10_n': round(float(mc.nlargest(10, 'n')['n'].sum() / len(pos)), 3),
        'share_amazon_n': round(float(pos['merchant_norm'].str.contains('AMAZON|AMZN').mean()), 3),
        'share_merchants_single_cardholder': round(float((mc['cardholders'] == 1).mean()), 3),
        'new_merchants_per_month': {str(m): int(v) for m, v in first_month.value_counts().sort_index().items()},
    }

    # chứng từ / mô tả
    p['descriptions'] = {
        'share_generic_desc': round(float(pos['item_desc'].str.upper().isin(GENERIC_DESC).mean()), 3),
        'share_generic_desc_amount_ge_1000': round(float(pos.loc[pos['amount'] >= 1000, 'item_desc'].str.upper().isin(GENERIC_DESC).mean()), 3),
        'examples_informative': pos.loc[~pos['item_desc'].str.upper().isin(GENERIC_DESC), 'item_desc'].sample(10, random_state=1).tolist(),
    }

    # danh mục nhạy cảm có thật trong dữ liệu
    sens = []
    for label, pat in SENSITIVE.items():
        m = pos['mcc_desc'].str.upper().str.contains(pat, regex=True, na=False)
        if m.any():
            sens.append({'category': label, 'n': int(m.sum()), 'spend': round(float(pos.loc[m, 'amount'].sum()), 2),
                         'mcc_examples': pos.loc[m, 'mcc_desc'].value_counts().head(3).index.tolist(),
                         'amount_quantiles': q(pos.loc[m, 'amount'])})
    p['sensitive_categories'] = sens

    # các mẫu hành vi đáng ngờ có thật
    s = pos.sort_values(['tx_date', 'txn_id'])
    g = s.groupby(['cardholder_id', 'merchant_norm', 'amount'], sort=False)
    gap = (s['tx_date'] - g['tx_date'].shift()).dt.days
    same_day = s.groupby(['cardholder_id', 'merchant_norm', 'tx_date'])['amount'].agg(['size', 'sum', 'max'])
    split_like = same_day[(same_day['size'] >= 2) & (same_day['sum'] > 5000) & (same_day['max'] < 5000)]
    w7 = window_stats(pos, ['cardholder_id'], 1)['count']
    p['patterns'] = {
        'same_amount_same_merchant_within_3_days': int((gap <= 3).sum()),
        'same_day_same_merchant_total_over_5000_each_below': {'groups': len(split_like),
                                                              'transactions': int(split_like['size'].sum())},
        'over_5000_single_purchase': int((pos['amount'] > 5000).sum()),
        'cardholder_days_with_10plus_purchases': int((day['n'] >= 10).sum()),
        'max_purchases_one_cardholder_one_day': int(w7.max()),
    }

    OUT.write_text(json.dumps(p, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print(f'Đã ghi {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)')
    return p


if __name__ == '__main__':
    pr = main()
    print(json.dumps({k: pr[k] for k in ['overview', 'amount', 'per_cardholder_month', 'patterns']}, ensure_ascii=False, indent=1))
