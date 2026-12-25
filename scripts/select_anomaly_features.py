"""Chọn lại đặc trưng của mô hình giao dịch chỉ trên 04–05/2026, rồi báo cáo một lần trên 06–08/2026.

Bộ 8 đặc trưng đang dùng từng được chọn trên chính kỳ kiểm tra. Script này chèn bất thường giả lập vào kỳ chọn
ngưỡng, loại dần từng đặc trưng theo AP, và chỉ chấm kỳ kiểm tra sau khi đã chốt. Không ghi đè mô hình triển khai.
"""
from pathlib import Path
import sys

import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.anomaly import ALL_FEATURES, FEATURES, apply_injection, build_features, inject_anomalies
from src.data_loader import load_pcard
from src.labels import add_expense_group

P = pd.Period
TRAIN, VALID, TEST = (P('2025-10'), P('2026-03')), (P('2026-04'), P('2026-05')), (P('2026-06'), P('2026-08'))


def period(df, start, end):
    d = df[df['month'] <= end]
    return build_features(d).loc[lambda x: d.loc[x.index, 'month'].between(start, end)]


def injected(df, start, end, seed=7):
    d = df[df['month'] <= end]
    full = apply_injection(d, inject_anomalies(d, start, seed=seed))
    x = period(full, start, end)
    return x, full.loc[x.index, 'is_injected'].astype(bool)


def score(feats, train, x, y, seed=42):
    m = IsolationForest(n_estimators=300, max_samples=4096, random_state=seed, n_jobs=1).fit(train[feats])
    s = pd.Series(-m.score_samples(x[feats]), index=x.index)
    return dict(ap=average_precision_score(y, s), auc=roc_auc_score(y, s),
                top1=(s[y] >= s.quantile(.99)).mean(), top3=(s[y] >= s.quantile(.97)).mean())


def main():
    df = add_expense_group(load_pcard())
    df['month'] = df['post_date'].dt.to_period('M')
    df = df[df['month'] <= TEST[1]].copy()
    train = period(df, *TRAIN)
    xv, yv = injected(df, *VALID)
    print('valid', len(xv), int(yv.sum()), flush=True)

    with Parallel(n_jobs=6) as pool:
        cur, path = list(ALL_FEATURES), []
        path.append((cur, score(cur, train, xv, yv)))
        while len(cur) > 4:
            cands = [[f for f in cur if f != out] for out in cur]
            res = pool(delayed(score)(c, train, xv, yv) for c in cands)
            i = max(range(len(cands)), key=lambda k: res[k]['ap'])
            print(len(cands[i]), 'bỏ', cur[i], {k: round(v, 3) for k, v in res[i].items()}, flush=True)
            cur = cands[i]
            path.append((cur, res[i]))
    best = max(path, key=lambda t: t[1]['ap'])[0]
    print('chọn trên 04-05/2026:', len(best), best)

    xt, yt = injected(df, *TEST)
    for name, feats in [('15', ALL_FEATURES), ('8 đang dùng', FEATURES), (f'{len(best)} chọn lại', best)]:
        for part, x, y in [('valid', xv, yv), ('test', xt, yt)]:
            r = [score(feats, train, x, y, seed) for seed in (42, 1, 2)]
            print(name, part, {k: [round(q[k], 3) for q in r] for k in r[0]}, flush=True)


if __name__ == '__main__':
    main()
