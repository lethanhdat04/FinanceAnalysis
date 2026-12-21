"""Tái lập bảng thực nghiệm bất thường từ dữ liệu gốc, không ghi đè model triển khai."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_loader import load_pcard
from src.labels import add_expense_group
from src.anomaly import (period_features, train_iforest, anomaly_score, zscore_baseline,
                         inject_anomalies, apply_injection, ALL_FEATURES, DAY_FEATURES,
                         day_flags_to_transactions, build_day_features)
from src.rules import run_rules, risk_level, load_reference


def evaluate(name, y, scores):
    y = np.asarray(y, dtype=bool)
    s = np.asarray(scores)
    print(name, 'N', len(y), 'positive', y.sum(), 'AUC', roc_auc_score(y,s),
          'AP', average_precision_score(y,s), 'hits top 1%, 3%',
          [(s[y] >= np.quantile(s, q)).sum().item() for q in (.99, .97)])


def main():
    start, end, valid_end, test_end = map(pd.Period, ['2025-10','2026-03','2026-05','2026-08'])
    df = add_expense_group(load_pcard())
    df = df.loc[df.post_date <= test_end.end_time].copy()
    df['month'] = df.post_date.dt.to_period('M')
    inj = inject_anomalies(df, valid_end + 1, seed=7)
    full = apply_injection(df, inj)
    train, day_train = period_features(df, start, end)
    valid, day_valid = period_features(df, end+1, valid_end)
    test, day_test = period_features(full, valid_end+1, test_end)
    print('train, validation',len(train),len(valid),len(day_train),len(day_valid))
    y = full.loc[test.index, 'is_injected']
    assert y.sum() == len(inj)
    model = train_iforest(train)
    scores = anomaly_score(model,test)
    evaluate('z',y,zscore_baseline(test))
    evaluate('IF15',y,anomaly_score(train_iforest(train,features=ALL_FEATURES),test))
    evaluate('IF8',y,scores)
    keys = ['cardholder_id','tx_date']
    bursts = inj.loc[inj.inject_type.eq('burst'), keys].drop_duplicates()
    yd = day_test.set_index(keys).index.isin(bursts.set_index(keys).index)
    assert yd.sum() == len(bursts)
    dm = train_iforest(day_train,features=DAY_FEATURES)
    evaluate('Poisson',yd,day_test.poisson_surprise)
    ds = anomaly_score(dm,day_test)
    evaluate('IF day',yd,ds)
    th = anomaly_score(model,valid).quantile(.99)
    dh = anomaly_score(dm,day_valid).quantile(.99)
    print('thresholds', th, dh, 'fixed day hits', (ds[yd]>=dh).sum())
    all_days = build_day_features(full)
    flag = day_flags_to_transactions(full, all_days, anomaly_score(dm,all_days)>=dh)
    budgets, approved = load_reference()
    rules = risk_level(full,run_rules(full,budgets=budgets,approved=approved))
    comp = pd.DataFrame(dict(kind=full.loc[test.index,'inject_type'],rule=rules.loc[test.index]!='Bình thường',
                             tx=scores>=th, both=(scores>=th)|flag.loc[test.index]))[y==1]
    comp['union'] = comp.rule | comp.both
    comp['top3'] = scores.loc[comp.index]>=scores.quantile(.97)
    print(comp.groupby('kind').sum(),comp.drop(columns='kind').sum())
    real, days = period_features(df,valid_end+1,test_end)
    mask = df.month>valid_end
    tx = (anomaly_score(model,real)>=th).reindex(df.index,fill_value=False)
    day = day_flags_to_transactions(df,days,anomaly_score(dm,days)>=dh)
    normal = risk_level(df,run_rules(df,budgets=budgets,approved=approved))=='Bình thường'
    print('real test, tx, day, combined, model only',mask.sum(),*(int((mask & x).sum())
          for x in (tx,day,tx|day,(tx|day)&normal)))


if __name__ == '__main__':
    main()
