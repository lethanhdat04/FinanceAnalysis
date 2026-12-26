"""Chấm lại các lời giải thích đã lưu trong ứng dụng bằng bộ kiểm chứng hiện tại, không gọi mô hình ngôn ngữ.

Đầu vào là hai tệp JSONL xuất từ cơ sở dữ liệu (chứa tên người chi nên không đưa vào repo):
  explanations.jsonl: {id, case_id, kind, created_at, payload}      case_txns.jsonl: {case_id, txn_ids}
Chạy: .venv/Scripts/python scripts/evaluate_saved_explanations.py <explanations.jsonl> <case_txns.jsonl>
Bản gốc của mô hình được chấm với đúng các điều quy chế đã đưa vào lúc sinh; hồ sơ được dựng lại từ dữ liệu.
"""
import collections
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.case import CaseEngine  # noqa: E402
from src.llm import validate_explanation  # noqa: E402

OUT = ROOT / 'data' / 'processed' / 'llm_runs' / 'explain_app_claude-sonnet-5-5_summary.json'
PRICE = (2.0, 10.0)              # USD cho một triệu token vào, ra


def read(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]


def kind_of(w: str) -> str:
    for key, name in (('đã loại', 'trích dẫn bị loại'), ('Lý do nhắc tới', 'mã quy tắc không có trong hồ sơ'),
                      ('không nêu mã', 'lý do quy tắc thiếu mã'), ('Không có trích dẫn', 'không còn trích dẫn')):
        if key in w:
            return name
    return w.split(':')[0][:70]


def main(expl_path, txns_path):
    recs = [r for r in read(expl_path) if r['kind'] == 'giai_thich']
    txns = {r['case_id']: r['txn_ids'] for r in read(txns_path)}
    eng, rows, warns = CaseEngine(), [], []
    for r in recs:
        p = r['payload']
        case = eng.case_for(txns[r['case_id']], p['risk']['final_level'], p['risk'].get('calibrations', ()))
        chunks = [SimpleNamespace(id=k, text=v['text']) for k, v in p['articles'].items()]
        e = copy.deepcopy(p['raw_explanation'])
        n_cit = len(e['citations'])
        w = validate_explanation(e, chunks, case)
        hits = {h['rule_id'] for h in case['rule_hits']}
        refs = {x['ref'] for x in e['reasons'] if x['source'] == 'rule' and x['ref']}
        rows.append({'same_txn': case['txn_id'] == p['txn_id'], 'same_rule_level': case['risk']['rule_level'] == p['risk']['rule_level'],
                     'cit': n_cit, 'ok': len(e['citations']), 'hits': len(hits), 'covered': len(hits & refs), 'fake': len(refs - hits),
                     'warned': bool(w), 'warned_then': bool(p['warnings']), 'latency': p['latency_s'],
                     'tin': p['usage']['prompt_tokens'], 'tout': p['usage']['completion_tokens'], 'level': p['risk']['final_level']})
        warns += [(r['id'], x) for x in w]
    tot = lambda k: int(sum(x[k] for x in rows))
    cost = [(x['tin'] * PRICE[0] + x['tout'] * PRICE[1]) / 1e6 for x in rows]
    out = {
        'n': len(rows), 'models': dict(collections.Counter(r['payload']['model'] for r in recs)),
        'levels': dict(collections.Counter(x['level'] for x in rows)),
        'case_rebuilt_same': {'txn': tot('same_txn'), 'rule_level': tot('same_rule_level')},
        'citations': tot('cit'), 'citations_ok': tot('ok'), 'rule_hits': tot('hits'), 'rule_hits_covered': tot('covered'),
        'fake_rules': tot('fake'), 'cases_with_warning': tot('warned'), 'cases_with_warning_when_generated': tot('warned_then'),
        'warning_kinds': dict(collections.Counter(kind_of(x) for _, x in warns)),
        'tokens_mean': round(float(np.mean([x['tin'] + x['tout'] for x in rows]))),
        'latency_median_s': float(np.median([x['latency'] for x in rows])), 'cost_mean_usd': round(float(np.mean(cost)), 4),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=1))
    for i, x in warns:
        print(i, x[:260])


if __name__ == '__main__':
    main(*sys.argv[1:3])
