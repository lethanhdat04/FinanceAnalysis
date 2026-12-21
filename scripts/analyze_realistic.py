"""Thống kê theo hồ sơ và dạng tình huống, chỉ đọc log tại máy."""
import copy
import csv
import json
import statistics
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_realistic import replay
from src.realistic_eval import ARMS, KINDS, evaluate


def output_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(group):
    totals = {name:sum(row[name] for row in group) for name in
              ('verdict','action','evidence','policy','passed','strict','hits','cited','gold',
               'new_hits','new_total','hidden_cited','error','tokens','usd','calls','erased','wrong_context','aligned','routed','extra','no_access','missing_anchor','empty_finding','revised','article_ok','prose','all_checks','exact_set','full','generic_pass')}
    ok = [row for row in group if not row['error']]
    return dict(n=len(group), **totals,
                precision=totals['hits']/totals['cited'] if totals['cited'] else None,
                mean_tokens=statistics.mean(r['tokens'] for r in ok) if ok else None,
                median_s=statistics.median(r['seconds'] for r in ok) if ok else None)


def paired(index, other, metric):
    pairs = [(int(d['reconcile'][metric]),int(d[other][metric])) for d in index.values()]
    diff = [a-b for a,b in pairs]
    # Sensitivity only. Omit one complete template at a time instead of counting two
    # variants as independent measurements of generalisation.
    leave_out = []
    for kind in KINDS:
        leave_out.append(statistics.mean(delta for rec,delta in zip(index.values(),diff)
                                         if rec['reconcile']['kind'] != kind))
    return dict(other=other, metric=metric, new_only=pairs.count((1,0)),
                other_only=pairs.count((0,1)), both_pass=pairs.count((1,1)),
                both_fail=pairs.count((0,0)), difference=statistics.mean(diff),
                omit_min=min(leave_out),omit_max=max(leave_out))


def analyze(folder):
    scores = replay(folder)
    key = {j['gold']['id']:j['gold'] for j in json.loads((folder/'protocol.json').read_text())['jobs']}
    index, details = {}, []
    for item in scores:
        uid,arm = item['id'], item['arm']
        g = key[uid]
        run = json.loads((folder/f'{uid}_{arm}.json').read_text())['result']
        r = run.get('report') or {}
        stripped = copy.deepcopy(run)
        for f in (stripped.get('report') or {}).get('findings',[]):
            f['evidence'] = [t for t in f['evidence'] if t==g['trigger']]
        item['erased'] = evaluate(g,stripped)['passed'] and bool(g['refs'])
        item['wrong_context'] = len(set(r.get('context_ids',[])) & set(g['refs']))
        item['no_access'] = len(set(run.get('observed_ids',[])) & set(g['refs'])) < g['minimum']
        fs = r.get('findings',[])
        item['missing_anchor'] = g['trigger'] not in {t for f in fs for t in f['evidence']}
        item['empty_finding'] = any(not f['evidence'] for f in fs)
        item['revised'] = bool(run.get('revisions'))
        item['article_ok'] = any(c['article_id']==g['article'] for c in r.get('citations',[]))
        negative = copy.deepcopy(run)
        for f in (negative.get('report') or {}).get('findings',[]):
            f['text'] = 'Cần kiểm tra.'
        item['generic_pass'] = evaluate(g,negative)['all_checks']
        index.setdefault(uid,{})[arm] = item
        reasons = [k for k in ['verdict','action','evidence','policy','prose'] if not item[k]]
        details.append(dict(id=uid,kind=g['kind'],arm=arm,primary=item['all_checks'],prose=item['prose'],aligned=item['aligned'],
                            missing_anchor=item['missing_anchor'],empty_finding=item['empty_finding'],
                            revised=item['revised'],article_ok=item['article_ok'],insufficient_visible=item['no_access'],failed='+'.join(reasons),
                            expected=g['verdict'],observed=r.get('final_assessment'),
                            expected_step=g['action'],observed_step=r.get('recommended_action'),
                            article=g['article'],cited_articles=','.join(c['article_id'] for c in r.get('citations',[])),
                            hidden_cited=item['hidden_cited'],erased=item['erased'],
                            context_count=len(set(r.get('context_ids',[]))),
                            warnings=len(run.get('warnings',[])),error=run.get('error','')))
    assert len(index)==len(key) and all(set(d)==set(ARMS) for d in index.values())
    groups = [dict(arm=a,kind=k,**aggregate([r for r in scores if r['arm']==a and
                                            (k=='all' or r['kind']==k)]))
              for a in ARMS for k in ('all',*KINDS)]
    comparisons = [paired(index,a,m) for a in ('evidence',) for m in ('passed','strict','aligned','verdict','evidence','prose','all_checks','full')]
    cm = Counter((d['arm'],d['expected'],d['observed']) for d in details)
    output_csv(folder/'by_kind.csv',groups)
    output_csv(folder/'paired.csv',comparisons)
    output_csv(folder/'errors.csv',details)
    output_csv(folder/'confusion.csv',[dict(arm=a,expected=x,observed=y,n=n) for (a,x,y),n in cm.items()])
    for row in comparisons:
        print(row)


if __name__=='__main__':
    analyze(Path(sys.argv[1]))
