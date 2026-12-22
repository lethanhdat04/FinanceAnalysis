"""Aggregate two independent CSVs. Keep unresolved cases visible and separate dev/test."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def validate(rows, aliases, links):
    results = {}
    for row in rows:
        code = row['id'].strip()
        if code not in aliases or code in results:
            raise ValueError(f'Unknown or duplicate ID {code}')
        t = aliases[code]
        risk, action, why, evidence = (row[k].strip() for k in ['risk','action','reason','evidence'])
        if risk not in {'0','1','2','U'} or action not in {'xem_lai','xin_chung_tu','chuyen_quan_ly','khong_them'} or not why:
            raise ValueError(f'Incomplete rating {code}')
        ids = evidence.split()
        if not ids or len(set(ids)) != len(ids) or (evidence not in {'U','NONE'} and not set(ids) <= links[t]-{'G01'}):
            raise ValueError(f'Invalid evidence {code}')
        results[code] = (risk, action, sorted(ids))
    if results.keys() != aliases.keys():
        raise ValueError('Missing ratings')
    return {aliases[k]: v for k,v in results.items()}


def agreement(pairs, ordinal=False):
    if not pairs:
        return dict(n=0, same=0, kappa=None)
    n = len(pairs)
    left, right = map(Counter, zip(*pairs))
    def loss(x,y):
        return abs(int(x)-int(y)) if ordinal else int(x != y)
    observed = sum(loss(x,y) for x,y in pairs)/n
    expected = sum(loss(x,y)*left[x]*right[y] for x in left for y in right)/n**2
    return dict(n=n, same=sum(x==y for x,y in pairs), kappa=round(1-observed/expected, 4) if expected else None)


def score(folder, files):
    key = read(folder/'key.csv')
    if len(key) != 100 or len({r['txn_id'] for r in key}) != 100:
        raise ValueError('Expected 100 unique transactions')
    links = defaultdict(set)
    for row in read(folder/'links.csv'):
        links[row['anchor']].add(row['alias'])
    a,b = [validate(read(path), {r[f'R{i}']:r['txn_id'] for r in key}, links)
           for i,path in enumerate(files,1)]
    result = {}
    for split in ['dev','test']:
        ids = [r['txn_id'] for r in key if r['split']==split]
        risk = [(a[t][0],b[t][0]) for t in ids]
        result[split] = dict(risk_with_U=agreement(risk),
            risk_linear=agreement([(x,y) for x,y in risk if 'U' not in (x,y)], True),
            action=agreement([(a[t][1],b[t][1]) for t in ids]),
            evidence_exact=sum(a[t][2]==b[t][2] for t in ids),
            adjudicate=[t for t in ids if a[t]!=b[t] or 'U' in a[t][0] or 'U' in a[t][2]])
    return result


if __name__ == '__main__':
    print(json.dumps(score(Path(sys.argv[1]), list(map(Path,sys.argv[2:]))), indent=2))
