"""Offline post-hoc narrative screen. Never overwrite historical scores or count as new model runs."""
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.reconciliation import reasoning_flags

ARMS = ('evidence','reconcile')


def passes(g, run):
    report = run.get('report') or {}
    credit = g['kind'] in {'single_credit', 'pair_credit', 'competing_pairs'}
    return bool(report) and not reasoning_flags(report, [g['rule']], credit, g['kind']=='price_jump')


def screen(folder, output):
    gold = {j['gold']['id']: j['gold'] for j in json.loads((folder/'protocol.json').read_text())['jobs']}
    with (folder/'errors.csv').open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(gold)*len(ARMS)
    assert {(x['id'], x['arm']) for x in rows} == {(i, a) for i in gold for a in ARMS}
    changes = []
    for row in rows:
        uid, arm = row['id'], row['arm']
        record = json.loads((folder/f'{uid}_{arm}.json').read_text())
        assert (record['id'], record['arm']) == (uid, arm)
        run = record['result']
        after = passes(gold[uid], run)
        before = row['prose'] == 'True'
        for f in run['report']['findings']:
            f['text'] = 'Cần kiểm tra.'
        assert not passes(gold[uid], run)
        changes.append(dict(id=uid, arm=arm, old=before, new=after, changed=before != after))
    with output.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(changes[0]))
        writer.writeheader()
        writer.writerows(changes)
    for arm in ARMS:
        group = [row for row in changes if row['arm'] == arm]
        print(arm, len(group), sum(x['old'] for x in group), sum(x['new'] for x in group),
              [(x['id'], x['new']) for x in group if x['changed']])


if __name__ == '__main__':
    screen(Path(sys.argv[1]), Path(sys.argv[2]))
