"""Re-score without network by default. --live requires an explicit --cap and one process per folder."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import threading
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.workflow import ACTIONS, allowed_actions
from src.agent import InvestigationAgent
from src.heldout import fixed_queries
from src.evidence_eval import ARMS, PARTS, build, evaluate
from src.hybrid import HybridAgent
from src.evidence_agent import EvidenceAgent
from src.rag import PolicyRetriever
from scripts.run_agent_eval import Meter, MODEL


def digest(data):
    return hashlib.sha256(data).hexdigest()


def schedule():
    parts = list(PARTS)
    random.Random(70713).shuffle(parts)
    # Williams design: balanced positions and immediate predecessors.
    sequences = [tuple(ARMS[(a+b)%4] for a in (0,1,3,2)) for b in range(4)]
    for i, part in enumerate(parts):
        yield part, sequences[i % len(sequences)]


def protocol():
    files = ['src/agent.py', 'src/agent_eval.py', 'src/heldout.py', 'src/llm.py',
             'src/llm_router.py', 'src/case.py', 'src/rag.py', 'app/workflow.py',
             'data/policies/quy_che_chi_tieu.md', 'scripts/run_agent_eval.py', 'src/hybrid.py', 'src/hybrid_eval.py', 'src/evidence_agent.py',
             'src/evidence_eval.py', 'scripts/run_evidence.py']
    jobs = []
    for part, order in schedule():
        eng, level, g = build(*part)
        rows = eng.df.assign(month=eng.df.month.astype(str)).to_json(orient='records', date_format='iso')
        jobs.append(dict(alerts=digest(eng.hits.to_json().encode()), gold=g, order=list(order), level=level, input_hash=digest(rows.encode())))
    return dict(model=MODEL, jobs=jobs, files={f:digest((ROOT/f).read_bytes()) for f in files})


def freeze(folder):
    folder.mkdir(exist_ok=True, parents=True)
    p = folder/'protocol.json'
    with p.open('x', encoding='utf-8') as fp:
        json.dump(protocol(), fp, indent=2, ensure_ascii=False)


def verify(folder):
    p = folder/'protocol.json'
    if json.loads(p.read_text(encoding='utf-8')) != protocol():
        raise ValueError('Khác đề, mã nguồn hoặc mô hình so với bản đã khóa.')
    return digest(p.read_bytes())


class TrialMeter(Meter):
    # Max 100 kB serialized input, 4096 output tokens, no retries or caching.
    reserve = 0.26

    def __init__(self, folder, cap):
        super().__init__(folder,cap)
        self.tail = threading.Lock()

    def router(self, name):
        router = super().router(name)
        create = router.claude.beta.messages.create

        def throttled(**kwargs):
            # Near the limit, serialize calls so unused reserves can be released.
            if self.spent >= self.cap - 4*self.reserve:
                with self.tail:
                    return create(**kwargs)
            return create(**kwargs)

        router.claude.beta.messages.create = throttled
        return router


def execute(folder, cap=3.95, workers=4):
    if not 0 < cap <= 3.95 or not 1 <= workers <= 4:
        raise ValueError('cap in (0,3.95], workers in [1,4]')
    key = verify(folder)
    meter = TrialMeter(folder,cap)
    retriever = PolicyRetriever(embed_model=None)
    labels = {k:a.label for k,a in ACTIONS.items()}

    def task(entry):
        part, order = entry
        for arm in order:
            eng, level, g = build(*part)
            tag = g['id']+'_'+arm
            path = folder/(tag+'.json')
            if path.exists():
                continue
            tid = g['trigger']
            actions = allowed_actions(SimpleNamespace(level=level, status='Đang review'), 'ke_toan')
            try:
                factory = {'hybrid':HybridAgent,'evidence':EvidenceAgent}.get(arm,InvestigationAgent)
                agent = factory(eng, retriever, client=meter.router(tag), model=MODEL)
                run = agent.run(tid,actions,labels,case_txn_ids=[tid],level=level,
                                **({'fixed_queries':fixed_queries(tid)} if arm=='fixed' else {}))
            except Exception as exc:
                run = dict(error=type(exc).__name__, status=getattr(exc,'status_code',None))
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(id=g['id'],arm=arm,result=run,protocol=key),
                                      ensure_ascii=False),encoding='utf-8')
            tmp.replace(path)
            print(tag,run.get('error','ok'),run.get('status',''),round(meter.spent,3),flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(task,schedule()))


def replay(folder):
    key = verify(folder)
    scores = []
    for part, order in schedule():
        _, _, g = build(*part)
        for arm in order:
            path = folder/(g['id']+'_'+arm+'.json')
            row = json.loads(path.read_text(encoding='utf-8'))
            if (row['id'],row['arm'],row['protocol']) != (g['id'],arm,key):
                raise ValueError('Khác log '+path.name)
            run = row['result']
            if not run.get('error') and (run['model'] != MODEL or run['txn_id'] != g['trigger']):
                raise ValueError('Sai mô hình hoặc giao dịch '+path.name)
            u = run.get('usage',{})
            inp, out = u.get('prompt_tokens',0),u.get('completion_tokens',0)
            scores.append(dict(id=g['id'],kind=g['kind'],arm=arm,**evaluate(g,run),
                               tokens=inp+out,usd=(2*inp+10*out)/1e6,seconds=run.get('latency_s'),
                               calls=u.get('llm_calls',0),tools=run.get('n_tool_calls'),
                               routed=bool(run.get('routed')), extra=len(run.get('expanded',[])),
                               revisions=run.get('revisions')))
    with (folder/'scores.csv').open('w',newline='',encoding='utf-8') as fp:
        w = csv.DictWriter(fp,fieldnames=list(scores[0]))
        w.writeheader()
        w.writerows(scores)
    for arm in ARMS:
        rows = [r for r in scores if r['arm']==arm]
        print(arm,len(rows),{k:sum(r[k] for r in rows) for k in (*evaluate(g,{}),'usd','tokens','calls')})
    return scores


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--freeze', action='store_true')
    mode.add_argument('--live', action='store_true')
    p.add_argument('--cap',type=float)
    p.add_argument('--workers',type=int,default=4)
    args = p.parse_args()
    if args.freeze:
        freeze(args.folder)
    else:
        if args.live:
            if args.cap is None:
                p.error('live requires --cap')
            execute(args.folder,args.cap,args.workers)
        replay(args.folder)
