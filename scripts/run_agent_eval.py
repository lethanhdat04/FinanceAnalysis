"""Chạy có phí chỉ khi --live. Cấu hình ANTHROPIC_API_KEY từ môi trường. Mặc định chỉ chấm lại."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import statistics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.agent_eval import KINDS, ARMS, queries, scenario, score
from src.agent import InvestigationAgent
from src.llm_router import LLMRouter
from src.rag import PolicyRetriever
from app.workflow import ACTIONS

MODEL = 'claude-sonnet-5-5'
PARTS = [(k,i) for i in range(4) for k in KINDS]


class Meter:
    """Một tiến trình, ghi dự phòng trước từng request, không chuyển mô hình hoặc retry SDK."""
    reserve = 0.60

    def __init__(self, folder, cap):
        self.lock = threading.Lock()
        self.path = folder / 'meter.jsonl'
        self.cap = cap
        self.spent = sum(json.loads(x)['delta'] for x in self.path.read_text().splitlines()) if self.path.exists() else 0

    def record(self, name, delta):
        with self.path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(dict(task=name,delta=delta))+'\n')
        self.spent += delta

    def router(self, name):
        import anthropic
        api = anthropic.Anthropic(max_retries=0,timeout=100,base_url='https://api.anthropic.com')
        def create(**params):
            params.pop('cache_control',None)
            params.pop('fallbacks',None)
            params['max_tokens'] = 4096
            if params['model'] != MODEL or len(json.dumps(params).encode()) > 100000:
                raise RuntimeError('request limit')
            with self.lock:
                if self.spent + self.reserve > self.cap:
                    raise RuntimeError('budget exhausted')
                self.record(name,self.reserve)
            result = api.beta.messages.create(**params)
            u = result.usage
            cost = (2*u.input_tokens + 10*u.output_tokens)/1e6
            with self.lock:
                self.record(name, cost-self.reserve)
            return result
        return LLMRouter(claude=SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create))))


def run(folder, cap, workers):
    meter = Meter(folder,cap)
    ret = PolicyRetriever(embed_model=None)
    def task(pair):
        kind,i = pair
        eng,ids,level,gold = scenario(kind,i)
        allowed = [k for k,a in ACTIONS.items() if a.role=='ke_toan' and a.from_status=='Đang review'
                   and not (level=='Cảnh báo cao' and k=='chap_nhan')]
        for arm in (ARMS if (i+KINDS.index(kind))%2==0 else ARMS[::-1]):
            name = gold['id']+'_'+arm
            path = folder/(name+'.json')
            if path.exists():
                continue
            try:
                agent = InvestigationAgent(eng,ret,client=meter.router(name),model=MODEL,legacy=True)
                result = agent.run(ids[0],allowed,{k:a.label for k,a in ACTIONS.items()},case_txn_ids=ids,
                                   level=level,fixed_queries=queries(ids[0]) if arm=='prefetch' else None)
            except Exception as exc:
                result = {'error':type(exc).__name__,'status':getattr(exc,'status_code',None)}
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(gold=gold,arm=arm,result=result),ensure_ascii=False),encoding='utf-8')
            tmp.replace(path)
            print(name, result.get('error','ok'),result.get('status',''),round(meter.spent,3),flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(task,PARTS))


def summarize(folder):
    records=[]
    for kind,i in PARTS:
        _,_,_,gold=scenario(kind,i)
        for arm in ARMS:
            path=folder/(gold['id']+'_'+arm+'.json')
            if not path.exists():
                raise ValueError('Thiếu kết quả '+path.name)
            row=json.loads(path.read_text(encoding='utf-8'))
            if row['gold']!=gold or row['arm']!=arm:
                raise ValueError('Khác bộ đề '+path.name)
            result=row['result']
            u=result.get('usage',{})
            item=dict(id=gold['id'],kind=kind,arm=arm,**score(gold,result),
                      tokens=u.get('prompt_tokens',0)+u.get('completion_tokens',0),
                      seconds=result.get('latency_s'),repairs=result.get('revisions',0))
            # Kiểm tra độ nhạy, không thay đổi điểm chính hoặc log.
            for key, keep in [('trigger_only', {gold['trigger']}),
                              ('discard_extras', {gold['trigger'], *gold['refs']})]:
                modified = copy.deepcopy(result)
                for finding in (modified.get('report') or {}).get('findings', []):
                    finding['evidence'] = [i for i in finding['evidence'] if i in keep]
                item[key] = score(gold, modified)['passed']
            records.append(item)
    for arm in ARMS:
        group=[r for r in records if r['arm']==arm]
        for k in (*KINDS,'total'):
            rows=[r for r in group if k=='total' or r['kind']==k]
            print(arm,k,len(rows),{q:sum(r[q] for r in rows) for q in
                ('verdict','action','support','checked','passed','hits','cited','gold','new_hits','new_total','error')})
        print('Sensitivity (trigger only, discard extras)', sum(r['trigger_only'] for r in group),
              sum(r['discard_extras'] for r in group))
        ok=[r for r in group if not r['error']]
        if ok:
            print('mean tokens',statistics.mean(r['tokens'] for r in ok),'median s',statistics.median(r['seconds'] for r in ok))
    paired = {}
    for r in records:
        paired.setdefault(r['id'], {})[r['arm']] = r['passed']
    for agent in [True, False]:
        for fixed in [True, False]:
            print('agent', agent, 'prefetch', fixed,
                  sum(v == {'agent':agent, 'prefetch':fixed} for v in paired.values()))
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--live',action='store_true')
    p.add_argument('--cap',type=float,default=18)
    p.add_argument('--workers',type=int,choices=range(1,5),default=2)
    a=p.parse_args()
    if a.live:
        if not 0 < a.cap <= 22:
            p.error('cap must be in (0,22]')
        a.folder.mkdir(parents=True,exist_ok=True)
        run(a.folder,a.cap,a.workers)
    summarize(a.folder)
