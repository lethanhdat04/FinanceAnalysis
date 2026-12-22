"""Local-only retrieval coverage. No model, credentials, raw examples or inferred ground truth."""
import sys
from pathlib import Path
from collections import Counter
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data_loader import load_pcard
from src.labels import add_expense_group
from src.rules import load_reference,run_rules
from src.agent_eval import ScenarioEngine
from src.agent import InvestigationAgent
from src.evidence_agent import select_rows
from src.reconciliation import reconcile,key


def audit(dev_key=None):
    df=add_expense_group(load_pcard())
    b,a=load_reference()
    hits=run_rules(df,budgets=b,approved=a)
    for k in ['R03','R04','R07','credits']:
        d=df[df.txn_id.isin(hits[hits.rule_id==k].txn_id)] if k!='credits' else df[df.amount<0]
        print(k,len(d),d.amount.abs().quantile([.25,.5,.75]).round(2).tolist(),
              (d.post_date-d.tx_date).dt.days.quantile([.25,.5,.75]).tolist(),
              'generic',int(d.item_desc.eq('GENERAL PURCHASE').sum()),'keys',int(d.item_desc.map(key).notna().sum()))
    late=(df.post_date-df.tx_date).dt.days.gt(30)
    print('late',int(late.sum()),'no rule',int((late&~df.txn_id.isin(hits.txn_id)).sum()))
    end=df.post_date.max()
    print('snapshot',end.date())
    df['final_level']='Bình thường'
    history=df.groupby('cardholder_id').indices
    owner=df.set_index('txn_id').cardholder_id
    if dev_key is not None:
        plan = pd.read_csv(dev_key)
        plan = plan.loc[plan.split == 'dev']
        if len(plan) != 40 or not plan.txn_id.is_unique:
            raise ValueError('Expected 40 development cases')
    for rule in ('R03','R04'):
        targets = hits.loc[hits.rule_id == rule].sort_values('txn_id')
        if dev_key is None:
            targets = targets.sample(n=100,random_state=415)
        else:
            targets = targets[targets.txn_id.isin(plan.loc[plan.stratum == rule, 'txn_id'])]
            if len(targets) != 6:
                raise ValueError('Development set does not match snapshot')
        stats=Counter()
        for h in targets.itertuples(index=False):
            t=h.txn_id
            panel=df.iloc[history[owner[t]]].copy().reset_index(drop=True)
            engine=ScenarioEngine(panel,[tuple(h)],None,end)
            agent=InvestigationAgent(engine,None)
            r=engine.row(t)
            case=dict(txn_id=t,rule_hits=[dict(rule_id=rule)],transaction=dict(
                item_desc=r.item_desc,amount=r.amount,date=r.tx_date.strftime('%d/%m/%Y')))
            rows,source={},{}
            for name in ('lien_quan_rule','doi_ung','cung_cua_hang_30_ngay'):
                data=agent.tool('get_related_transactions',dict(txn_id=t,kind=name),{})
                for row in data['giao_dich']:
                    uid=row['txn_id']
                    if uid!=t:
                        rows[uid]=dict(date=row['ngay'],merchant=row['cua_hang'],item=row['mat_hang'],amount=row['so_tien'])
                        source.setdefault(uid,set()).add(name)
            base=set(h.related_txn_ids.split(','))
            for arm,fn in [('v6',select_rows),('v7',reconcile)]:
                links,credits,_=fn(case,rows,source)
                stats[arm+'_credit_cases']+=bool(credits)
                stats[arm+'_additional_cases']+=bool((set(links)|set(credits))-base)
                stats[arm+'_additional_ids']+=len((set(links)|set(credits))-base)
        print(rule,len(targets),dict(stats))


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dev-key', type=Path, help='PCard100/key.csv, dev R03/R04 only')
    audit(parser.parse_args().dev_key)
