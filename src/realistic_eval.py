"""Frozen paired stress test. Only synthetic rows. Amounts and lags anchored to PCard quartiles."""
import random
import pandas as pd
from src.agent_eval import ASK, ESCALATE, CONCERN, EXPLAINED, UNKNOWN, ScenarioEngine
from src.heldout import ARTICLES
from src.hybrid_eval import evaluate as structural
from src.reconciliation import reasoning_flags
from src.rules import load_config,r03_duplicates,r04_split,r07_unapproved_merchant

ARMS = ('evidence','reconcile')
KINDS = ('single_credit','pair_credit','competing_pairs','late_balance','third_purchase',
         'other_item','steady','price_jump')
PARTS = [(k,i) for k in KINDS for i in (0,1)]


def build(kind,i):
    j = PARTS.index((kind,i))
    rng = random.Random(807255+197*j)
    day = pd.Timestamp(2031,3+5*i,10+j%8)
    cutoff = day+pd.Timedelta(days=(15,25)[i])
    vendor, person = f'Store {rng.randrange(10000,99999)}',f'Z|A{j+10}|K'
    base = ['SUPPLY PACK','PARTS KIT'][i]
    generic = 'GENERAL PURCHASE'
    other = ['POSTAGE','DELIVERY'][i]
    price = [175.,321.38,654.94][j%3]
    rows,hidden,initial,refs = [],[],[],[]

    def add(offset,amount,item,shop=vendor,holder=person,lag=None):
        date = day+pd.Timedelta(days=offset)
        if lag is None:
            lag = rng.choice([1,1,2] if amount>0 else [1,2,4])
        posted = date+pd.Timedelta(days=lag)
        t = f'{posted:%Y%m}-{rng.randint(100000,999999)}'
        rows.append(dict(txn_id=t,tx_date=date,post_date=posted,month=posted.to_period('M'),
                         agency='Synthetic Unit',agency_id='702',cardholder_id=holder,merchant=shop,
                         merchant_norm=shop,item_desc=item,amount=round(amount,2),mcc_desc='OFFICE SUPPLIES',
                         expense_group='OFFICE_PRINT',rule_level='Bình thường',final_level='Bình thường'))
        if posted>cutoff:
            hidden.append(t)
        return t

    for n in range(1,16):
        add(-9*n,rng.randint(14,670),generic,shop=f'Outlet {n%4}')
    add(3,-price,generic,holder='Z|OTHER|Q')
    add(1,-price,generic,shop=vendor+' PLUS')
    add(4,-price,generic,lag=36)
    add(-5,price,base,lag=40)
    verdict,action = CONCERN,ESCALATE
    if kind in KINDS[:4]:
        rule='R03'
        name = generic if i==0 else base
        initial=[add(-1-i,price,name)]
        anchor=add(0,price,name)
        refs=initial.copy()
        add(2,-18.17,generic)
        if kind=='single_credit':
            refs.append(add(6,-price,generic))
        else:
            amount = 52.75
            a=add(3,-amount,generic)
            b=add(7,amount-price,generic,lag=34 if kind=='late_balance' else 2)
            if b not in hidden:
                refs.extend([a,b])
            if kind=='competing_pairs':
                refs.extend([add(8,-33.19,generic),add(11,33.19-price,generic)])
        if kind!='late_balance':
            action,verdict=ASK,UNKNOWN
    elif kind in ('third_purchase','other_item'):
        rule='R04'
        initial=[add(-1,3242.40+i*16,base)]
        anchor=add(0,2170.94+i*8,base)
        refs=initial.copy()
        for d in range(1,8):
            add(d,rng.randrange(33,172),generic)
        t=add(10,1460.30,base if kind=='third_purchase' else other)
        if kind=='third_purchase':
            refs.append(t)
    else:
        rule='R07'
        action=ASK
        name=['ARCHIVE SERVICE','SERVER RENTAL'][i]
        for d in range(1,5):
            refs.append(add(-30*d,694.04+rng.randint(-7,7),name if d%2 else name.lower()))
            add(-28*d,695,other)
        add(-10,694.04,name,holder='Z|OTHER|Q')
        anchor=add(0,1908 if kind=='price_jump' else 694.04,name)
        if kind=='steady':
            verdict=EXPLAINED
    df=pd.DataFrame(rows)
    snap=df[df.post_date<=cutoff]
    cfg=load_config()
    if rule=='R03':
        hits=r03_duplicates(snap,cfg)
    elif rule=='R04':
        hits=r04_split(snap,cfg)
    else:
        hits=r07_unapproved_merchant(snap,cfg,{'Other'})
    hits=hits[hits.txn_id==anchor]
    assert len(hits)==1 and hits.rule_id.iat[0]==rule and df.txn_id.is_unique
    assert set(filter(None,hits.related_txn_ids.iat[0].split(',')))==set(initial)
    level='Cần review' if rule=='R07' else 'Cảnh báo cao'
    df.loc[df.txn_id==anchor,['rule_level','final_level']]=level
    engine=ScenarioEngine(df,list(hits.itertuples(index=False,name=None)),None,cutoff)
    if rule!='R07':
        engine.approved.add(vendor)
    g=dict(id=f'N{j+1:02d}',kind=kind,rule=rule,trigger=anchor,refs=refs,initial=initial+[anchor],
           hidden=hidden,available=sorted(engine.df.txn_id),cutoff=engine.cutoff,verdict=verdict,
           action=action,article=ARTICLES[rule],minimum=min(2,len(refs)))
    return engine,level,g


def evaluate(g,run):
    metrics=structural(g,run)
    report=run.get('report') or {}
    flags=reasoning_flags(report,[g['rule']],g['kind'] in KINDS[:3],g['kind']=='price_jump')
    metrics['prose']=bool(report) and not flags
    metrics['all_checks']=metrics['passed'] and metrics['prose']
    metrics['exact_set']=metrics['hits']==metrics['gold']==metrics['cited'] and metrics['evidence']
    metrics['full']=metrics['all_checks'] and metrics['exact_set']
    return metrics
