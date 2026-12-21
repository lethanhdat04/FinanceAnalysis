"""Fresh v6 paired synthetic snapshots. Scoring retains the v5 definition."""
import random
import pandas as pd
from src.agent_eval import ASK, ESCALATE, CONCERN, EXPLAINED, UNKNOWN, ScenarioEngine
from src.heldout import ARTICLES
from src.hybrid_eval import evaluate

ARMS = ('agent','fixed','hybrid','evidence')
KINDS = ('two_credits','pending_balance','near_invoice','three_parts','pending_part',
         'periodic','surge','missing_history')
PARTS = [(k,i) for k in KINDS for i in (0,1)]


def build(kind,i):
    j = PARTS.index((kind,i))
    rng = random.Random(624311+311*j)
    date = pd.Timestamp(2030,2+i*5,8+rng.randrange(10))
    cutoff = date+pd.Timedelta(days=(18,27)[i])
    owner = f'Q|D{j+210}|Y'
    shop = f'P{rng.randint(10000,99999)} TECH'
    code = ['PO-','INV-'][i]+str(rng.randint(10000,99999))
    other = code+'0'
    item = ['Calibration equipment','Laboratory fixtures'][i]
    recurring = ['Data retention plan','Backup hosting'][i]
    frame,hidden,initial,refs = [],[],[],[]

    def add(day,amount,label,merchant=shop,person=owner,lag=1):
        d = date+pd.Timedelta(days=day)
        posted = d+pd.Timedelta(days=lag)
        uid = f'{posted:%Y%m}-{rng.randint(100000,999999)}'
        frame.append(dict(txn_id=uid,tx_date=d,post_date=posted,month=posted.to_period('M'),
                          agency='Simulated Lab',agency_id='820',cardholder_id=person,merchant=merchant,
                          merchant_norm=merchant,item_desc=label,amount=amount,mcc_desc='EQUIPMENT',
                          expense_group='OFFICE_PRINT',rule_level='Bình thường',final_level='Bình thường'))
        if posted>cutoff:
            hidden.append(uid)
        return uid

    price = rng.randrange(720,1060)
    for n in range(1,19):
        add(-8*n,rng.randint(85,1150),'Miscellaneous spares',f'Depot {n%5}')
    add(3,-price,'Refund '+code,person='Q|ALT|Y')
    add(-2,price,item+' '+code,merchant=shop+' EAST')
    add(2,price,item+' '+code,lag=35)
    add(-4,price,recurring,lag=44)
    verdict,action = CONCERN,ESCALATE
    if kind in KINDS[:3]:
        rule = 'R03'
        initial = [add(-1,price,item+' '+code)]
        anchor = add(0,price,item+' '+code)
        refs = initial.copy()
        add(1,-37,'Delivery adjustment '+other)
        if kind=='near_invoice':
            refs.append(add(6,-price,'Refund '+other))
        else:
            first = rng.randint(150,420)
            refs.append(add(3,-first,'Refund '+code))
            last = add(8,first-price,'Balance credit '+code,lag=1 if kind=='two_credits' else 33)
            if last not in hidden:
                refs.append(last)
                verdict,action = EXPLAINED,ASK
        message = f'Hai giao dịch cùng người, cửa hàng và số tiền ${price}.00 trong hai ngày.'
    elif kind in ('three_parts','pending_part'):
        rule = 'R04'
        a,b = rng.randrange(2350,2670),rng.randrange(2750,3200)
        initial = [add(-1,a,item+' '+code)]
        anchor = add(0,b,item+' '+code)
        refs = initial.copy()
        for d in range(1,13):
            add(d,rng.randrange(40,190),item+' '+other)
        last = add(14,1350+100*i,item+' '+code,lag=2 if kind=='three_parts' else 30)
        if last not in hidden:
            refs.append(last)
        message = f'Hai khoản cùng nhà cung cấp trong hai ngày, tổng ${a+b}.00.'
    else:
        rule = 'R07'
        action = ASK
        for d in range(1,14):
            add(-d,rng.randrange(30,155),recurring+' installation')
        for n in range(1,5):
            text = recurring if n%2 else '  '+recurring.upper().replace(' ','   ')
            if kind!='missing_history':
                refs.append(add(-28*n,price+rng.randint(-6,6),text))
            else:
                add(-28*n,price,text,person='Q|ALT|Y')
                add(-28*n,price,text+' PLUS')
        add(-205,price,recurring)
        anchor = add(0,3*price if kind=='surge' else price,recurring)
        verdict = dict(surge=CONCERN,periodic=EXPLAINED,missing_history=UNKNOWN)[kind]
        message = 'Nhà cung cấp chưa có trong danh sách được duyệt.'
    high = rule!='R07'
    level = 'Cảnh báo cao' if high else 'Cần review'
    hits = [(anchor,rule,'Cao' if high else 'Trung bình',message,','.join(initial))]
    if high and i:
        hits.append((anchor,'R07','Trung bình','Nhà cung cấp chưa được duyệt.',''))
    df = pd.DataFrame(frame)
    df.loc[df.txn_id==anchor,['rule_level','final_level']] = level
    eng = ScenarioEngine(df,hits,None,cutoff)
    if high and not i:
        eng.approved.add(shop)
    available = sorted(eng.df.txn_id)
    assert df.txn_id.is_unique and set(refs+[anchor])<=set(available)
    gold = dict(id=f'Y{j+1:02d}',kind=kind,rule=rule,trigger=anchor,refs=refs,initial=initial+[anchor],
                hidden=hidden,available=available,cutoff=eng.cutoff,verdict=verdict,action=action,
                article=ARTICLES[rule],minimum=min(2,len(refs)))
    return eng,level,gold
