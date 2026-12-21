from collections import Counter
import json
import pytest
from tests.test_agent import RETRIEVER, fake_client
from src.evidence_agent import EvidenceAgent, evidence_schema, reference, select_rows
from src.evidence_eval import PARTS, ARMS, build, evaluate
from src.hybrid_eval import PARTS as old, build as previous
from scripts.run_evidence import schedule, freeze, verify


def test_freeze_and_balance(tmp_path):
    freeze(tmp_path)
    with pytest.raises(FileExistsError):
        freeze(tmp_path)
    assert len(verify(tmp_path))==64
    file = tmp_path/'protocol.json'
    file.write_text('{}')
    with pytest.raises(ValueError):
        verify(tmp_path)
    assert len(set(PARTS))==16
    for i in range(4):
        assert Counter(order[i] for _,order in schedule())=={a:4 for a in ARMS}
    pairs = Counter(pair for _,order in schedule() for pair in zip(order,order[1:]))
    assert len(pairs)==12 and set(pairs.values())=={4}


def test_no_duplicate_ids_and_time_order():
    seen=set()
    for parts,fn in [(old,previous),(PARTS,build)]:
        for p in parts:
            e,_,g=fn(*p)
            ids = set(g['available']+g['hidden'])
            assert ids.isdisjoint(seen)
            seen.update(ids)
            assert set(e.df.txn_id)==set(g['available'])
            assert not set(e.df.txn_id).intersection(g['hidden'])
            assert (e.df.post_date<=g['cutoff']).all()


def test_credit_key_and_amount():
    assert reference('INV-145')!=reference('INV-1450')
    assert reference('PO #257') == ('PO','257') != reference('INV-257')
    case=dict(txn_id='x',transaction=dict(amount=100,item_desc='PO-405'))
    rows={t:dict(item=i,amount=a) for t,i,a in [
        ('x','PO-405',100),('a','REFUND PO-405',-19.92),('b','credit po-405',-80.08),
        ('c','PO-4050',-100),('d','other',-8),('e','PO-405',-2)]}
    origins={t:{'doi_ung'} for t in rows}
    origins['e']={'cung_cua_hang_30_ngay'}
    linked,credit,total=select_rows(case,rows,origins)
    assert total==100 and set(credit)=={'a','b','c'} and not linked
    assert not credit['c']['same_reference']


def test_no_llm_ids_or_spurious_counter_field():
    for has_credit in (True,False):
        spec=evidence_schema(['D05'],['foo'],has_credit)
        assert not set(spec['required']).intersection({'support','counter','evidence','counterargument'})
        assert ('credit_review' in spec['required'])==has_credit


def reply(g):
    q=next(c.text for c in RETRIEVER.required_for([g['rule']],[],[]) if c.id==g['article'])
    return dict(final_assessment=g['verdict'],action=g['action'],summary='Kiểm tra',reason='So sánh',
                check='Xem chứng từ',documents=[],citations=[dict(article_id=g['article'],quote=q)])


@pytest.mark.parametrize('part', PARTS)
def test_assembly_and_negative_controls(part):
    e,level,g=build(*part)
    data=reply(g)
    data.update(support=['fake'],counter=['invented'],credit_review='Khoản cần đối chiếu')
    client=fake_client(json.dumps(data))
    agent=EvidenceAgent(e,RETRIEVER,client=client)
    run=agent.run(g['trigger'],[g['action']],case_txn_ids=[g['trigger']],level=level)
    assert run['usage']['llm_calls']==1
    assert set(run['observed_ids'])==set([g['trigger']]+g['refs'])
    assert not set(g['hidden']).intersection(run['excluded_ids'])
    assert evaluate(g,run)['strict']
    assert all(f['evidence'] for f in run['report']['findings'])
    assert len(run['report']['findings'])==(2 if g['rule']=='R03' else 1)
    run['report']['findings'][0]['evidence'].remove(g['trigger'])
    assert not evaluate(g,run)['passed']


def test_repair_does_not_change_evidence():
    e,level,g=build('two_credits',0)
    d=reply(g)
    d['credit_review']=''
    fixed=dict(d,credit_review='Kiểm tra số tiền.')
    client=fake_client(json.dumps(d),json.dumps(fixed))
    r=EvidenceAgent(e,RETRIEVER,client=client).run(g['trigger'],[g['action']],level=level)
    assert r['revisions']==1 and evaluate(g,r)['passed']
