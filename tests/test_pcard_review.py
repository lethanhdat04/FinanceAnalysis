import pandas as pd
import pytest

from scripts.build_pcard_review import context, sample
from scripts.score_pcard_review import agreement, validate


def test_stable_disjoint_split():
    d = pd.DataFrame({'cardholder_id': ['X','A','A','B','C','D','E','F','G','H','I','J']})
    pools = {'a': d.index, 'b': d.index[::-1]}
    result = sample(d, pools, {'X'}, {'a':5,'b':5})
    assert result.equals(sample(d, dict.fromkeys(pools,d.index), {'X'}, {'a':5,'b':5}))
    assert len(set(d.loc[result.txn_id].cardholder_id)-{'X'}) == 10
    assert result.split.value_counts().to_dict()=={'test':6,'dev':4}
    with pytest.raises(ValueError):
        sample(d,pools,{'A','X'},{'a':5,'b':5})


def test_keep_direct_link_before_truncation():
    d = pd.DataFrame(dict(txn_id=range(31),tx_date=pd.Timestamp('2026-01-01'),
                          merchant_norm='A',item_desc='B',amount=1)).set_index('txn_id')
    ids, omitted = context(d,d,0,{30})
    assert 30 in ids and len(ids)==22 and ids[0]==0 and omitted==9


def test_kappa_undefined_and_disagreement():
    assert agreement([])['kappa'] is None
    assert agreement([('1','1')])['kappa'] is None
    assert agreement([('0','2'),('2','0')],True)['kappa']==-1
    assert agreement([('0','0'),('2','2')],True)['kappa']==1


def test_blank_unknown_self_duplicate_ratings_rejected():
    row = dict(id='A',risk='U',action='xem_lai',reason='Thiếu mã',evidence='G02')
    args = ({'A':'T'}, {'T':{'G01','G02'}})
    assert validate([row],*args)['T'][0]=='U'
    for rows in [[],[row,row],[dict(row,reason='')],[dict(row,evidence='G01')],[dict(row,evidence='G12')]]:
        with pytest.raises(ValueError):
            validate(rows,*args)
