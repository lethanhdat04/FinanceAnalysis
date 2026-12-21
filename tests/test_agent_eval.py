import pytest
from src.agent_eval import scenario, score, KINDS, ASK, UNKNOWN, CONCERN
from scripts.run_agent_eval import Meter


def answer(g):
    return dict(observed_ids=g['available'],
                report=dict(final_assessment=g['verdict'], recommended_action=ASK, citations=['Điều 1'],
                            findings=[dict(assessment=g['verdict'], evidence=[g['trigger'],*g['refs']])]))


@pytest.mark.parametrize('kind', KINDS)
def test_positive_control_and_evidence_erasure(kind):
    *_,g = scenario(kind,0)
    run = answer(g)
    assert score(g,run)['passed']
    run['report']['findings'][0]['evidence'] = [g['trigger']]
    assert score(g,run)['passed'] == (kind == 'new_supplier')


def test_as_of_cutoff():
    early,_,_,g = scenario('split_early',0)
    late,_,_,h = scenario('split_late',0)
    assert len(early.df) + 1 == len(late.df)
    assert len(g['refs']) == 1 and len(h['refs']) == 2
    assert early.df.post_date.max().date().isoformat() <= g['as_of']
    assert score(g,answer(g))['new_total'] == 0
    assert score(h,answer(h))['new_total'] == 1


def test_conflicting_findings_are_not_a_decision():
    *_,g = scenario('recurring',0)
    r = answer(g)
    r['report']['findings'].append(dict(assessment=CONCERN,evidence=g['refs']))
    r['report']['final_assessment'] = CONCERN
    assert not score(g,r)['passed']
    del r['report']['final_assessment']
    assert not score(g,r)['verdict']


@pytest.mark.parametrize('fault', ['unseen','extraneous','warning','policy','action','decision','error'])
def test_single_failure_blocks_pass(fault):
    *_,g = scenario('split_late',0)
    r = answer(g)
    if fault == 'unseen':
        r['observed_ids'] = g['initial']
    elif fault == 'extraneous':
        r['report']['findings'][0]['evidence'].append(next(x for x in g['available'] if x not in g['initial']+g['refs']))
    elif fault == 'warning':
        r['warnings'] = ['invalid']
    elif fault == 'policy':
        r['report']['citations'] = []
    elif fault == 'action':
        r['report']['recommended_action'] = 'chap_nhan'
    elif fault == 'decision':
        r['report']['final_assessment'] = UNKNOWN
    else:
        r = {'error':'timeout'}
    assert not score(g,r)['passed']


def test_meter_retains_pending_reservations_after_restart(tmp_path):
    m = Meter(tmp_path,1)
    m.record('started',m.reserve)
    assert Meter(tmp_path,1).spent == m.reserve
