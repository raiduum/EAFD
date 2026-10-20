import math
import pytest
from production_policy import WEIGHTS, validate_policy, optional_c, decision


def policy(t=1.0):
    return {'threshold_raw':t,'seed':20261013019,
            'optional_C_method':'sha256-first8bytes-big-endian-mod3-zero',
            'comparator':'FGD_raw < threshold_raw','require_final_total_floor':True}


def score(c=0,f=0,g=0,d=0):
    v=dict(C=c,F=f,G=g,D=d)
    return {'factor_scores':v,'weighted_sum':math.fsum(v[k]*WEIGHTS[k] for k in v)}


def test_missing_threshold_does_not_start_positive_but_allows_negative():
    validate_policy(policy(None),0)
    with pytest.raises(ValueError):validate_policy(policy(None),1)


def test_low_fgd_requires_actual_c_and_final_floor():
    assert not decision(score(),False,4,policy())['accepted']
    assert not decision(score(c=.01),True,4,policy())['accepted']
    result=decision(score(c=.4),True,4,policy())
    assert result['accepted'] and result['reason']=='MANDATORY_C_FOR_LOW_FGD'


def test_high_fgd_uses_optional_slot_and_rejects_unwanted_c():
    p=policy();i=next(x for x in range(20) if not optional_c(p['seed'],x))
    assert decision(score(f=.8),False,i,p)['accepted']
    assert not decision(score(c=.5,f=.8),True,i,p)['accepted']


def test_threshold_equality_is_sufficient_not_mandatory():
    p=policy(WEIGHTS['F']);i=next(x for x in range(20) if not optional_c(p['seed'],x))
    assert decision(score(f=1),False,i,p)['accepted']


def test_no_score_inflation_to_cross_floor():
    s=score(c=.2);s['weighted_sum']+=2
    with pytest.raises(ValueError):decision(s,True,0,policy())


def test_optional_frequency_is_about_one_third():
    fraction=sum(optional_c(20261013019,i) for i in range(20000))/20000
    assert .32<fraction<.35
