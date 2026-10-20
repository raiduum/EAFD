"""Explicit user policy, evaluated against final visible-mask scores."""
import hashlib
import math

WEIGHTS = {'C': 5.3907350237794, 'F': 2.3103150101911716,
           'G': 2.3103150101911716, 'D': 0.7701050033970571}


def optional_c(seed, index):
    raw = hashlib.sha256(f'{seed}:{index}:optional-C'.encode('utf-8')).digest()
    return int.from_bytes(raw[:8], 'big') % 3 == 0


def validate_policy(policy, positive_count):
    if policy['optional_C_method'] != 'sha256-first8bytes-big-endian-mod3-zero':
        raise ValueError('Unknown optional C policy')
    if policy['comparator'] != 'FGD_raw < threshold_raw' or policy['require_final_total_floor'] is not True:
        raise ValueError('C floor contract differs')
    value = policy.get('threshold_raw')
    if positive_count and (isinstance(value, bool) or not isinstance(value, (int, float))
                           or not math.isfinite(value) or not 0 <= value <= math.fsum(WEIGHTS.values())):
        raise ValueError('A confirmed finite early-freezing operational threshold is required')


def decision(scores, has_c, index, policy):
    values = scores['factor_scores']
    subtotal = math.fsum(WEIGHTS[f] * float(values[f]) for f in 'FGD')
    total = math.fsum(WEIGHTS[f] * float(values[f]) for f in 'CFGD')
    if abs(total - float(scores['weighted_sum'])) > 1e-10:
        raise ValueError('Score aggregation mismatch')
    threshold = policy['threshold_raw']
    low = subtotal < threshold
    slot = optional_c(policy['seed'], index)
    desired_c = low or slot
    accepted = bool(has_c) == desired_c and total >= threshold
    return {'accepted': accepted, 'FGD_weighted_sum': subtotal, 'final_weighted_sum': total,
            'threshold_raw': threshold, 'FGD_below_threshold': low, 'optional_C_slot': slot,
            'C_required': desired_c, 'C_present': bool(has_c),
            'next_force_C': desired_c,
            'reason': 'MANDATORY_C_FOR_LOW_FGD' if low else 'OPTIONAL_ONE_THIRD_C' if slot else 'FGD_SUFFICIENT_NO_C',
            'total_floor_met': total >= threshold}
