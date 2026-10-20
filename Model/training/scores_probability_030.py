"""Detached, checkpoint/whole-ROI-bound score probabilities for grayscale CNN030.

Only detached numerical readouts enter the seven-head fit. No model weights,
image classes, missing factor labels or physical source-HOLD arrays are changed.
The public primary is the weighted_sum head; the pinned legacy implementation
retains its own joint_quadratic alias internally. These are dataset-class
likelihoods under the training mixture, not causal or deployment probabilities.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import copy

import numpy as np

SCHEMA = 'eafd.task_cnn033.checkpoint_whole_ROI_bound_scores_probability.v1'
MODEL_SCHEMA = 'task_cnn_033_v1'
FACTORS = ('C', 'F', 'G', 'D')
HEADS = tuple(f + '_score_conditional' for f in FACTORS) + ('weighted_sum', 'joint_linear', 'joint_quadratic')
PRIMARY_HEAD = 'weighted_sum'
TRANSFORM_VERSION = 'whole_gray_roi_float_LANCZOS_positive_coverage_guard_032_v1'
PROBABILITY_API_SHA256 = '864509fa45dfa9642127c07bf82f01a04abd857ac9780fd423c1ae6179c17622'
PROBABILITY_API_BYTES = 24825
SUM_ATOL = 2e-6  # Original model sums FP32; serialized canonical sums use FP64.
_VERIFIED_ARTIFACTS = {}
_VERIFIED_MODELS = {}
_API = None
_API_REF = None
_PASS_ISSUER = object()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def _sha(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _reference(value, name='reference'):
    _require(isinstance(value, dict) and isinstance(value.get('path'), str) and bool(value['path']), name + '_PATH_REQUIRED')
    digest, size = value.get('sha256'), value.get('bytes')
    _require(isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), name + '_RAW_SHA_REQUIRED')
    _require(type(size) is int and size > 0, name + '_RAW_BYTES_REQUIRED')
    return {k: value[k] for k in ('path', 'sha256', 'bytes')}


def _stat_identity(path):
    st = path.stat()
    _require(path.is_file() and not path.is_symlink(), 'REGULAR_NON_SYMLINK_ARTIFACT_REQUIRED')
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def verify_raw_reference(value):
    """Stable raw hash once per actual stat identity; reject later file drift.

    This reads checkpoint bytes but never deserializes them. Per-image use
    rechecks stat identity and normally reuses the verified immutable raw hash.
    """
    ref = _reference(value); path = Path(ref['path']); before = _stat_identity(path)
    _require(before[2] == ref['bytes'], 'ARTIFACT_RAW_BYTES_DRIFT')
    key = (str(path.resolve()), ref['sha256'], ref['bytes'])
    if _VERIFIED_ARTIFACTS.get(key) == before:
        return ref
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    _require(_stat_identity(path) == before, 'ARTIFACT_CONCURRENT_CHANGE')
    _require(digest.hexdigest() == ref['sha256'], 'ARTIFACT_RAW_SHA_DRIFT')
    _VERIFIED_ARTIFACTS[key] = before
    return ref


def artifact_ref(path):
    path = Path(path); before = _stat_identity(path); digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    _require(_stat_identity(path) == before, 'ARTIFACT_CONCURRENT_CHANGE')
    return {'path': str(path), 'sha256': digest.hexdigest(), 'bytes': before[2]}


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _api():
    global _API, _API_REF
    if _API is None:
        own = Path(__file__).resolve()
        path = own.with_name('probability_scores_003.py')
        if not path.exists():
            path = own.parents[3] / 'package_joint_015' / 'probability_scores_003.py'
        _API_REF = {'path': str(path), 'sha256': PROBABILITY_API_SHA256, 'bytes': PROBABILITY_API_BYTES}
        verify_raw_reference(_API_REF)
        _API = _load_module(path, '_cnn030_pinned_probability_scores_003')
    verify_raw_reference(_API_REF)
    return _API


def _transform(config):
    _require(isinstance(config, dict), 'EXPLICIT_TRANSFORM_CONFIG_REQUIRED')
    required = {'transform_version', 'scale', 'storage_dtype', 'maximum_side', 'maximum_pixels'}
    _require(required <= set(config), 'EXACT_WHOLE_TRANSFORM_FIELDS_REQUIRED')
    _require(config['transform_version'] == TRANSFORM_VERSION and config['storage_dtype'] == 'float32', 'WHOLE_FP32_TRANSFORM_REQUIRED')
    _require(config.get('inference_precision', 'fp32') in ('fp32', 'bf16', 'fp16'), 'EXPLICIT_SUPPORTED_INFERENCE_PRECISION_REQUIRED')
    _require(type(config['scale']) in (int, float) and math.isfinite(config['scale']) and config['scale'] >= 1, 'FINITE_WHOLE_SCALE_REQUIRED')
    for name in ('maximum_side', 'maximum_pixels'):
        _require(type(config[name]) is int and config[name] > 0, 'POSITIVE_INTEGER_WHOLE_CAP_REQUIRED')
    # Extra source/foreground authority fields are retained and canonical-bound.
    out = json.loads(_canonical(config)); out['scale'] = float(out['scale'])
    return out


def _weights(weights):
    return _api()._weights(weights)


def _scores(values):
    return _api()._scores(values)


def _sums(scores, weights):
    w = [weights[f] for f in FACTORS]
    raw = np.asarray([math.fsum(float(x) * y for x, y in zip(row, w)) for row in scores])
    return raw, raw / math.fsum(w)


def _reported_sum(value, expected, message):
    if value is None:
        return
    _require(not hasattr(value, 'detach'), 'DETACHED_NUMERICAL_SUM_REQUIRED')
    a = np.asarray(value)
    _require(a.dtype.kind in 'iuf' and a.shape == expected.shape and np.isfinite(a).all(), 'FINITE_MATCHING_SUM_REQUIRED')
    _require(np.allclose(a, expected, rtol=0., atol=SUM_ATOL), message)


def _readout(readout, split, checkpoint_ref, transform_ref, weights, transform_config):
    _require(isinstance(readout, dict), 'READOUT_DICTIONARY_REQUIRED')
    a = _scores(readout['scores']); api = _api()
    y = api._labels(readout['image_class'], len(a)).astype(np.int64)
    ids, groups = api._membership(readout['sample_ids'], readout['ancestor_groups'], len(a))
    api._split(readout['split'], len(a), split)
    _require(_reference(readout['checkpoint_ref']) == checkpoint_ref, 'READOUT_CHECKPOINT_DRIFT')
    _require(_reference(readout['transform_ref']) == transform_ref, 'READOUT_TRANSFORM_DRIFT')
    _require(readout.get('inference_precision', 'fp32') == transform_config.get('inference_precision', 'fp32'), 'READOUT_INFERENCE_PRECISION_DRIFT')
    raw, normalized = _sums(a, weights)
    _reported_sum(readout.get('score_sum'), raw, 'READOUT_WEIGHTED_SUM_MISMATCH')
    _reported_sum(readout.get('score_sum_normalized'), normalized, 'READOUT_NORMALIZED_SUM_MISMATCH')
    return {'scores': a, 'labels': y, 'sample_ids': ids, 'ancestor_groups': groups,
            'raw_sum': raw, 'normalized_sum': normalized}


def _no_overlap(train, validation):
    ids = set(train['sample_ids']) & set(validation['sample_ids'])
    tg = {g for row in train['ancestor_groups'] for g in row}
    vg = {g for row in validation['ancestor_groups'] for g in row}
    _require(not ids and not (tg & vg), 'TRAIN_VALIDATION_SAMPLE_OR_ANCESTOR_OVERLAP')


def _inference_fingerprint(bundle):
    legacy = bundle['legacy_bundle']
    return _sha({k: bundle[k] for k in ('schema', 'model_schema', 'checkpoint_ref', 'transform_ref', 'transform_config',
                'dataset_label_ref', 'factor_weights', 'primary_head', 'train_readout_canonical_sha256')} |
                {'legacy_heads': legacy['heads'], 'prior': legacy['reference_prior'],
                 'legacy_weights': legacy['factor_weights'], 'legacy_model_ref': legacy['frozen_selected_score_regressor_ref'],
                 'legacy_label_ref': legacy['dataset_label_ref'],
                 'train_only': legacy['validation_fit_or_selection_performed'],
                 'gradient_updated': legacy['score_regressor_gradient_updated']})


def verify_binding(bundle, *, checkpoint_ref, transform_ref):
    _require(isinstance(bundle, dict) and bundle.get('schema') == SCHEMA and bundle.get('model_schema') == MODEL_SCHEMA,
             'NEW_CNN030_PROBABILITY_SCHEMA_REQUIRED')
    _require(bundle.get('primary_head') == PRIMARY_HEAD, 'WEIGHTED_SUM_PUBLIC_PRIMARY_REQUIRED')
    cp, tr = _reference(checkpoint_ref), _reference(transform_ref)
    _require(bundle['checkpoint_ref'] == cp and bundle['transform_ref'] == tr, 'CHECKPOINT_OR_TRANSFORM_BINDING_DRIFT')
    verify_raw_reference(cp); verify_raw_reference(tr)
    legacy = bundle['legacy_bundle']; api = _api()
    _require(legacy.get('schema') == api.SCHEMA and legacy.get('primary_head') == 'joint_quadratic', 'PINNED_LEGACY_BUNDLE_REQUIRED')
    _require(legacy['frozen_selected_score_regressor_ref'] == cp and legacy['dataset_label_ref'] == bundle['dataset_label_ref'],
             'LEGACY_REFERENCE_BINDING_DRIFT')
    _require(set(legacy['heads']) == set(HEADS) and all(h.get('converged') is True for h in legacy['heads'].values()),
             'EXACT_SEVEN_CONVERGED_TRAIN_ONLY_HEADS_REQUIRED')
    _require(legacy['validation_fit_or_selection_performed'] is False and legacy['score_regressor_gradient_updated'] is False,
             'DETACHED_TRAIN_ONLY_FIT_REQUIRED')
    _require(_weights(bundle['factor_weights']) == legacy['factor_weights'], 'FIXED_FACTOR_WEIGHT_DRIFT')
    _transform(bundle['transform_config'])
    _require(bundle['inference_contract_canonical_sha256'] == _inference_fingerprint(bundle), 'PROBABILITY_COEFFICIENT_OR_CONTRACT_DRIFT')
    return True


def fit_scores_probability(train_readout, validation_readout, *, checkpoint_ref, transform_ref,
                           transform_config, dataset_label_ref, factor_weights, seed=0,
                           l2=1e-3, max_steps=500, tolerance=1e-8):
    """Return (new bound bundle, heldout report), never fit on heldout scores.

    Leakage, readout mismatches and raw binding are rejected before fitting.
    All seven legacy heads must actually converge; no success is fabricated.
    Validation uses a fixed0.5 threshold and cannot alter coefficients/scale.
    """
    cp, tr = verify_raw_reference(checkpoint_ref), verify_raw_reference(transform_ref)
    label = verify_raw_reference(dataset_label_ref); cfg = _transform(transform_config); weights = _weights(factor_weights)
    train = _readout(train_readout, 'train', cp, tr, weights, cfg)
    val = _readout(validation_readout, 'validation', cp, tr, weights, cfg)
    _no_overlap(train, val)
    api = _api()
    legacy = api.fit_probability_bundle(train['scores'], train['labels'], train['sample_ids'], train['ancestor_groups'],
        split='train', factor_weights=weights, dataset_label_ref=label, regressor_ref=cp,
        seed=seed, l2=l2, max_steps=max_steps, tolerance=tolerance)
    _require(set(legacy['heads']) == set(HEADS) and all(h['converged'] is True for h in legacy['heads'].values()),
             'PROBABILITY_HEAD_NOT_CONVERGED')
    bundle = {'schema': SCHEMA, 'model_schema': MODEL_SCHEMA, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'checkpoint_ref': cp, 'transform_ref': tr, 'transform_config': cfg, 'dataset_label_ref': label,
        'factor_weights': weights, 'primary_head': PRIMARY_HEAD, 'legacy_primary_head': legacy['primary_head'],
        'legacy_bundle': legacy, 'train_readout_canonical_sha256': legacy['train_prediction_and_label_canonical_sha256'],
        'train_only_detached_fit': True, 'negative_C_GT_imputed': False,
        'probability_semantics': api.PROBABILITY_SEMANTICS, 'factor_probability_is_causal': False,
        'initial_frost_score_semantics': 'historical synthetic visual reference index fixed weighted sum, not independent EAFD mask/physical severity',
        'independent_EAFD_mask_head': None, 'real_world_probability_calibrated': False,
        'probability_api_ref': api._source_ref(), 'wrapper_code_ref': artifact_ref(__file__)}
    bundle['inference_contract_canonical_sha256'] = _inference_fingerprint(bundle)
    report = evaluate_scores_probability(bundle, validation_readout, checkpoint_ref=cp, transform_ref=tr)
    report['training_score_metrics'] = _optional_score_metrics(train_readout, train['scores'], train['labels'], weights)
    return bundle, report


def _optional_score_metrics(readout, scores, labels, weights):
    names = ('targets', 'target_mask', 'sum_target', 'sum_mask')
    present = [name in readout for name in names]
    if not any(present):
        return {'status': 'UNAVAILABLE_NO_OBSERVED_SCORE_TARGET_READOUT'}
    _require(all(present), 'PAIRED_FACTOR_AND_COMPLETE_SUM_TARGET_MASKS_REQUIRED')
    _require(not any(hasattr(readout[name], 'detach') for name in names), 'DETACHED_GT_NUMERICAL_READOUT_REQUIRED')
    target = np.asarray(readout['targets'], dtype=np.float64); mask = np.asarray(readout['target_mask'])
    st = np.asarray(readout['sum_target'], dtype=np.float64); sm = np.asarray(readout['sum_mask'])
    _require(target.shape == mask.shape == scores.shape and mask.dtype.kind == 'b'
             and st.shape == sm.shape == labels.shape and sm.dtype.kind == 'b', 'EXACT_SCORE_TARGET_MASK_SHAPES_REQUIRED')
    _require(np.isfinite(target[mask]).all() and ((target[mask] >= 0) & (target[mask] <= 1)).all(), 'FINITE_OBSERVED_FACTOR_TARGETS_REQUIRED')
    maximum = math.fsum(weights.values())
    _require(np.isfinite(st[sm]).all() and ((st[sm] >= 0) & (st[sm] <= maximum)).all(), 'FINITE_OBSERVED_COMPLETE_SUM_TARGETS_REQUIRED')
    _require(not mask[labels == 0, 0].any() and not sm[labels == 0].any(), 'NEGATIVE_C_AND_COMPLETE_SUM_MUST_REMAIN_UNOBSERVED')
    _require(not (sm & ~mask.all(1)).any(), 'COMPLETE_SUM_REQUIRES_ALL_FACTOR_TARGETS')
    valid_rows = np.flatnonzero(sm)
    if len(valid_rows):
        expected, _ = _sums(target[valid_rows], weights)
        _require(np.allclose(st[valid_rows], expected, atol=SUM_ATOL, rtol=0), 'GROUND_TRUTH_COMPLETE_SUM_MISMATCH')
    raw, normalized = _sums(scores, weights)
    matrix = np.column_stack((scores, normalized))
    gt = np.column_stack((target, st / maximum)); available = np.column_stack((mask, sm))
    fields = (*FACTORS, 'weighted_sum_normalized_by_fixed_maximum'); by_class = {}; means = []
    for c in (0, 1):
        sel = labels == c; maes = []; values = {}; counts = []
        for j, name in enumerate(fields):
            observed = sel & available[:, j]; counts.append(int(observed.sum()))
            value = float(np.mean(np.abs(matrix[observed, j] - gt[observed, j]))) if observed.any() else None
            values[name] = value
            if value is not None: maes.append(value)
        class_mean = float(np.mean(maes)) if maes else None
        by_class[str(c)] = {'images': int(sel.sum()), 'observed_target_counts': counts, 'MAE': values,
                            'mean_observed_target_MAE': class_mean}
        if class_mean is not None: means.append(class_mean)
    return {'status': 'PASS_MASKED_SCORE_MAE_WITH_UNOBSERVED_NEGATIVE_C_AND_SUM', 'target_order': list(fields),
        'by_class': by_class, 'balanced_score_mae': float(np.mean(means)) if len(means) == 2 else None,
        'balanced_score_mae_definition': 'mean observed-target MAE within each class, then equal mean of both classes',
        'negative_C_and_complete_sum_GT_forced_zero': False,
        'reference_distributions': _api().summarize_score_distributions(gt, labels, available,
            field_names=fields, ancestor_groups=readout['ancestor_groups']),
        'prediction_distributions': _api().summarize_score_distributions(matrix, labels,
            field_names=fields, ancestor_groups=readout['ancestor_groups'])}


def evaluate_scores_probability(bundle, validation_readout, *, checkpoint_ref, transform_ref):
    """Heldout evaluation without fit or refit; references remain exactly bound."""
    verify_binding(bundle, checkpoint_ref=checkpoint_ref, transform_ref=transform_ref)
    val = _readout(validation_readout, 'validation', bundle['checkpoint_ref'], bundle['transform_ref'], bundle['factor_weights'], bundle['transform_config'])
    before = _inference_fingerprint(bundle)
    api = _api(); old = api.evaluate_probability_bundle(bundle['legacy_bundle'], val['scores'], val['labels'],
        val['sample_ids'], val['ancestor_groups'], split='validation', threshold=.5)
    _require(before == _inference_fingerprint(bundle), 'VALIDATION_REFIT_OR_CONTRACT_MUTATION')
    heads = {name: old['head_metrics'][name] for name in HEADS}; primary = heads[PRIMARY_HEAD]
    baseline = old['constant_train_prior_baseline']
    return {'schema': 'eafd.cnn030.source_heldout_score_probability_validation.v1',
        'status': 'PASS_TRAIN_ONLY_SEVEN_HEAD_FIT_AND_SOURCE_HELDOUT_EVALUATION',
        'counts': old['counts'], 'primary_head': PRIMARY_HEAD, 'legacy_primary_head': old['primary_head'],
        'head_metrics': heads, 'primary_head_metrics': primary, 'constant_train_prior_baseline': baseline,
        'natural_train_reference_prior': old['natural_train_reference_prior'],
        'primary_vs_train_prior': {'Brier_improvement': baseline['brier'] - primary['brier'],
            'AUROC_difference': primary['AUROC'] - baseline['AUROC'] if primary['AUROC'] is not None and baseline['AUROC'] is not None else None},
        'validation_membership_canonical_sha256': old['validation_membership_canonical_sha256'],
        'training_sample_or_ancestor_overlap_count': 0, 'validation_refit_or_parameter_selection_performed': False,
        'checkpoint_ref': bundle['checkpoint_ref'], 'transform_ref': bundle['transform_ref'],
        'transform_config': bundle['transform_config'],
        'score_metrics': _optional_score_metrics(validation_readout, val['scores'], val['labels'], bundle['factor_weights']),
        'probability_semantics': api.PROBABILITY_SEMANTICS, 'factor_probability_is_causal': False,
        'legacy_evaluation': old, 'independent_probability_calibration_claimed': False,
        'limited_ancestor_groups_are_not_independent_augmented_images': True,
        'wrapper_code_ref': artifact_ref(__file__)}


def _verify_probability_model(bundle, probability_model_ref):
    ref = verify_raw_reference(probability_model_ref)
    key = (ref['path'], ref['sha256'], ref['bytes'], bundle['inference_contract_canonical_sha256'])
    if key not in _VERIFIED_MODELS:
        path = Path(ref['path']); before = _stat_identity(path)
        stored = json.loads(path.read_bytes())
        _require(_stat_identity(path) == before, 'PROBABILITY_MODEL_CONCURRENT_CHANGE')
        _require(stored.get('schema') == SCHEMA
                 and stored.get('inference_contract_canonical_sha256') == bundle['inference_contract_canonical_sha256']
                 and _inference_fingerprint(stored) == _inference_fingerprint(bundle), 'PROBABILITY_MODEL_ARTIFACT_NOT_THIS_BUNDLE')
        _VERIFIED_MODELS[key] = True
    return ref


class _VerifiedPass030:
    """Private pass snapshot: fitted numerical heads are copied, not 90k members.

    The caller's original bundle and artifact stat identities are checked for
    drift. Closing checks the complete inference fingerprint again. Public
    standalone APIs retain strict validation when this private context is absent.
    """
    def __init__(self, issuer, bundle, checkpoint_ref, transform_ref, model_ref):
        _require(issuer is _PASS_ISSUER, 'PRIVATE_PASS_ISSUER_REQUIRED')
        verify_binding(bundle, checkpoint_ref=checkpoint_ref, transform_ref=transform_ref)
        self.model_ref = _verify_probability_model(bundle, model_ref) if model_ref is not None else None
        self.original = bundle; self.fingerprint = bundle['inference_contract_canonical_sha256']; self.closed = False
        fields = ('schema','model_schema','checkpoint_ref','transform_ref','transform_config','dataset_label_ref',
                  'factor_weights','primary_head','probability_semantics','inference_contract_canonical_sha256')
        self.view = copy.deepcopy({k:bundle[k] for k in fields})
        legacy_keys = ('schema','factor_order','primary_head','factor_weights','heads','reference_prior')
        self.view['legacy_bundle'] = copy.deepcopy({k:bundle['legacy_bundle'][k] for k in legacy_keys})
        refs = [checkpoint_ref,transform_ref,_API_REF] + ([self.model_ref] if self.model_ref is not None else [])
        self.identities = [(dict(ref), _stat_identity(Path(ref['path']))) for ref in refs]

    def check(self, bundle, checkpoint_ref, transform_ref, model_ref=None):
        _require(not self.closed and bundle is self.original, 'LIVE_EXACT_PROBABILITY_PASS_REQUIRED')
        _require(_reference(checkpoint_ref)==self.view['checkpoint_ref'] and _reference(transform_ref)==self.view['transform_ref'], 'PASS_REFERENCE_DRIFT')
        _require(model_ref is None or _reference(model_ref)==self.model_ref, 'PASS_PROBABILITY_MODEL_DRIFT')
        _require(bundle.get('inference_contract_canonical_sha256')==self.fingerprint, 'PASS_BUNDLE_BINDING_DRIFT')
        for ref,identity in self.identities:
            _require(_stat_identity(Path(ref['path']))==identity, 'PASS_ARTIFACT_CHANGED')
        return self.view


def _begin_verified_pass(bundle, *, checkpoint_ref, transform_ref, probability_model_ref=None):
    return _VerifiedPass030(_PASS_ISSUER,bundle,checkpoint_ref,transform_ref,probability_model_ref)


def _finish_verified_pass(context):
    context.check(context.original,context.view['checkpoint_ref'],context.view['transform_ref'],context.model_ref)
    _require(_inference_fingerprint(context.original)==context.fingerprint, 'PASS_INFERENCE_CONTRACT_MUTATED')
    context.closed=True
    return {'status':'PASS_RAW_BOUND_IMMUTABLE_PROBABILITY_PASS','full_checkpoint_rehash_per_image':False,
            'per_image_checks':'exact context/bundle identity, raw artifact stat identities; inference heads copied once',
            'checkpoint_ref':context.view['checkpoint_ref'],'probability_model_ref':context.model_ref}


def predict_scores_probability(bundle, predicted_scores, *, checkpoint_ref, transform_ref,
                               probability_model_ref=None, reported_raw_sum=None, reported_normalized_sum=None,
                               _verified_context=None):
    """Recompute scores/sums/all probabilities from the very same detached rows."""
    if _verified_context is None:
        verify_binding(bundle, checkpoint_ref=checkpoint_ref, transform_ref=transform_ref)
    else:
        bundle=_verified_context.check(bundle,checkpoint_ref,transform_ref,probability_model_ref)
    scores = _scores(predicted_scores); weights = bundle['factor_weights']; raw, normalized = _sums(scores, weights)
    _reported_sum(reported_raw_sum, raw, 'PREDICTED_WEIGHTED_SUM_MISMATCH')
    _reported_sum(reported_normalized_sum, normalized, 'PREDICTED_NORMALIZED_SUM_MISMATCH')
    model_ref = (_verify_probability_model(bundle, probability_model_ref) if probability_model_ref is not None else None) if _verified_context is None else _verified_context.model_ref
    probabilities = _api().predict_probability_bundle(bundle['legacy_bundle'], scores); rows = []
    for i, score in enumerate(scores):
        factors = dict(zip(FACTORS, map(float, score)))
        conditional = {f: float(probabilities[f + '_score_conditional'][i]) for f in FACTORS}
        rows.append({'factor_scores': factors, 'factor_weights': dict(weights),
            'initial_frost_score': float(raw[i]), 'initial_frost_score_normalized': float(normalized[i]),
            'predicted_weighted_sum': float(raw[i]), 'weighted_sum_normalized_by_fixed_maximum': float(normalized[i]),
            'probability_heads': {head: float(probabilities[head][i]) for head in HEADS},
            'initial_frost_probability': float(probabilities[PRIMARY_HEAD][i]),
            'initial_frost_class_probability': float(probabilities[PRIMARY_HEAD][i]),
            'factor_score_conditional_initial_frost_class_probability': conditional,
            'probability_primary_head': PRIMARY_HEAD, 'probability_training_prior': bundle['legacy_bundle']['reference_prior'],
            'probability_model_ref': model_ref, 'checkpoint_ref': bundle['checkpoint_ref'],
            'transform_ref': bundle['transform_ref'], 'transform_config': bundle['transform_config'],
            'factor_probability_is_causal': False, 'factor_cause_probabilities': None,
            'independent_EAFD_mask_head': None, 'EAFD_mask_file_ref': None,
            'probability_semantics': bundle['probability_semantics'],
            'initial_frost_score_is_weighted_visual_index_not_probability': True})
    return rows


def validate_output_row(bundle, row, *, checkpoint_ref, transform_ref, _verified_context=None):
    """Reject stale sums, probability aliases, heads, weights and checkpoint refs."""
    if _verified_context is None:
        verify_binding(bundle, checkpoint_ref=checkpoint_ref, transform_ref=transform_ref)
    else:
        _verified_context.check(bundle,checkpoint_ref,transform_ref,row.get('probability_model_ref'))
    _require(set(row['factor_scores']) == set(FACTORS) and row['factor_weights'] == bundle['factor_weights'], 'OUTPUT_FACTOR_CONTRACT_MISMATCH')
    a = [[row['factor_scores'][f] for f in FACTORS]]
    expected = predict_scores_probability(bundle, a, checkpoint_ref=checkpoint_ref, transform_ref=transform_ref,_verified_context=_verified_context)[0]
    for key in ('initial_frost_score', 'initial_frost_score_normalized', 'predicted_weighted_sum',
                'weighted_sum_normalized_by_fixed_maximum', 'initial_frost_probability', 'initial_frost_class_probability'):
        value = row.get(key)
        _require(type(value) in (int, float) and math.isfinite(value) and math.isclose(value, expected[key], rel_tol=0., abs_tol=1e-12),
                 'OUTPUT_SCORE_SUM_OR_PROBABILITY_MISMATCH_' + key)
    _require(row['factor_score_conditional_initial_frost_class_probability'] == expected['factor_score_conditional_initial_frost_class_probability'],
             'OUTPUT_CONDITIONAL_PROBABILITY_MISMATCH')
    _require(row.get('probability_heads') == expected['probability_heads'], 'OUTPUT_SEVEN_PROBABILITY_HEADS_MISMATCH')
    for key in ('checkpoint_ref', 'transform_ref', 'transform_config', 'probability_primary_head'):
        _require(row.get(key) == expected[key], 'OUTPUT_BINDING_MISMATCH_' + key)
    if row.get('probability_model_ref') is not None and _verified_context is None:
        _verify_probability_model(bundle, row['probability_model_ref'])
    _require(row.get('factor_probability_is_causal') is False and row.get('factor_cause_probabilities') is None
             and row.get('EAFD_mask_file_ref') is None, 'NO_CAUSAL_OR_INDEPENDENT_EAFD_MASK_CLAIM_ALLOWED')
    return True


def write_probability_artifacts(output, bundle, validation_report):
    """Exclusive append-only files; caller owns the output run namespace."""
    out = Path(output); _require(out.is_dir(), 'EXISTING_OWN_OUTPUT_DIRECTORY_REQUIRED')
    verify_binding(bundle, checkpoint_ref=bundle['checkpoint_ref'], transform_ref=bundle['transform_ref'])
    _require(validation_report.get('status') == 'PASS_TRAIN_ONLY_SEVEN_HEAD_FIT_AND_SOURCE_HELDOUT_EVALUATION'
             and validation_report['checkpoint_ref'] == bundle['checkpoint_ref']
             and validation_report['transform_ref'] == bundle['transform_ref'], 'EXACT_VALIDATION_REPORT_REQUIRED')
    result = {}
    for key, name, value in (('probability_model_ref', 'score_probability_model_030.json', bundle),
                             ('probability_validation_ref', 'score_probability_validation_030.json', validation_report)):
        path = out / name
        with path.open('xb') as stream:
            stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode() + b'\n')
            stream.flush(); os.fsync(stream.fileno())
        result[key] = artifact_ref(path)
    return result
