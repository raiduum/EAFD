#!/usr/bin/env python3
"""Copy admitted019 samples into a new execution namespace without regeneration.

Only invoke after stopping the source unit and recording its zero-process state.
This checks the existing admission audit and current raw bytes; it does NOT run
the numerical auditor again or attribute old samples to the optimized producer.
The caller owns the new run_binding and starts workers only after the PASS receipt.
No links are created between old and new artifacts. No source file is modified.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
import uuid

STATUS = 'PASS_IMPORTED_COMPLETED_RAW_PINS_AND_PRIOR_ADMISSION_AUDITS'
SID = re.compile(r'(positive|negative)_([0-9]{6})\Z')
WEIGHTS = dict(C=5.3907350237794, F=2.3103150101911716,
               G=2.3103150101911716, D=.7701050033970571)
CONTROL_CONFIG_KEYS = ('catalog_cache', 'performance020', 'import_completed020', 'D_fine_cache024')
PLACEMENT_SEARCH_CONTROL = 'coarse_cfg_fallback023'
IMPORT_WORKERS = 16


def _ordered_parallel(function, items, consume):
    """At most16 independent jobs; consume results in the original input order.

    The executor joins every submitted job before returning or raising. Thus a
    failure cannot release the source/target locks while a copy is still running.
    Only the caller thread merges snapshots or appends report records.
    """
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=IMPORT_WORKERS,
                            thread_name_prefix='import025') as executor:
        pending = deque()
        for _ in range(IMPORT_WORKERS):
            item = next(iterator, None)
            if item is None:
                break
            pending.append(executor.submit(function, item))
        while pending:
            consume(pending.popleft().result())
            item = next(iterator, None)
            if item is not None:
                pending.append(executor.submit(function, item))


def _merge_snapshot(snapshot, additions):
    for relative, ref in additions.items():
        previous = snapshot.setdefault(relative, ref)
        require(previous == ref, 'Conflicting pin in source snapshot: '+relative)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def semantic_config(config):
    """Only explicitly declared execution controls may differ across the move."""
    require(isinstance(config, dict), 'Configuration must be a JSON object')
    performance = config.get('performance020', {})
    require(isinstance(performance, dict) and set(performance) <= {'exact_cuda'}
            and ('exact_cuda' not in performance or type(performance['exact_cuda']) is bool),
            'Unknown performance020 control; cannot exclude it from semantic comparison')
    spec = config.get('import_completed020')
    if spec is not None:
        require(isinstance(spec, dict) and set(spec) == {'source_root', 'stop_receipt_path'}
                and all(isinstance(v, str) and Path(v).is_absolute() for v in spec.values()),
                'Import control must contain exactly two absolute paths')
    cache = config.get('catalog_cache')
    require(cache is None or isinstance(cache, dict), 'Catalog-cache control must be an object')
    fine = config.get('D_fine_cache024')
    if fine is not None:
        require(isinstance(fine, dict) and set(fine) == {'manifest', 'fallback_on_cache_miss'}
                and fine['fallback_on_cache_miss'] is True,
                'D fine cache control must retain the exact original-search fallback')
        ref = fine['manifest']
        require(isinstance(ref, dict) and set(ref) == {'path', 'sha256', 'bytes'}
                and isinstance(ref['path'], str) and Path(ref['path']).is_absolute()
                and isinstance(ref['sha256'], str) and re.fullmatch(r'[0-9a-f]{64}', ref['sha256'])
                and type(ref['bytes']) is int and ref['bytes'] > 0,
                'D fine cache requires one pinned absolute manifest')
    result = copy.deepcopy({key: value for key, value in config.items()
                            if key not in CONTROL_CONFIG_KEYS})
    placement = result.get('placement')
    if isinstance(placement, dict) and PLACEMENT_SEARCH_CONTROL in placement:
        require(type(placement[PLACEMENT_SEARCH_CONTROL]) is bool,
                'Coarse CFG search control must be a JSON boolean')
        del placement[PLACEMENT_SEARCH_CONTROL]
    return result


def config_equivalence(previous, current):
    require(semantic_config(previous) == semantic_config(current), 'New configuration changes source semantics')
    return {'policy': 'exact_config_equality_except_explicit_execution_and_search_controls',
            'excluded_control_keys': list(CONTROL_CONFIG_KEYS),
            'excluded_nested_search_control': 'placement.' + PLACEMENT_SEARCH_CONTROL,
            'old_coarse_CFG_search': previous.get('placement', {}).get(PLACEMENT_SEARCH_CONTROL, False),
            'new_coarse_CFG_search': current.get('placement', {}).get(PLACEMENT_SEARCH_CONTROL, False),
            'old_controls': {k: previous.get(k) for k in CONTROL_CONFIG_KEYS},
            'new_controls': {k: current.get(k) for k in CONTROL_CONFIG_KEYS},
            'all_other_config_values_identical': True,
            'search_may_rescue_previously_rejected_native_CFG_placements': True,
            'new_sample_layout_identity_to_previous_search_is_not_claimed': True,
            'all_existing_geometry_score_and_independent_admission_checks_retained': True,
            'D_fine_cache_requires_same_runtime_fixed_geometry_and_RNG_parity_receipts': True,
            'fixed_geometry_render_equivalence_requires_separate_frozen_code_parity_receipt': True}


def read(path):
    with Path(path).open('rb') as stream:
        return json.load(stream)


def pin(path, root=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Not a regular unlinked file: '+str(path))
    before = path.stat()
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(chunk); size += len(chunk)
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
            == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
            and size == after.st_size, 'File changed while hashing: '+str(path))
    return {'path': str(path.relative_to(root)) if root else str(path.resolve()),
            'sha256': digest.hexdigest(), 'bytes': size}


def same_pin(actual, expected, label):
    require(all(actual.get(k) == expected.get(k) for k in ('sha256', 'bytes')),
            'Raw pin mismatch: '+label)


def resolve(root, relative):
    rel = Path(relative)
    require(not rel.is_absolute() and '..' not in rel.parts and str(rel) not in ('', '.'),
            'Unsafe relative path: '+str(relative))
    path = root/rel
    require(all(not p.is_symlink() for p in [path, *path.parents] if p != root.parent),
            'Symlink in imported path: '+str(path))
    require(root in path.resolve().parents, 'Path escapes root')
    return path


def checked(root, ref, snapshot):
    path = resolve(root, ref['path'])
    actual = pin(path, root)
    same_pin(actual, ref, str(path))
    previous = snapshot.setdefault(actual['path'], actual)
    require(previous == actual, 'Conflicting pin in source snapshot')
    return path


def write_new(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def copy_new(src, dst, expected=None):
    dst = Path(dst); require(not dst.exists(), 'Refusing overwrite: '+str(dst))
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Ordinary byte copy deliberately avoids cross-run shared hard-link inodes.
    with Path(src).open('rb') as source, dst.open('xb') as target:
        shutil.copyfileobj(source, target, length=4*1024*1024)
        target.flush(); os.fsync(target.fileno())
    shutil.copystat(src, dst, follow_symlinks=False)
    actual = pin(dst)
    same_pin(actual, expected or pin(src), str(dst))
    require((Path(src).stat().st_dev, Path(src).stat().st_ino) !=
            (dst.stat().st_dev, dst.stat().st_ino), 'Imported artifact shares source inode')
    return actual


def identity(entry, counts):
    match = SID.fullmatch(entry['id'])
    require(match is not None, 'Malformed sample ID')
    label, text_index = match.groups(); index = int(text_index)
    cls = 1 if label == 'positive' else 0
    require(type(entry['image_class']) is int and entry['image_class'] == cls
            and entry['index'] == index and 0 <= index < counts[label], 'Class/index exceeds new exact count')
    require(type(entry['attempt']) is int and entry['attempt'] >= 1, 'Invalid admitted attempt')
    return label, index


def verify_C_policy(meta, entry, policy):
    if not entry['image_class']:
        require(meta['scores']['factor_scores']['C'] == 0 and entry['factor_pixels']['C'] == 0,
                'Negative C authority changed')
        return
    values = meta['scores']['factor_scores']
    require(all(isinstance(values[f], (int, float)) and not isinstance(values[f], bool)
                and math.isfinite(values[f]) and 0 <= values[f] <= 1 for f in WEIGHTS), 'Invalid score')
    total = math.fsum(WEIGHTS[f]*values[f] for f in WEIGHTS)
    fgd = math.fsum(WEIGHTS[f]*values[f] for f in 'FGD')
    threshold = policy['threshold_raw']
    require(math.isfinite(threshold) and 0 <= threshold <= sum(WEIGHTS.values()), 'Missing finite threshold')
    digest = hashlib.sha256(f"{policy['seed']}:{entry['index']}:optional-C".encode()).digest()
    slot = int.from_bytes(digest[:8], 'big') % 3 == 0
    require(meta['scores']['weighted_sum'] == total, 'Completed score arithmetic changed')
    has_c = entry['factor_pixels']['C'] > 0
    require(has_c == (fgd < threshold or slot) and total >= threshold,
            'Prior positive does not meet the unchanged target C policy')
    require(meta['C_requested'] is has_c and entry['C_requested'] is has_c, 'C flag mismatch')


def validate_completed(source, receipt_path, counts, policy, bundle_sha, snapshot):
    receipt_ref = pin(receipt_path, source); snapshot[receipt_ref['path']] = receipt_ref
    entry = read(receipt_path); label, index = identity(entry, counts); sid = entry['id']
    require(receipt_path.name == sid+'.json', 'Receipt filename differs')
    sample = resolve(source, 'samples/'+sid)
    require(sample.is_dir() and Path(entry['sample_dir']).resolve() == sample, 'Source sample directory differs')
    meta_path = checked(source, entry['metadata_ref'], snapshot)
    require(meta_path == sample/'metadata.json', 'Metadata does not name the completed sample')
    meta = read(meta_path)
    require(meta['id'] == sid and meta['image_class'] == entry['image_class']
            and meta['seed'] == entry['seed'] and meta['scores'] == entry['scores'], 'Metadata/receipt identity differs')
    geometry = meta['geometry']
    counts_from_meta = (geometry['factor_pixels'] if 'factor_pixels' in geometry else
                        {f: geometry['factors'][f]['visible_pixels'] for f in WEIGHTS})
    require(meta['input_manifest_sha256'] == bundle_sha and counts_from_meta == entry['factor_pixels'],
            'Completed source/count authority differs')
    artifacts = entry['artifact_refs']
    require('metadata.json' in artifacts and 'image.png' in artifacts and 'masks_rgba.png' in artifacts,
            'Completed artifact inventory incomplete')
    for name, ref in artifacts.items():
        require(Path(name).name == name and checked(source, ref, snapshot) == sample/name,
                'Artifact reference leaves its sample')
    admission_path = checked(source, entry['admission_ref'], snapshot)
    require(admission_path == sample/'admission.json', 'Admission belongs to another sample')
    require({p.name for p in sample.iterdir()} == set(artifacts)|{'admission.json'}
            and all(p.is_file() and not p.is_symlink() for p in sample.iterdir()), 'Unlisted sample artifact')
    # The original metadata is unchanged; its active payload pins must agree.
    for name, ref in meta.get('payload_refs', meta.get('artifact_refs', {})).items():
        require(name in artifacts and Path(ref['path']).name == name, 'Unknown active metadata payload')
        same_pin(artifacts[name], ref, name)
    admission = read(admission_path)
    audit = entry.get('independent_audit')
    require(isinstance(audit, dict) and audit.get('status') == 'PASS'
            and admission.get('independent_audit') == audit, 'No exact admitted independent PASS audit')
    require(audit['id'] == sid and audit['image_class'] == entry['image_class']
            and audit['scores'] == entry['scores'] and audit['factor_pixels'] == entry['factor_pixels']
            and audit['RGB_pixel_sha256'] == entry['RGB_pixel_sha256'], 'Prior audit identity/value mismatch')
    same_pin(audit['metadata_ref'], entry['metadata_ref'], 'Prior audit metadata')
    same_pin(audit['image_ref'], artifacts['image.png'], 'Prior audit image')
    require(len(entry['RGB_pixel_sha256']) == 64, 'Missing decoded RGB digest')
    if entry['image_class']:
        require(audit.get('scores_recomputed_independently') is True
                and audit.get('D_boundary', {}).get('gap_pixels') == 0, 'Prior positive audit scope insufficient')
    else:
        require(audit.get('negative_exact_source_scores') is True
                and audit.get('negative_RGB_transform_and_label_copy_replayed') is True,
                'Prior negative audit scope insufficient')
    for key in ('index', 'image_class', 'attempt', 'attempt_seed', 'C_policy'):
        require(admission.get(key) == entry.get(key), 'Admission/receipt mismatch: '+key)
    require(entry['attempt_seed'] == entry['seed'], 'Attempt seed differs')
    verify_C_policy(meta, entry, policy)
    attempt = source/'attempts'/sid/f"attempt_{entry['attempt']:04d}"
    require(Path(entry['attempt_root']).resolve() == attempt, 'Source attempt path differs')
    publication = attempt/'publication.json'; pub_ref = pin(publication, source)
    snapshot[pub_ref['path']] = pub_ref; published = read(publication)
    for key in ('id', 'image_class', 'index', 'attempt', 'seed', 'scores', 'metadata_ref',
                'artifact_refs', 'sample_dir', 'attempt_root', 'factor_pixels', 'RGB_pixel_sha256'):
        require(published.get(key) == entry.get(key), 'Publication/receipt mismatch: '+key)
    return entry, receipt_ref, pub_ref, label


def scan_history(source, snapshot, completed_ids):
    """Preserve compact failure/attempt bindings, never duplicate transient PNGs."""
    refs = {}; continuation = {}
    for kind in ('failures', 'rejections'):
        directory = source/kind
        if not directory.exists(): continue
        for path in sorted(directory.glob('*/*.json')):
            row = read(path); ref = pin(path, source); snapshot[ref['path']] = ref; refs[ref['path']] = ref
            require(row.get('status') != 'FAIL_INTEGRITY', 'Source has an unresolved integrity failure: '+str(path))
    for directory in sorted((source/'attempts').glob('*')):
        require(directory.is_dir() and not directory.is_symlink() and SID.fullmatch(directory.name), 'Invalid attempt directory')
        if directory.name in completed_ids: continue
        attempts = []; last_force = None; has_force = False
        for attempt in sorted(directory.glob('attempt_*')):
            require(attempt.is_dir() and not attempt.is_symlink() and re.fullmatch(r'attempt_[0-9]{4}', attempt.name), 'Invalid attempt name')
            number = int(attempt.name[-4:]); attempts.append(number)
            binding = attempt/'attempt_binding.json'
            if binding.is_file():
                row = read(binding); require(row['id'] == directory.name and row['attempt'] == number, 'Attempt binding identity differs')
                last_force = row.get('force_C'); has_force = True
                ref = pin(binding, source); refs[ref['path']] = ref; snapshot[ref['path']] = ref
            else:
                require(not any(attempt.iterdir()), 'Unbound interrupted attempt contains data; explicit inspection required')
            rejection = source/'rejections'/directory.name/f'{number:04d}.json'
            if rejection.is_file():
                last_force = read(rejection)['C_policy']['next_force_C']; has_force = True
        if attempts:
            maximum = max(attempts)
            if not has_force:
                index = int(directory.name.split('_')[-1])
                policy = read(source/'run_binding.json')['policy']
                digest = hashlib.sha256(f"{policy['seed']}:{index}:optional-C".encode()).digest()
                last_force = (int.from_bytes(digest[:8], 'big') % 3 == 0) if directory.name.startswith('positive_') else None
            continuation[directory.name] = {'next_attempt': maximum+1, 'force_C_for_next_attempt': last_force,
                'last_source_attempt': maximum, 'not_counted_as_complete': True}
    return refs, continuation


def _tree_names(source):
    return {kind: sorted(str(p.relative_to(source)) for p in (source/kind).glob(pattern))
            for kind, pattern in [('completed', '*.json'), ('failures', '*/*.json'),
                                  ('rejections', '*/*.json'), ('attempts', '*/attempt_*')]}


def import_completed(source_root, target_root, bundle_root, policy, stop_receipt, *,
                     config=None, counts=None, acquire_target_lock=True):
    """Import once, into an empty target or driver-initialized fresh target.

    A caller already holding target/.driver.lock must pass acquire_target_lock=False.
    Source locking and the externally observed stopped-unit receipt remain mandatory.
    This function never creates or replaces target/run_binding.json.
    """
    source, target, bundle = (Path(p).resolve() for p in (source_root, target_root, bundle_root))
    counts = counts or {'positive': 20000, 'negative': 2000}
    require(counts == {'positive': 20000, 'negative': 2000}, 'This migration preserves the exact approved22,000 goal')
    require(all(a != b and a not in b.parents and b not in a.parents
                for a, b in ((source, target), (source, bundle), (target, bundle))), 'Import roots must be disjoint')
    require(source.is_dir() and (source/'.driver.lock').is_file(), 'Source driver lock missing')
    require(not target.exists() or target.is_dir(), 'Invalid target')
    target.mkdir(parents=True, exist_ok=True)
    stop_path = Path(stop_receipt).resolve(); stop_ref = pin(stop_path); stop = read(stop_path)
    snapshot = {}; records = []; imported = {'positive': 0, 'negative': 0}; seen = set(); start = time.monotonic()
    source_lock = (source/'.driver.lock').open('rb')
    target_lock = (target/'.driver.lock').open('a') if acquire_target_lock else None
    try:
        fcntl.flock(source_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if target_lock: fcntl.flock(target_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (target/'import_completed020.json').exists() and not (target/'source_imports'/'import020').exists(), 'Importer already started; preserve this target and inspect before retry')
        for kind in ('samples', 'completed', 'attempts', 'failures', 'rejections'):
            path = target/kind
            require(not path.exists() or not any(path.iterdir()), 'Target contains prior execution: '+kind)
            path.mkdir(exist_ok=True)
        binding_ref = pin(source/'run_binding.json', source); binding = read(source/'run_binding.json')
        snapshot[binding_ref['path']] = binding_ref
        require(stop.get('status') == 'SOURCE_RUN_STOPPED_FOR_IMMUTABLE_IMPORT'
                and Path(stop['source_root']).resolve() == source, 'Missing matching stopped-source receipt')
        same_pin(binding_ref, stop['source_run_binding_ref'], 'Stopped source binding')
        unit = stop['own_unit']
        require(unit.get('ActiveState') in ('inactive', 'failed') and int(unit.get('MainPID', -1)) == 0
                and int(unit.get('TasksCurrent', -1)) == 0, 'Source unit/descendants not proven stopped')
        require(binding['schema'] == 'eafd.production019.binding.v1' and binding['policy'] == policy,
                'Source execution policy differs')
        require(binding['requested_counts'] == counts, 'Source exact requested count differs')
        config_comparison = config_equivalence(binding['config'], config if config is not None else binding['config'])
        same_pin(pin(bundle/'manifest.json'), binding['bundle_manifest_ref'], 'Protected source bundle manifest')
        if (target/'run_binding.json').exists():
            new_binding = read(target/'run_binding.json')
            require(new_binding['policy'] == policy
                    and new_binding['requested_counts'] == counts, 'New binding changes data policy/config/counts')
            require(new_binding['config'] == config, 'Caller configuration differs from new execution binding')
            config_equivalence(binding['config'], new_binding['config'])
            same_pin(new_binding['bundle_manifest_ref'], binding['bundle_manifest_ref'], 'New source bundle')
        roi_ref = pin(source/'ROI.png', source); snapshot['ROI.png'] = roi_ref
        if (target/'ROI.png').exists(): same_pin(pin(target/'ROI.png'), roi_ref, 'Target ROI')
        else: copy_new(source/'ROI.png', target/'ROI.png', roi_ref)
        names_before = _tree_names(source)
        receipts = sorted((source/'completed').glob('*.json'))
        require(receipts, 'No completed admission receipts to import')
        prepared = []; prepared_ids = set(); stage_seconds = {}
        phase_start = time.monotonic()
        def validate_one(receipt):
            local_snapshot = {}
            item = validate_completed(source, receipt, counts, policy,
                                      binding['bundle_manifest_ref']['sha256'], local_snapshot)
            return item, local_snapshot
        def accept_validated(result):
            item, local_snapshot = result
            entry, _, _, label = item
            require(entry['id'] not in prepared_ids, 'Duplicate completed ID')
            require(entry['RGB_pixel_sha256'] not in seen, 'Duplicate decoded RGB among imported samples')
            _merge_snapshot(snapshot, local_snapshot)
            prepared_ids.add(entry['id']); seen.add(entry['RGB_pixel_sha256']); prepared.append(item)
        _ordered_parallel(validate_one, receipts, accept_validated)
        stage_seconds['admission_and_raw_validation'] = time.monotonic()-phase_start
        history, continuation = scan_history(source, snapshot, {r[0]['id'] for r in prepared})
        require(all(v['next_attempt'] <= binding['max_attempts'] for v in continuation.values()),
                'Source attempt limit exhausted; not silently reset')
        provenance = target/'source_imports'/'import020'; provenance.mkdir(parents=True)
        write_new(provenance/'pending.json', {'status': 'IMPORT_IN_PROGRESS_DO_NOT_START_WORKERS',
            'source_root': str(source), 'target_root': str(target), 'source_binding_ref': binding_ref,
            'source_stop_receipt_ref': stop_ref, 'source_completed_count': len(prepared),
            'independent_audit_recomputed_on_import': False})
        copy_new(source/'run_binding.json', provenance/'source_run_binding.json', binding_ref)
        copy_new(stop_path, provenance/'source_stop_receipt.json', stop_ref)
        for relative, ref in history.items(): copy_new(source/relative, provenance/'source_history'/relative, ref)
        phase_start = time.monotonic()
        def copy_prepared(item):
            entry, receipt_ref, pub_ref, label = item
            sid = entry['id']; src = source/'samples'/sid; dst = target/'samples'/sid
            staging = target/'samples'/('.import020-'+sid+'-'+uuid.uuid4().hex); staging.mkdir()
            for path in sorted(src.iterdir()): copy_new(path, staging/path.name, snapshot[str(path.relative_to(source))])
            os.rename(staging, dst)
            saved = provenance/'completed'/sid; saved.mkdir(parents=True)
            copy_new(source/receipt_ref['path'], saved/'completed_source.json', receipt_ref)
            copy_new(source/pub_ref['path'], saved/'publication_source.json', pub_ref)
            rebound = copy.deepcopy(entry)
            rebound['sample_dir'] = str(dst)
            rebound['attempt_root'] = str(target/'attempts'/sid/f"attempt_{entry['attempt']:04d}")
            # Root-relative artifacts keep the same canonical names, now verified in target.
            for ref in [rebound['metadata_ref'], rebound['admission_ref'], *rebound['artifact_refs'].values()]:
                same_pin(pin(resolve(target, ref['path'])), ref, 'Imported '+ref['path'])
            rebound['imported_from_previous_execution'] = True
            rebound['import_provenance'] = {'schema': 'eafd.completed_import020.v1',
                'source_root': str(source), 'source_completed_ref': pin(saved/'completed_source.json', target),
                'source_publication_ref': pin(saved/'publication_source.json', target),
                'source_run_binding_ref': pin(provenance/'source_run_binding.json', target),
                'source_stop_receipt_ref': pin(provenance/'source_stop_receipt.json', target),
                'sample_bytes_and_original_metadata_preserved': True,
                'source_admission_audit_preserved': True, 'independent_audit_recomputed_on_import': False,
                'new_producer_used_for_this_sample': False, 'copy_mode': 'independent_bytes_no_hardlinks'}
            published = read(source/pub_ref['path'])
            published.update(sample_dir=rebound['sample_dir'], attempt_root=rebound['attempt_root'],
                             imported_from_previous_execution=True, import_provenance=rebound['import_provenance'])
            write_new(Path(rebound['attempt_root'])/'publication.json', published)
            write_new(target/'completed'/f'{sid}.json', rebound)
            record = {'id': sid, 'image_class': entry['image_class'],
                'source_completed_ref': receipt_ref, 'target_completed_ref': pin(target/'completed'/f'{sid}.json', target),
                'RGB_pixel_sha256': entry['RGB_pixel_sha256'], 'preserved_independent_audit_status': 'PASS'}
            return label, record
        def accept_copied(result):
            label, record = result
            imported[label] += 1; records.append(record)
        _ordered_parallel(copy_prepared, prepared, accept_copied)
        stage_seconds['sample_byte_copy_and_target_pin_checks'] = time.monotonic()-phase_start
        require(_tree_names(source) == names_before, 'Source execution inventory changed during import')
        phase_start = time.monotonic()
        def recheck_source(item):
            relative, ref = item
            same_pin(pin(source/relative), ref, 'Source changed: '+relative)
        _ordered_parallel(recheck_source, snapshot.items(), lambda result: None)
        stage_seconds['final_source_raw_pin_recheck'] = time.monotonic()-phase_start
        same_pin(pin(stop_path), stop_ref, 'Stop receipt changed')
        same_pin(pin(bundle/'manifest.json'), binding['bundle_manifest_ref'], 'Bundle changed during import')
        write_new(provenance/'source_snapshot.json', {'files': list(snapshot.values()), 'inventory': names_before})
        write_new(provenance/'continuation.json', {'schema': 'eafd.import020.pending_attempt_history.v1',
            'by_id': continuation, 'source_history_refs': list(history.values()),
            'driver_must_preserve_next_attempt_and_force_C': True, 'uncompleted_samples_imported': False})
        result = {'schema': 'eafd.completed_import020.report.v1', 'status': STATUS,
            'source_root': str(source), 'target_root': str(target), 'counts': imported,
            'requested_final_counts': counts, 'remaining_counts': {k: counts[k]-imported[k] for k in counts},
            'unique_RGB_count': len(seen), 'source_completed_count': len(receipts),
            'source_snapshot_ref': pin(provenance/'source_snapshot.json', target),
            'continuation_ref': pin(provenance/'continuation.json', target),
            'source_binding_ref': pin(provenance/'source_run_binding.json', target),
            'source_stop_ref': pin(provenance/'source_stop_receipt.json', target),
            'bundle_manifest_ref': pin(bundle/'manifest.json'), 'importer_ref': pin(__file__),
            'config_equivalence': config_comparison,
            'original_sample_files_byte_identical': True, 'source_inputs_modified': False,
            'prior_admission_audit_reused_not_rerun': True, 'new_numerical_or_visual_QA_claimed': False,
            'copy_mode': 'independent_bytes_no_hardlinks', 'seconds': time.monotonic()-start,
            'parallel_execution': {'version': 'bounded_ordered_threads025_v1',
                'workers': IMPORT_WORKERS, 'max_in_flight': IMPORT_WORKERS,
                'stages': ['admission_and_raw_validation', 'sample_byte_copy_and_target_pin_checks',
                           'final_source_raw_pin_recheck'],
                'result_order': 'sorted_source_completed_receipts',
                'validation_snapshots': 'isolated_then_ordered_conflict_checked_merge',
                'workers_join_before_lock_release_on_failure': True},
            'stage_seconds': stage_seconds, 'samples': records}
        write_new(target/'import_completed020.json', result)
        return result
    finally:
        source_lock.close()
        if target_lock: target_lock.close()


def self_test():
    """Small synthetic receipt fixtures only; no production data is imported."""
    import tempfile
    passed = []
    with tempfile.TemporaryDirectory(prefix='import020-fixture-') as temporary:
        base = Path(temporary); source = base/'source'; source.mkdir()
        bundle = base/'bundle'; bundle.mkdir(); write_new(bundle/'manifest.json', {'fixture': True})
        (source/'.driver.lock').touch(); (source/'ROI.png').write_bytes(b'fixture ROI')
        policy = {'seed': 1, 'threshold_raw': 3.145329656518916}
        config = {'fixture': True}
        binding = {'schema': 'eafd.production019.binding.v1', 'config': config, 'policy': policy,
                   'bundle_manifest_ref': pin(bundle/'manifest.json'),
                   'requested_counts': {'positive': 20000, 'negative': 2000}, 'max_attempts': 64}
        write_new(source/'run_binding.json', binding)
        sid = 'negative_000000'; sample = source/'samples'/sid; sample.mkdir(parents=True)
        (sample/'image.png').write_bytes(b'synthetic image bytes for receipt unit test')
        (sample/'masks_rgba.png').write_bytes(b'synthetic mask bytes')
        scores = {'factor_scores': {'C': 0., 'F': .1, 'G': .2, 'D': .3}}
        pixels = {'C': 0, 'F': 10, 'G': 20, 'D': 30}
        payload = {p.name: pin(p, sample) for p in sample.iterdir()}
        meta = {'id': sid, 'image_class': 0, 'seed': 9, 'scores': scores,
                'input_manifest_sha256': binding['bundle_manifest_ref']['sha256'],
                'geometry': {'factors': {f: {'visible_pixels': n} for f, n in pixels.items()}},
                'payload_refs': payload}
        write_new(sample/'metadata.json', meta)
        artifacts = {p.name: pin(p, source) for p in sample.iterdir()}
        attempt = source/'attempts'/sid/'attempt_0001'
        pub = {'id': sid, 'image_class': 0, 'index': 0, 'attempt': 1, 'seed': 9,
               'C_requested': False, 'scores': scores, 'factor_pixels': pixels,
               'RGB_pixel_sha256': '1'*64, 'metadata_ref': artifacts['metadata.json'],
               'artifact_refs': artifacts, 'sample_dir': str(sample), 'attempt_root': str(attempt)}
        write_new(attempt/'publication.json', pub)
        audit = {'id': sid, 'image_class': 0, 'status': 'PASS', 'scores': scores,
                 'factor_pixels': pixels, 'RGB_pixel_sha256': '1'*64,
                 'metadata_ref': pin(sample/'metadata.json'), 'image_ref': pin(sample/'image.png'),
                 'negative_exact_source_scores': True, 'negative_RGB_transform_and_label_copy_replayed': True}
        admission = {'index': 0, 'image_class': 0, 'attempt': 1, 'attempt_seed': 9,
                     'C_policy': None, 'independent_audit': audit, 'seconds': 2.}
        write_new(sample/'admission.json', admission)
        complete = {**pub, **admission, 'admission_ref': pin(sample/'admission.json', source)}
        write_new(source/'completed'/f'{sid}.json', complete)
        pending = source/'attempts'/'positive_000003'/'attempt_0001'
        write_new(pending/'attempt_binding.json', {'id':'positive_000003','attempt':1,'force_C':False})
        write_new(source/'rejections'/'positive_000003'/'0001.json', {
            'id':'positive_000003','attempt':1,'status':'REJECT_SCORE_POLICY','C_policy':{'next_force_C':True}})
        (source/'attempts'/'positive_000003'/'attempt_0002').mkdir()  # Stopped before the next binding write.
        stop = base/'stop.json'
        write_new(stop, {'status': 'SOURCE_RUN_STOPPED_FOR_IMMUTABLE_IMPORT', 'source_root': str(source),
                        'source_run_binding_ref': pin(source/'run_binding.json'),
                        'own_unit': {'ActiveState': 'inactive', 'MainPID': 0, 'TasksCurrent': 0}})
        out = base/'target'; report = import_completed(source, out, bundle, policy, stop, config=config)
        require(report['counts'] == {'positive': 0, 'negative': 1} and report['status'] == STATUS, 'Fixture import failed')
        require((out/'samples'/sid/'metadata.json').read_bytes() == (sample/'metadata.json').read_bytes(), 'Metadata altered')
        require((out/'samples'/sid/'admission.json').read_bytes() == (sample/'admission.json').read_bytes(), 'Audit altered')
        require(read(out/'completed'/f'{sid}.json')['attempt_root'] != complete['attempt_root'], 'Attempt not rebound')
        continued = read(out/report['continuation_ref']['path'])['by_id']['positive_000003']
        require(continued['next_attempt'] == 3 and continued['force_C_for_next_attempt'] is True, 'C transition lost across interrupted attempt')
        passed.append('negative nonzeroFGD values and all source sample bytes preserved; new publication rebound')
        passed.append('unfinished next attempt and prior C=true transition preserved across empty interrupted attempt')
        def must_fail(callback, text):
            try: callback()
            except (ValueError, BlockingIOError): passed.append(text)
            else: raise AssertionError(text+' did not reject')
        must_fail(lambda: import_completed(source, out, bundle, policy, stop, config=config), 'existing target cannot be replaced')
        config_equivalence({'seed':1,'catalog_cache':{}},{'seed':1,'performance020':{'exact_cuda':True}})
        passed.append('explicit catalog and verified-performance controls excluded from semantic config equality')
        must_fail(lambda: config_equivalence({'seed':1,'C_fraction':.5},{'seed':1,'C_fraction':1.}), 'actual model/data config change rejected')
        must_fail(lambda: semantic_config({'performance020':{'unknown_quality_change':True}}), 'unknown performance control rejected')
        with (source/'.driver.lock').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            must_fail(lambda: import_completed(source, base/'active-target', bundle, policy, stop, config=config), 'active source lock rejected')
        old = (sample/'image.png').read_bytes(); (sample/'image.png').write_bytes(old+b'mutation')
        must_fail(lambda: import_completed(source, base/'corrupt-target', bundle, policy, stop, config=config), 'mutated admitted payload rejected')
        (sample/'image.png').write_bytes(old)
        write_new(source/'failures'/'positive_000003'/'0001.json', {'status': 'FAIL_INTEGRITY'})
        must_fail(lambda: import_completed(source, base/'fatal-target', bundle, policy, stop, config=config), 'unresolved source integrity failure rejected')
    return {'status': 'PASS', 'scope': 'synthetic receipt/locking/path/hash fixtures only', 'tests': passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    for key in ('source', 'target', 'bundle', 'policy', 'config', 'stop-receipt'):
        parser.add_argument('--'+key, type=Path)
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test())); return
    require(all(getattr(args, name) is not None for name in
                ('source', 'target', 'bundle', 'policy', 'config', 'stop_receipt')), 'All import paths are required')
    result = import_completed(args.source, args.target, args.bundle, read(args.policy), args.stop_receipt,
                              config=read(args.config))
    print(json.dumps({k: result[k] for k in ('status', 'counts', 'remaining_counts', 'seconds')}))


if __name__ == '__main__':
    main()
