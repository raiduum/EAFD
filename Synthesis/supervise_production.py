"""Execute one pinned019 driver in its own systemd unit; never restart it.

An actual process return is recorded separately from exact-count completion.
The supervisor does not claim physical/visual validity or redo per-sample QA.
"""
from pathlib import Path
import argparse
import collections
import datetime
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time

REMOTE_ROOT = Path('/home/ai02/workspace/EAFD/synthesis_2048_20261013_001')
BUNDLE_ROOT = Path('/home/ai02/workspace/EAFD/Synthesis_Data')
BUNDLE_SHA = '59f8c7b91c9b39b65fb92e3cb7a0519bef0cadef24d847a7a284a7cd0dc765ac'
PASS = 'PASS_EXACT_COUNTS_AND_INDEPENDENT_SAMPLE_AUDIT'
MAX_WORKERS = 192


def pin(path):
    p = Path(path)
    h = hashlib.sha256()
    size = 0
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
            size += len(b)
    return {'path': str(p), 'sha256': h.hexdigest(), 'bytes': size}


def write(path, value):
    p = Path(path)
    with p.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(str(p.parent), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_workers(workers):
    require(type(workers) is int and 1 <= workers <= MAX_WORKERS,
            'Workers must be an integer in1..192')


def validate_counts(mode, positive, negative):
    require(type(positive) is int and type(negative) is int, 'Counts must be integers')
    require(positive >= 0 and negative >= 0, 'Counts cannot be negative')
    expected = {'production': (20000, 2000), 'negative': (0, 2000)}
    if mode == 'profile':
        require(0 < positive + negative <= 64, 'Profile must contain1..64 samples')
    else:
        require(mode in expected and (positive, negative) == expected[mode],
                'Mode requires its exact authorized counts')


def verify_refs(spec):
    refs = spec['code_refs'] + [spec[k] for k in
                              ('config_ref', 'policy_ref', 'input_manifest_ref')]
    for ref in refs:
        got = pin(ref['path'])
        require(all(got[k] == ref[k] for k in ('sha256', 'bytes')),
                'Raw pin mismatch: ' + ref['path'])
    require(spec['input_manifest_ref']['sha256'] == BUNDLE_SHA, 'Wrong bundle authority')


def resources():
    lines = Path('/proc/self/cgroup').read_text().splitlines()
    rel = next(line.split(':', 2)[2] for line in lines if line.startswith('0::'))
    cg = Path('/sys/fs/cgroup') / rel.lstrip('/')
    result = {'own_cgroup': str(cg)}
    for name in ('cpu.max', 'memory.max', 'memory.swap.max', 'memory.current',
                 'memory.peak', 'memory.events', 'cpu.stat'):
        p = cg / name
        result[name] = p.read_text().strip() if p.is_file() else None
    return result


def verify_resources(value):
    quota, period = map(int, value['cpu.max'].split())
    require(0 < quota / period <= 188.0 + 1e-9, 'CPU cgroup ceiling differs')
    require(449_999_000_000 <= int(value['memory.max']) <= 450_000_000_000,
            'RAM cgroup ceiling differs')
    require(int(value['memory.swap.max']) == 0, 'Swap must be zero')


def stable_json(path):
    p = Path(path)
    before = p.stat()
    raw = p.read_bytes()
    after = p.stat()
    require((before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_ino, after.st_size, after.st_mtime_ns) and len(raw) == after.st_size,
            'Concurrent final JSON change: ' + str(p))
    return json.loads(raw), {'path': str(p), 'sha256': hashlib.sha256(raw).hexdigest(),
                             'bytes': len(raw), 'stable_raw_read': True}


def check_completion(output, mode, positive, negative):
    validate_counts(mode, positive, negative)
    completion, completion_ref = stable_json(Path(output) / 'completion.json')
    manifest, manifest_ref = stable_json(Path(output) / 'manifest.json')
    counts = {'positive': positive, 'negative': negative}
    require(completion.get('status') == PASS and manifest.get('status') == PASS,
            'Completion/manifest success statuses required')
    require(completion.get('counts') == counts and completion.get('requested_counts') == counts,
            'Completion actual/requested counts differ')
    require(completion.get('failed_count') == 0, 'Completion includes failed outputs')
    samples = manifest.get('samples')
    require(isinstance(samples, list) and len(samples) == positive + negative,
            'Manifest sample count differs')
    expected = {f'positive_{i:06d}': 1 for i in range(positive)}
    expected.update({f'negative_{i:06d}': 0 for i in range(negative)})
    ids = [row.get('id') for row in samples]
    require(len(set(ids)) == len(ids) and set(ids) == set(expected),
            'Manifest IDs duplicated, missing, or outside requested scope')
    for row in samples:
        require(type(row.get('image_class')) is int and row['image_class'] == expected[row['id']],
                'Manifest class/ID mismatch')
        require(isinstance(row.get('metadata_ref'), dict) and
                isinstance(row.get('RGB_pixel_sha256'), str) and
                len(row['RGB_pixel_sha256']) == 64 and isinstance(row.get('scores'), dict),
                'Manifest admission evidence missing')
    if 'counts' in manifest:
        require(manifest['counts'] == counts, 'Manifest declared counts differ')
    return {'status': PASS, 'counts': counts, 'unique_ids': len(ids),
            'completion_ref': completion_ref, 'manifest_ref': manifest_ref,
            'scope': 'Exact-count closure; per-sample audit is performed by the pinned driver'}


def command_for(spec):
    command = [spec['python'], '-B', str(Path(spec['code_root']) / 'run_production.py'),
               '--bundle', spec['bundle'], '--output', spec['output'],
               '--config', spec['config_ref']['path'], '--policy', spec['policy_ref']['path'],
               '--workers', str(spec['workers']), '--positive', str(spec['positive']),
               '--negative', str(spec['negative']), '--mode', spec['mode']]
    if spec.get('resume', False):
        command.append('--resume')
    return command


def run(spec_path):
    spec_path = Path(spec_path).resolve()
    control = spec_path.parent
    started = time.time()
    child = None
    actual_rc = None
    error = None
    completion = None
    signals = []
    initial_resources = None

    def interrupted(number, _frame):
        signals.append(number)
        if child is not None and child.poll() is None:
            child.send_signal(number)

    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, interrupted)
    try:
        spec = json.loads(spec_path.read_text())
        require(spec['schema'] == 'eafd.production019.launch_spec.v1', 'Unknown launch spec')
        validate_counts(spec['mode'], spec['positive'], spec['negative'])
        validate_workers(spec['workers'])
        require(Path(spec['bundle']) == BUNDLE_ROOT, 'Unexpected bundle root')
        require(Path(spec['control']) == control and control.parent == REMOTE_ROOT,
                'Control is not bound to this launch spec')
        require(Path(spec['code_root']).parent == REMOTE_ROOT and
                Path(spec['code_root']).name.startswith('code_production_019_'), 'Wrong code scope')
        output = Path(spec['output'])
        require(output.is_relative_to(REMOTE_ROOT) and
                ('production019_' in output.name or output.parent.name == 'production019'),
                'Wrong output scope')
        require(spec.get('automatic_restart') is False and spec.get('disconnect_survival', {}).get('linger') == 'yes',
                'Pinned no-restart/linger policy required')
        verify_refs(spec)
        if spec.get('resume'):
            require(output.is_dir() and isinstance(spec.get('resume_run_binding_ref'), dict),
                    'Resume requires an existing pinned own output')
            r = spec['resume_run_binding_ref']
            require(pin(output / 'run_binding.json') == r, 'Resume run binding changed')
        else:
            require(not output.exists(), 'Fresh output already exists')
        initial_resources = resources()
        verify_resources(initial_resources)
        command = command_for(spec)
        write(control / 'supervisor_started.json', {
            'status': 'STARTING_PINNED_PRODUCTION019_DRIVER', 'pid': os.getpid(),
            'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'command': command, 'launch_spec_ref': pin(spec_path),
            'resource_initial': initial_resources, 'automatic_restart': False,
            'limits_are_not_actual_utilization': True})
        require(not signals, 'Interrupted before driver launch')
        with (control / 'driver.stdout.log').open('x') as out, (control / 'driver.stderr.log').open('x') as err:
            child = subprocess.Popen(command, cwd=spec['code_root'], stdout=out, stderr=err,
                                     env=os.environ.copy())
            write(control / 'child_started.json', {'pid': child.pid, 'argv': command,
                                                   'started_unix': time.time()})
            actual_rc = child.wait()
        if actual_rc == 0 and not signals:
            verify_refs(spec)
            completion = check_completion(output, spec['mode'], spec['positive'], spec['negative'])
    except BaseException as exc:
        error = type(exc).__name__ + ': ' + str(exc)
    try:
        final_resources = resources()
    except Exception as exc:
        final_resources = {'read_error': type(exc).__name__ + ': ' + str(exc)}
    successful = actual_rc == 0 and completion is not None and error is None and not signals
    result = {'status': 'PASS_DRIVER_RETURN_AND_EXACT_COMPLETION' if successful else 'NOT_COMPLETE',
              'actual_returncode': actual_rc, 'supervisor_error': error,
              'signals_received': signals, 'elapsed_seconds': time.time() - started,
              'completion': completion, 'resource_initial': initial_resources,
              'resource_final': final_resources, 'automatic_restart': False,
              'physical_or_visual_quality_approval': False}
    write(control / 'actual_return.json', result)
    return 0 if successful else (actual_rc if actual_rc and 0 < actual_rc < 256 else 1)


def self_test():
    import tempfile
    validate_counts('profile', 0, 48)
    validate_counts('production', 20000, 2000)
    validate_counts('negative', 0, 2000)
    for args in [('profile', 65, 0), ('production', 100, 0), ('negative', 1, 2000), ('profile', True, 0)]:
        try:
            validate_counts(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(args)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        c = {'status': PASS, 'counts': {'positive': 1, 'negative': 1},
             'requested_counts': {'positive': 1, 'negative': 1}, 'failed_count': 0}
        m = {'status': PASS, 'samples': [dict(id=sid, image_class=cls, metadata_ref={},
             RGB_pixel_sha256='a' * 64, scores={}) for sid, cls in [('positive_000000', 1), ('negative_000000', 0)]]}
        (p / 'completion.json').write_text(json.dumps(c))
        (p / 'manifest.json').write_text(json.dumps(m))
        check_completion(p, 'profile', 1, 1)
        m['samples'][1]['id'] = 'positive_000000'
        (p / 'manifest.json').write_text(json.dumps(m))
        try:
            check_completion(p, 'profile', 1, 1)
        except ValueError:
            pass
        else:
            raise AssertionError('Duplicate completion accepted')
    print('PASS supervisor019 bounded self-tests')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        parser.error('--spec required') if args.spec is None else None
        sys.exit(run(args.spec))
