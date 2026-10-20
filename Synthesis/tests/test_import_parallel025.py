"""Synthetic receipt fixtures; no production artifacts or numerical claims."""
import copy
import fcntl
import hashlib
import json
import math
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import import_completed020 as imp


def fixture(root, count=40):
    source = root / 'source'; source.mkdir()
    bundle = root / 'bundle'; bundle.mkdir()
    imp.write_new(bundle / 'manifest.json', {'synthetic_fixture': True})
    (source / '.driver.lock').touch()
    (source / 'ROI.png').write_bytes(b'synthetic ROI')
    policy = {'seed': 1, 'threshold_raw': 3.145329656518916}
    config = {'fixture': True, 'seed': 1}
    binding = {'schema': 'eafd.production019.binding.v1', 'policy': policy,
               'config': config, 'requested_counts': {'positive': 20000, 'negative': 2000},
               'bundle_manifest_ref': imp.pin(bundle / 'manifest.json'), 'max_attempts': 64}
    imp.write_new(source / 'run_binding.json', binding)
    for index in range(count):
        cls = int(index % 10 == 0)
        sid = f"{'positive' if cls else 'negative'}_{index:06d}"
        sample = source / 'samples' / sid; sample.mkdir(parents=True)
        (sample / 'image.png').write_bytes(('synthetic image ' + sid).encode())
        (sample / 'masks_rgba.png').write_bytes(('synthetic mask ' + sid).encode())
        factor_scores = dict(C=float(cls), F=.1, G=.2, D=.3)
        scores = {'factor_scores': factor_scores,
                  'weighted_sum': math.fsum(imp.WEIGHTS[f] * factor_scores[f] for f in imp.WEIGHTS)}
        pixels = dict(C=10 * cls, F=10, G=20, D=30)
        meta = {'id': sid, 'image_class': cls, 'seed': 9 + index,
                'scores': scores, 'C_requested': bool(cls),
                'input_manifest_sha256': binding['bundle_manifest_ref']['sha256'],
                'geometry': {'factor_pixels': pixels},
                'payload_refs': {p.name: imp.pin(p, sample) for p in sample.iterdir()}}
        imp.write_new(sample / 'metadata.json', meta)
        artifacts = {p.name: imp.pin(p, source) for p in sample.iterdir()}
        attempt = source / 'attempts' / sid / 'attempt_0001'
        rgbsha = hashlib.sha256((sample / 'image.png').read_bytes()).hexdigest()
        pub = {'id': sid, 'image_class': cls, 'index': index, 'attempt': 1,
               'seed': 9 + index, 'C_requested': bool(cls), 'scores': scores,
               'factor_pixels': pixels, 'RGB_pixel_sha256': rgbsha,
               'metadata_ref': artifacts['metadata.json'], 'artifact_refs': artifacts,
               'sample_dir': str(sample), 'attempt_root': str(attempt)}
        imp.write_new(attempt / 'publication.json', pub)
        audit = {'id': sid, 'image_class': cls, 'status': 'PASS', 'scores': scores,
                 'factor_pixels': pixels, 'RGB_pixel_sha256': rgbsha,
                 'metadata_ref': imp.pin(sample / 'metadata.json'),
                 'image_ref': imp.pin(sample / 'image.png'),
                 'scores_recomputed_independently': True, 'D_boundary': {'gap_pixels': 0},
                 'negative_exact_source_scores': True,
                 'negative_RGB_transform_and_label_copy_replayed': True}
        admission = {'index': index, 'image_class': cls, 'attempt': 1,
                     'attempt_seed': 9 + index, 'C_policy': None,
                     'independent_audit': audit, 'seconds': 1.}
        imp.write_new(sample / 'admission.json', admission)
        imp.write_new(source / 'completed' / (sid + '.json'),
                      {**pub, **admission, 'admission_ref': imp.pin(sample / 'admission.json', source)})
    pending = source / 'attempts' / 'positive_000999' / 'attempt_0001'
    imp.write_new(pending / 'attempt_binding.json',
                  {'id': 'positive_000999', 'attempt': 1, 'force_C': False})
    imp.write_new(source / 'rejections' / 'positive_000999' / '0001.json',
                  {'status': 'REJECT_SCORE_POLICY', 'C_policy': {'next_force_C': True}})
    (pending.parent / 'attempt_0002').mkdir()
    stop = root / 'stop.json'
    imp.write_new(stop, {'status': 'SOURCE_RUN_STOPPED_FOR_IMMUTABLE_IMPORT',
                        'source_root': str(source), 'source_run_binding_ref': imp.pin(source / 'run_binding.json'),
                        'own_unit': {'ActiveState': 'inactive', 'MainPID': 0, 'TasksCurrent': 0}})
    return source, bundle, policy, config, stop


def inventory(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


class ParallelImportTests(unittest.TestCase):
    def test_order_bound_and_failure_join(self):
        gate = threading.Barrier(16); lock = threading.Lock()
        active = 0; maximum = 0; finished = []
        def work(i):
            nonlocal active, maximum
            with lock:
                active += 1; maximum = max(maximum, active)
            try:
                gate.wait(timeout=3)
                if i == 0:
                    raise RuntimeError('injected validation failure')
                time.sleep(.01)
                return i
            finally:
                with lock:
                    active -= 1; finished.append(i)
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            imp._ordered_parallel(work, range(64), lambda value: None)
        self.assertEqual(active, 0)
        self.assertEqual(maximum, 16)
        self.assertEqual(set(finished), set(range(16)))
        received = []; caller = threading.get_ident()
        def consume(value):
            self.assertEqual(threading.get_ident(), caller); received.append(value)
        imp._ordered_parallel(lambda i: i * i, range(51), consume)
        self.assertEqual(received, [i * i for i in range(51)])

    def test_snapshot_conflict_rejected(self):
        original = {'x': {'path': 'x', 'sha256': 'a', 'bytes': 1}}
        with self.assertRaisesRegex(ValueError, 'Conflicting pin'):
            imp._merge_snapshot(original, {'x': {'path': 'x', 'sha256': 'b', 'bytes': 1}})
        self.assertEqual(original['x']['sha256'], 'a')

    def test_serial_parallel_full_receipts_and_bytes_identical(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source, bundle, policy, config, stop = fixture(root)
            before = inventory(source); outputs = []
            for workers in (1, 16):
                target = root / ('target' + str(workers))
                with patch.object(imp, 'IMPORT_WORKERS', workers):
                    report = imp.import_completed(source, target, bundle, policy, stop, config=config)
                self.assertEqual(report['status'], imp.STATUS)
                self.assertEqual(report['counts'], {'positive': 4, 'negative': 36})
                self.assertEqual(report['parallel_execution']['workers'], workers)
                self.assertEqual([r['id'] for r in report['samples']], sorted(r['id'] for r in report['samples']))
                self.assertEqual(inventory(source), before)
                self.assertEqual(imp.read(target / report['continuation_ref']['path'])['by_id']['positive_000999'],
                                 {'next_attempt': 3, 'force_C_for_next_attempt': True,
                                  'last_source_attempt': 2, 'not_counted_as_complete': True})
                for p in (source / 'samples').rglob('*'):
                    if p.is_file():
                        copied = target / p.relative_to(source)
                        self.assertEqual(p.read_bytes(), copied.read_bytes())
                        self.assertNotEqual((p.stat().st_dev, p.stat().st_ino),
                                            (copied.stat().st_dev, copied.stat().st_ino))
                outputs.append((target, report))
            (a, ar), (b, br) = outputs
            self.assertEqual((a / ar['source_snapshot_ref']['path']).read_bytes(),
                             (b / br['source_snapshot_ref']['path']).read_bytes())
            for p in (a / 'completed').glob('*.json'):
                old = json.dumps(imp.read(p), sort_keys=True).replace(str(a), '$TARGET')
                new = json.dumps(imp.read(b / 'completed' / p.name), sort_keys=True).replace(str(b), '$TARGET')
                self.assertEqual(old, new)

    def test_parallel_copy_failure_no_pass_and_locks_released(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source, bundle, policy, config, stop = fixture(root, 20)
            before = inventory(source); target = root / 'target'; real = imp.copy_new
            def fail(src, dst, expected=None):
                if Path(src).resolve() == (source / 'samples/negative_000007/image.png').resolve():
                    raise OSError('injected copy failure')
                return real(src, dst, expected)
            with patch.object(imp, 'copy_new', side_effect=fail):
                with self.assertRaisesRegex(OSError, 'injected copy'):
                    imp.import_completed(source, target, bundle, policy, stop, config=config)
            self.assertFalse((target / 'import_completed020.json').exists())
            self.assertTrue((target / 'source_imports/import020/pending.json').exists())
            self.assertEqual(inventory(source), before)
            self.assertFalse(any(t.name.startswith('import025') for t in threading.enumerate()))
            with (source / '.driver.lock').open('rb') as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_late_source_mutation_fails_final_parallel_recheck(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source, bundle, policy, config, stop = fixture(root, 20)
            target = root / 'target'; real = imp.copy_new
            victim = source / 'samples/negative_000007/image.png'
            def mutate(src, dst, expected=None):
                result = real(src, dst, expected)
                if Path(src).resolve() == victim.resolve():
                    victim.write_bytes(victim.read_bytes() + b'late-corruption')
                return result
            with patch.object(imp, 'copy_new', side_effect=mutate):
                with self.assertRaisesRegex(ValueError, 'Source changed'):
                    imp.import_completed(source, target, bundle, policy, stop, config=config)
            self.assertFalse((target / 'import_completed020.json').exists())
            self.assertFalse(any(t.name.startswith('import025') for t in threading.enumerate()))


if __name__ == '__main__':
    unittest.main()
