"""Independent C path: two CPU/Gloo ranks, accumulated gradients and exact resume."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_eafd as eafd
from test_data import Fixture, digest
from test_c_highres import write_baseline, assert_nested_exact


@unittest.skipUnless(torch.distributed.is_available() and torch.distributed.is_gloo_available(),
                     'Two-rank CPU test requires the PyTorch Gloo backend')
class CHighResolutionDistributedTests(unittest.TestCase):
    def test_two_rank_highres_exact_resume_with_frozen_base(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = Fixture(root)
            _, metadata = fixture.prepare()
            path = root / 'baseline.pt'
            baseline = write_baseline(path, metadata['fingerprint'])
            initial_hash = digest(path)
            common = [sys.executable, eafd.__file__, 'train', '--index-dir', str(fixture.index),
                      '--device', 'cpu', '--precision', 'fp32', '--cpu-threads', '1', '--num-workers', '0',
                      '--tile-size', '32', '--tile-stride', '16', '--batch-size', '2', '--grad-accum', '2',
                      '--epochs', '1', '--warmup-epochs', '0', '--train-mode', 'c-highres',
                      '--c-highres-channels', '4', '8', '16', '--c-context-channels', '4',
                      '--c-topology-weight', '.1', '--gradient-checkpointing', '--log-every', '1',
                      '--val-log-every', '1', '--save-every-steps', '0', '--cache-mode', 'none']

            def run(*extra):
                with socket.socket() as address:
                    address.bind(('127.0.0.1', 0))
                    port = str(address.getsockname()[1])
                processes, outputs = [], []
                try:
                    for rank in range(2):
                        environment = dict(os.environ, OMP_NUM_THREADS='1', WORLD_SIZE='2',
                                           RANK=str(rank), LOCAL_RANK=str(rank),
                                           MASTER_ADDR='127.0.0.1', MASTER_PORT=port)
                        processes.append(subprocess.Popen(common + list(extra), text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment))
                    for process in processes:
                        outputs.append(process.communicate(timeout=180)[0])
                    for process in processes:
                        self.assertEqual(process.returncode, 0, '\n'.join(outputs))
                finally:
                    for process in processes:
                        if process.poll() is None:
                            process.kill()
                            process.communicate(timeout=10)

            run('--output-dir', str(root / 'full'), '--init-from', str(path))
            run('--output-dir', str(root / 'resumed'), '--init-from', str(path), '--max-steps', '1')
            partial = eafd.load_checkpoint(root / 'resumed/latest.pt')
            self.assertEqual(partial['cursor'], {'epoch': 0, 'next_batch': 2, 'global_step': 1})
            self.assertEqual(len(partial['rng_by_rank']), 2)
            run('--output-dir', str(root / 'resumed'), '--resume', 'latest')
            full, resumed = (eafd.load_checkpoint(root / run / 'latest.pt') for run in ('full', 'resumed'))
            self.assertEqual(full['cursor'], {'epoch': 1, 'next_batch': 0, 'global_step': 2})
            self.assertEqual(full['cursor'], resumed['cursor'])
            self.assertEqual(full['scheduler'], resumed['scheduler'])
            self.assertEqual(full['best_score'], resumed['best_score'])
            self.assertTrue(full['optimizer']['state'])
            assert_nested_exact(self, full['optimizer'], resumed['optimizer'], 'optimizer')
            assert_nested_exact(self, full['scaler'], resumed['scaler'], 'scaler')
            for name, value in full['model'].items():
                torch.testing.assert_close(value, resumed['model'][name], rtol=0, atol=0, msg=name)
                if not name.startswith('c_highres_branch.'):
                    torch.testing.assert_close(value, baseline['model'][name], rtol=0, atol=0, msg=name)
            self.assertEqual(initial_hash, digest(path))
            metrics = json.loads((root / 'resumed/validation_epoch_0001.json').read_text())
            self.assertEqual(metrics['images'], 3)
            self.assertEqual(metrics['selection_score'], metrics['factors']['C']['iou'])


if __name__ == '__main__':
    unittest.main()
