"""Two-rank CPU C-only warm start: frozen base and exact resumed trajectory."""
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_eafd as eafd
from test_data import Fixture, digest


@unittest.skipUnless(torch.distributed.is_available() and torch.distributed.is_gloo_available(),
                     'Two-rank CPU C refinement requires the PyTorch Gloo backend')
class CRefinementDistributedIntegrationTests(unittest.TestCase):
    def test_two_rank_c_only_warm_start_and_exact_resume_preserve_base(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = Fixture(root)
            fixture.prepare()
            common = [sys.executable, str(Path(eafd.__file__)), 'train',
                      '--index-dir', str(fixture.index), '--device', 'cpu', '--precision', 'fp32',
                      '--cpu-threads', '1', '--num-workers', '0',
                      '--tile-size', '32', '--tile-stride', '16', '--batch-size', '2',
                      '--grad-accum', '2', '--epochs', '1', '--warmup-epochs', '0',
                      '--log-every', '1', '--val-log-every', '1', '--save-every-steps', '0',
                      '--cache-mode', 'none']
            clean_environment = dict(os.environ, OMP_NUM_THREADS='1')
            for name in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT'):
                clean_environment.pop(name, None)
            baseline_result = subprocess.run(common + [
                '--output-dir', str(root / 'baseline'), '--encoder', 'convnextv2_atto',
                '--no-pretrained', '--decoder-channels', *(['16'] * 5), '--drop-path', '.3'],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                env=clean_environment, timeout=180)
            self.assertEqual(baseline_result.returncode, 0, baseline_result.stdout)
            source_path = root / 'baseline/best.pt'
            source = eafd.load_checkpoint(source_path)
            source_hash = digest(source_path)
            refinement = ['--train-mode', 'c-refine', '--c-topology-weight', '.1',
                          '--crop-c-probability', '.5']

            def run_two_ranks(*extra):
                with socket.socket() as address:
                    address.bind(('127.0.0.1', 0))
                    port = str(address.getsockname()[1])
                processes, outputs = [], []
                try:
                    for rank in range(2):
                        environment = dict(clean_environment, WORLD_SIZE='2', RANK=str(rank),
                                           LOCAL_RANK=str(rank), MASTER_ADDR='127.0.0.1', MASTER_PORT=port)
                        processes.append(subprocess.Popen(common + refinement + list(extra),
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, env=environment))
                    for process in processes:
                        outputs.append(process.communicate(timeout=180)[0])
                    for process in processes:
                        self.assertEqual(process.returncode, 0, '\n'.join(outputs))
                    return outputs
                finally:
                    for process in processes:
                        if process.poll() is None:
                            process.kill()
                            process.communicate(timeout=10)

            run_two_ranks('--output-dir', str(root / 'continuous'), '--init-from', str(source_path))
            outputs = run_two_ranks('--output-dir', str(root / 'resumed'),
                                    '--init-from', str(source_path), '--max-steps', '1')
            self.assertIn('"new_zero_initialized_c_refiner": true', outputs[0])
            partial = eafd.load_checkpoint(root / 'resumed/latest.pt')
            self.assertEqual(partial['cursor'], {'epoch': 0, 'next_batch': 2, 'global_step': 1})
            self.assertEqual(len(partial['rng_by_rank']), 2)
            self.assertEqual(partial['args']['factor_weights'], [1., 0., 0., 0.])
            self.assertEqual(partial['args']['train_mode'], 'c-refine')
            self.assertEqual(partial['args']['selection_metric'], 'c-iou')
            self.assertEqual(len(partial['optimizer']['param_groups']), 1)
            self.assertEqual(partial['initialization']['sha256'], source_hash)
            for name, tensor in source['model'].items():
                torch.testing.assert_close(partial['model'][name], tensor, rtol=0, atol=0, msg=name)

            run_two_ranks('--output-dir', str(root / 'resumed'), '--resume', 'latest')
            continuous = eafd.load_checkpoint(root / 'continuous/latest.pt')
            resumed = eafd.load_checkpoint(root / 'resumed/latest.pt')
            self.assertEqual(resumed['cursor'], {'epoch': 1, 'next_batch': 0, 'global_step': 2})
            self.assertEqual(continuous['cursor'], resumed['cursor'])
            self.assertEqual(continuous['scheduler'], resumed['scheduler'])
            self.assertEqual(continuous['best_score'], resumed['best_score'])
            self.assertEqual(len(resumed['rng_by_rank']), 2)
            for name, tensor in continuous['model'].items():
                torch.testing.assert_close(tensor, resumed['model'][name], rtol=0, atol=0, msg=name)
                if not name.startswith('c_refiner.'):
                    torch.testing.assert_close(tensor, source['model'][name], rtol=0, atol=0, msg=name)
            self.assertEqual(continuous['optimizer']['param_groups'], resumed['optimizer']['param_groups'])
            self.assertEqual(set(continuous['optimizer']['state']), set(resumed['optimizer']['state']))
            for parameter, state in continuous['optimizer']['state'].items():
                for name, value in state.items():
                    other = resumed['optimizer']['state'][parameter][name]
                    if isinstance(value, torch.Tensor):
                        torch.testing.assert_close(value, other, rtol=0, atol=0,
                                                   msg=f'optimizer {parameter} {name}')
                    else:
                        self.assertEqual(value, other)
            metrics = json.loads((root / 'resumed/validation_epoch_0001.json').read_text())
            continuous_metrics = json.loads((root / 'continuous/validation_epoch_0001.json').read_text())
            self.assertEqual(metrics, continuous_metrics)
            self.assertEqual(metrics['images'], 3)  # Unequal validation shards: rank 0=2, rank 1=1.
            self.assertEqual(metrics['selection_score'], metrics['factors']['C']['iou'])
            self.assertEqual(digest(source_path), source_hash)

            # Verify preserved F/G/D as a function, not just immutable parameter tensors.
            torch.set_num_threads(1)
            baseline_model = eafd.EAFDModel(**source['model_config']).eval()
            baseline_model.load_state_dict(source['model'], strict=True)
            refined_model = eafd.EAFDModel(**resumed['model_config']).eval()
            refined_model.load_state_dict(resumed['model'], strict=True)
            generator = torch.Generator().manual_seed(993)
            rgb = torch.rand(2, 3, 32, 64, generator=generator)
            with torch.no_grad():
                baseline_logits, refined_logits = baseline_model(rgb), refined_model(rgb)
            torch.testing.assert_close(refined_logits[:, 1:], baseline_logits[:, 1:], rtol=0, atol=0)
            self.assertFalse(torch.equal(refined_logits[:, 0], baseline_logits[:, 0]))


if __name__ == '__main__':
    unittest.main()
