"""Dispatch isolation and genuine restart semantics without requiring CUDA."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gpu_sparse022 as gs
import gpu_gaussian020 as gaussian


class Device:
    class cuda:
        class runtime:
            @staticmethod
            def getDevice(): return 1


class OOM(RuntimeError):
    pass


class Integration(unittest.TestCase):
    def setUp(self):
        self.old = gaussian.ndi.gaussian_filter
        gaussian.ndi.gaussian_filter = gaussian.CPU_GAUSSIAN

    def tearDown(self):
        gaussian.ndi.gaussian_filter = self.old

    def test_CPU_audit_never_initializes_GPU(self):
        a = sparse.eye(50000, format='csr', dtype=np.float64)
        with patch.object(gaussian, '_device', side_effect=AssertionError('CUDA during CPU audit')):
            solve = gs.cg_solver(a)
            actual, code = solve(np.ones(50000), rtol=1e-6, atol=1e-6)
        self.assertEqual(code, 0); self.assertEqual(actual.tobytes(), np.ones(50000).tobytes())

    def test_small_and_nonCSR_and_nonf64_stay_CPU(self):
        gaussian.ndi.gaussian_filter = gaussian.gaussian_filter
        matrices = [sparse.eye(49999, format='csr'), sparse.eye(50000, format='csc'),
                    sparse.eye(50000, format='csr', dtype=np.float32)]
        with patch.object(gaussian, '_device', side_effect=AssertionError('unsupported offload')):
            for matrix in matrices:
                self.assertIsNone(gs.cg_solver(matrix).operator)

    def test_upload_once_and_cpu_audit_bypasses_existing_operator(self):
        gaussian.ndi.gaussian_filter = gaussian.gaussian_filter
        a = sparse.eye(50000, format='csr'); token = object()
        with patch.object(gaussian, '_device', return_value=Device()), \
             patch.object(gs, 'CudaCSRMatvec', return_value=token) as constructor, \
             patch.object(gs, 'CPU_CG', return_value=('result', 0)) as cg:
            solve = gs.cg_solver(a)
            for _ in range(3): solve(np.ones(50000))
            self.assertEqual(constructor.call_count, 1)
            self.assertTrue(all(call.args[0] is token for call in cg.call_args_list))
            gaussian.ndi.gaussian_filter = gaussian.CPU_GAUSSIAN
            solve(np.ones(50000))
            self.assertIs(cg.call_args.args[0], a)

    def test_upload_OOM_falls_back_without_changing_kwargs(self):
        gaussian.ndi.gaussian_filter = gaussian.gaussian_filter
        a = sparse.eye(50000, format='csr'); rhs = np.ones(50000)
        with patch.object(gaussian, '_device', return_value=Device()), \
             patch.object(gs, 'CudaCSRMatvec', side_effect=OOM('allocation')), \
             patch.object(gaussian, '_is_cuda_oom', side_effect=lambda e: isinstance(e, OOM)), \
             patch.object(gs, 'CPU_CG', return_value=('CPU', 0)) as cg:
            solve = gs.cg_solver(a)
            result = solve(rhs, rtol=1e-6, atol=1e-6, maxiter=800)
        self.assertEqual(result, ('CPU', 0)); self.assertEqual(solve.oom_fallbacks, 1)
        self.assertIs(cg.call_args.args[0], a)
        self.assertEqual(cg.call_args.kwargs, {'rtol':1e-6, 'atol':1e-6, 'maxiter':800})

    def test_mid_solve_OOM_resets_stats_and_original_initial_guess(self):
        gaussian.ndi.gaussian_filter = gaussian.gaussian_filter
        a = sparse.eye(50000, format='csr'); token = object(); counter = [0]; calls=[]
        rhs = np.ones(50000); initial = np.full(50000, .5)
        def callback(_): counter[0] += 1
        def fake_cg(operator, b, **kwargs):
            calls.append(operator)
            if operator is token:
                kwargs['callback'](None); kwargs['callback'](None)
                b[:] = -7; kwargs['x0'][:] = -9  # Model an interrupted solver's mutations.
                raise OOM('mid solve')
            self.assertEqual(counter[0], 0)
            self.assertTrue((b==1).all()); self.assertTrue((kwargs['x0']==.5).all())
            kwargs['callback'](None)
            return np.ones(50000), 0
        with patch.object(gaussian, '_device', return_value=Device()), \
             patch.object(gs, 'CudaCSRMatvec', return_value=token), \
             patch.object(gaussian, '_is_cuda_oom', side_effect=lambda e: isinstance(e, OOM)), \
             patch.object(gs, 'CPU_CG', side_effect=fake_cg):
            solve = gs.cg_solver(a)
            result = solve(rhs, x0=initial, callback=callback,
                           _reset_callback=lambda:counter.__setitem__(0,0))
        self.assertEqual(calls, [token,a]); self.assertEqual(result[1],0)
        self.assertEqual(counter[0],1); self.assertIsNone(solve.operator)
        self.assertTrue((rhs==1).all()); self.assertTrue((initial==.5).all())

    def test_nonOOM_propagates_and_generic_callback_does_not_replay(self):
        gaussian.ndi.gaussian_filter = gaussian.gaussian_filter
        a=sparse.eye(50000,format='csr');token=object()
        with patch.object(gaussian,'_device',return_value=Device()), \
             patch.object(gs,'CudaCSRMatvec',return_value=token), \
             patch.object(gaussian,'_is_cuda_oom',return_value=False), \
             patch.object(gs,'CPU_CG',side_effect=ValueError('bad parity')) as cg:
            solve=gs.cg_solver(a)
            with self.assertRaisesRegex(ValueError,'bad parity'):
                solve(np.ones(50000))
            self.assertEqual(cg.call_count,1)
        with patch.object(gs,'CPU_CG',return_value=(None,0)) as cg:
            solve(np.ones(50000),callback=lambda x:None)
            self.assertIs(cg.call_args.args[0],a)


if __name__=='__main__': unittest.main()
