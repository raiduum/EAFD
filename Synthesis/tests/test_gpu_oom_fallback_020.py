"""GPU-free fault injection for narrow, observable original-SciPy fallback."""
from contextlib import redirect_stderr
import io
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import gpu_gaussian020 as gaussian
import gpu_distance020 as distance


class AllocationOOM(MemoryError):
    pass


class RuntimeCUDAError(RuntimeError):
    def __init__(self, status):
        super().__init__(str(status))
        self.status = status


def cupy_stub(pool=None):
    pool = pool if pool is not None else Mock()
    device = Mock()
    return SimpleNamespace(cuda=SimpleNamespace(
        memory=SimpleNamespace(OutOfMemoryError=AllocationOOM),
        runtime=SimpleNamespace(CUDARuntimeError=RuntimeCUDAError),
        Device=Mock(return_value=device)), get_default_memory_pool=Mock(return_value=pool))


class GPUOOMFallback(unittest.TestCase):
    def setUp(self):
        self.cp = cupy_stub()
        self.patches = [patch.object(gaussian, '_cp', self.cp),
                        patch.object(gaussian, '_oom_warning_pid', None),
                        patch.dict(sys.modules, {'cupy':self.cp})]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def test_gaussian_both_allocation_errors_return_original_scipy_exact(self):
        a = np.arange(18*21, dtype=np.float32).reshape(18,21)
        original = a.copy()
        expected = gaussian.CPU_GAUSSIAN(a, (1.5,2.), mode='constant', truncate=3.)
        for error in (AllocationOOM(), RuntimeCUDAError(2)):
            with patch.object(gaussian, '_gaussian_filter_gpu', side_effect=error), redirect_stderr(io.StringIO()):
                actual = gaussian.gaussian_filter(a, (1.5,2.), mode='constant', truncate=3.)
            self.assertTrue(np.array_equal(actual, expected))
            self.assertTrue(np.array_equal(a, original))

    def test_distance_both_signatures_return_original_scipy_exact(self):
        a = np.ones((64,80), bool); a[13,28] = False
        original = a.copy()
        for indices in (False,True):
            for error in (AllocationOOM(), RuntimeCUDAError(2)):
                expected = distance.CPU_EDT(a, return_indices=indices)
                with patch.object(distance, '_distance_transform_edt_gpu', side_effect=error), redirect_stderr(io.StringIO()):
                    actual = distance.distance_transform_edt(a, return_indices=indices)
                if indices:
                    self.assertTrue(all(np.array_equal(x,y) for x,y in zip(actual, expected)))
                else:
                    self.assertTrue(np.array_equal(actual, expected))
                self.assertTrue(np.array_equal(a, original))

    def test_non_oom_exceptions_propagate_without_cpu_or_pool_cleanup(self):
        for error in (RuntimeCUDAError(700), ValueError('numerical failure'), MemoryError('host RAM')):
            cpu = Mock()
            with self.assertRaises(type(error)) as caught:
                gaussian._gpu_or_cpu(Mock(side_effect=error), cpu)
            self.assertIs(caught.exception, error)
            cpu.assert_not_called()
        self.cp.get_default_memory_pool.assert_not_called()

    def test_failed_gpu_temporaries_released_before_pool_cleanup_and_cpu(self):
        events = []
        class Temporary:
            def __del__(self):
                events.append('released')
        def gpu_call():
            temporary = Temporary()
            raise AllocationOOM()
        self.cp.get_default_memory_pool.return_value.free_all_blocks.side_effect = lambda: events.append('pool')
        def cpu_call():
            events.append('cpu')
            return 42
        with redirect_stderr(io.StringIO()):
            self.assertEqual(gaussian._gpu_or_cpu(gpu_call, cpu_call),42)
        self.assertEqual(events,['released','pool','cpu'])

    def test_only_one_warning_per_process_and_cleanup_oom_is_safe(self):
        self.cp.get_default_memory_pool.return_value.free_all_blocks.side_effect = RuntimeCUDAError(2)
        output = io.StringIO()
        with redirect_stderr(output):
            for _ in range(2):
                self.assertEqual(gaussian._gpu_or_cpu(Mock(side_effect=AllocationOOM()),lambda:7),7)
        self.assertEqual(len(output.getvalue().splitlines()),1)
        self.assertIn('original SciPy CPU',output.getvalue())

    def test_cleanup_non_oom_still_propagates(self):
        self.cp.get_default_memory_pool.return_value.free_all_blocks.side_effect = RuntimeCUDAError(700)
        cpu = Mock()
        with self.assertRaises(RuntimeCUDAError) as caught:
            gaussian._gpu_or_cpu(Mock(side_effect=AllocationOOM()),cpu)
        self.assertEqual(caught.exception.status,700)
        cpu.assert_not_called()

    def test_failed_device_init_does_not_cache_cupy_and_can_retry(self):
        self.cp.cuda.Device.return_value.use.side_effect = [RuntimeCUDAError(2),None]
        with patch.object(gaussian,'_cp',None):
            with self.assertRaises(RuntimeCUDAError):
                gaussian._device()
            self.assertIsNone(gaussian._cp)
            self.assertIs(gaussian._device(),self.cp)
            self.assertIs(gaussian._cp,self.cp)
        self.assertEqual(self.cp.cuda.Device.return_value.use.call_count,2)


if __name__ == '__main__':
    unittest.main()
