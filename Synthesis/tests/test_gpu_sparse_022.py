"""CPU contract tests plus opt-in actual CUDA raw-byte/whole-CG parity tests."""
import os
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gpu_sparse022 as candidate


def adversarial():
    # Unsorted/duplicate columns, empty rows, cancellation, explicit signed zero,
    # subnormal multiply and diagonal fractional screen. Sorting is not allowed.
    data = np.array([1e16, 1., -1e16, -0., 4.001, -1., -1.,
                     np.nextafter(0., 1.), 1. + 2.**-27, -1.], np.float64)
    indices = np.array([2, 0, 2, 3, 1, 0, 3, 2, 1, 1], np.int32)
    ptr = np.array([0, 3, 3, 4, 7, 8, 10], np.int32)
    return sparse.csr_matrix((data, indices, ptr), shape=(6, 6))


class CPUContract(unittest.TestCase):
    def test_snapshot_preserves_duplicates_unsorted_and_input(self):
        a = adversarial()
        old = [v.tobytes() for v in (a.data, a.indices, a.indptr)]
        b = candidate.csr_snapshot(a)
        self.assertEqual(old, [v.tobytes() for v in (b.data, b.indices, b.indptr)])
        self.assertEqual(old, [v.tobytes() for v in (a.data, a.indices, a.indptr)])
        a.data[0] = 0.
        self.assertEqual(b.data[0], 1e16)
        with self.assertRaises(ValueError):
            b.data[0] = 2.

    def test_separate_order_oracle_matches_actual_scipy(self):
        a = adversarial()
        x = np.array([1., 1. - 2.**-27, 1., -0., 1., 1.])
        self.assertEqual(candidate.sequential_reference(a, x).tobytes(), (a @ x).tobytes())
        # Sorting/coalescing changes the first cancellation result: detects a
        # supposedly harmless canonicalization/reduction-order mutation.
        other = a.copy(); other.sum_duplicates()
        self.assertNotEqual((a @ x).tobytes(), (other @ x).tobytes())

    def test_reject_unsupported_without_importing_cuda(self):
        a = sparse.eye(4, dtype=np.float64, format='csr')
        for bad in (a.astype(np.float32), a.tocsc(), a.toarray()):
            with self.assertRaises(TypeError):
                candidate.csr_snapshot(bad)
        a.data[0] = np.nan
        with self.assertRaises(ValueError):
            candidate.csr_snapshot(a)

    def test_invalid_indices_and_rectangular_reject(self):
        a = adversarial(); a.indices[0] = 9
        with self.assertRaises(ValueError):
            candidate.csr_snapshot(a)
        with self.assertRaises(ValueError):
            candidate.csr_snapshot(sparse.csr_matrix((2, 3), dtype=np.float64))

    def test_int64_storage_retained(self):
        a = adversarial(); a.indices = a.indices.astype(np.int64); a.indptr = a.indptr.astype(np.int64)
        b = candidate.csr_snapshot(a)
        self.assertEqual(b.indices.dtype, np.dtype('int64'))
        self.assertEqual(b.indices.tobytes(), a.indices.tobytes())
        self.assertEqual(b.indptr.tobytes(), a.indptr.tobytes())

    def test_grid_keeps_stencil_and_CG_cpu_reference(self):
        a = candidate.grid_fixture(12)
        self.assertLessEqual(int(np.diff(a.indptr).max()), 5)
        self.assertEqual((a-a.T).nnz, 0)
        _, result = candidate._cg_run(a, np.arange(144, dtype=np.float64), np.ones(144))
        self.assertEqual(result['info'], 0)


@unittest.skipUnless(os.environ.get('EAFD_TEST_CUDA_SPARSE022') == '1',
                     'explicit isolated CUDA runtime required; not GPU validation')
class ActualCUDA(unittest.TestCase):
    def test_adversarial_vectors_and_index_widths(self):
        for width in (np.int32, np.int64):
            a = adversarial(); a.indices = a.indices.astype(width); a.indptr = a.indptr.astype(width)
            op = candidate.CudaCSRMatvec(a, verify_each=True)
            saved = None
            for x in (np.ones(6), np.zeros(6), -np.zeros(6),
                      np.array([1., 1.-2.**-27, 1., -0., 1., 1.]),
                      np.random.default_rng(2).normal(size=6)):
                result = op @ x
                self.assertEqual(result.tobytes(), (a @ x).tobytes())
                if saved is None:
                    saved = (result, result.tobytes())
                self.assertEqual(saved[0].tobytes(), saved[1], 'Output buffer was reused')

    def test_whole_CG_every_iterate_unchanged(self):
        a = candidate.grid_fixture(32)
        rng = np.random.default_rng(221)
        rhs, initial = rng.normal(size=(2, a.shape[0]))
        op = candidate.CudaCSRMatvec(a, verify_each=True)
        cpu, cm = candidate._cg_run(a, rhs, initial)
        gpu, gm = candidate._cg_run(op, rhs, initial)
        self.assertEqual(cm['info'], 0)
        self.assertEqual(gm['info'], 0)
        self.assertEqual(cm['iterations'], gm['iterations'])
        self.assertEqual(cm['trajectory_sha256'], gm['trajectory_sha256'])
        self.assertEqual(cpu.tobytes(), gpu.tobytes())

    def test_bit_fault_is_rejected(self):
        a = candidate.grid_fixture(4)
        op = candidate.CudaCSRMatvec(a, verify_each=True)
        original = op.cp.asnumpy
        def corrupted(array, *args, **kwargs):
            result = original(array, *args, **kwargs)
            result.view(np.uint64)[0] ^= np.uint64(1)
            return result
        from unittest.mock import patch
        with patch.object(op.cp, 'asnumpy', corrupted):
            with self.assertRaises(candidate.ExactnessError):
                op @ np.ones(16)


if __name__ == '__main__':
    unittest.main()
