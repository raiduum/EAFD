"""Opt-in CSR matvec with no global SciPy patch or solver replacement.

Each CUDA thread visits one CSR row in stored order, with separately rounded
binary64 multiply and add. SciPy CG, its dot products, stopping condition and
iteration updates all stay on the CPU. The immutable CSR is uploaded once;
each matvec transfers one input and one output vector. No cuSPARSE reduction,
float32 solve, tolerance change, preconditioning or sparse reordering is used.

Reference row loop: scipy/sparse/sparsetools/csr.h::csr_matvec (BSD-3-Clause),
https://github.com/scipy/scipy/blob/v1.16.2/scipy/sparse/sparsetools/csr.h
Compiler/CPU floating point behavior can differ: CUDA parity must be measured
on the actual runtime. This unintegrated prototype makes no universal exactness
or speed claim. A parity error raises; it never becomes an approximate success.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg

CPU_CG = cg


class ExactnessError(RuntimeError):
    pass


def _bytes_equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def csr_snapshot(matrix):
    """Validate and copy the supplied CSR without canonicalizing its row order."""
    if not sparse.issparse(matrix) or matrix.format != 'csr':
        raise TypeError('CSR only; no implicit sparse conversion/reordering')
    if matrix.dtype != np.dtype(np.float64):
        raise TypeError('Native float64 CSR only')
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 1:
        raise ValueError('Nonempty square operator required')
    if matrix.indices.dtype not in (np.dtype('int32'), np.dtype('int64')):
        raise TypeError('CSR indices must be int32 or int64')
    if matrix.indptr.dtype != matrix.indices.dtype:
        raise TypeError('Mixed CSR index dtypes are not supported')
    out = matrix.copy()
    # scipy.csr_matrix.copy may narrow otherwise valid int64 index arrays.
    # Retain the actual input representation for the matching CUDA index kernel.
    out.data = np.array(matrix.data, copy=True, order='C')
    out.indices = np.array(matrix.indices, copy=True, order='C')
    out.indptr = np.array(matrix.indptr, copy=True, order='C')
    # full_check must not sort/coalesce; compare the stored arrays afterwards.
    before = [v.tobytes() for v in (out.data, out.indices, out.indptr)]
    out.check_format(full_check=True)
    if before != [v.tobytes() for v in (out.data, out.indices, out.indptr)]:
        raise ValueError('CSR validation modified storage')
    if not np.isfinite(out.data).all():
        raise ValueError('Nonfinite matrix values are outside this experiment')
    for value in (out.data, out.indices, out.indptr):
        value.flags.writeable = False
    return out


def sequential_reference(matrix, vector):
    """Slow separate-rounding CPU oracle used only by small contract tests."""
    a = csr_snapshot(matrix)
    x = np.asarray(vector)
    if x.dtype != np.float64 or x.shape != (a.shape[1],):
        raise ValueError('Reference requires one float64 vector')
    result = np.zeros(a.shape[0], np.float64)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        for i in range(a.shape[0]):
            value = np.float64(0.)
            for j in range(a.indptr[i], a.indptr[i + 1]):
                product = np.float64(a.data[j] * x[a.indices[j]])
                value = np.float64(value + product)
            result[i] = np.float64(np.float64(0.) + value)
    return result


class CudaCSRMatvec(LinearOperator):
    """Explicit CPU-facing operator, scoped to one matrix and CUDA device.

    Not thread safe: use one instance per solve/worker. Returned arrays own their
    host storage. ``verify_each=True`` is a diagnostic mode that also executes
    every original SciPy matvec and demands raw-byte equality.
    """
    def __init__(self, matrix, *, device=0, verify_each=False):
        self.matrix = csr_snapshot(matrix)
        self.verify_each = bool(verify_each)
        # Deferred import keeps CPU-only audits/tests independent of CUDA.
        import cupy as cp
        self.cp = cp
        self.device_id = int(device)
        self.calls = 0
        self.total_matvec_seconds = 0.
        started = time.monotonic()
        with cp.cuda.Device(self.device_id):
            index_type = 'int' if self.matrix.indices.dtype.itemsize == 4 else 'long long'
            kernel_source = r'''
            extern "C" __global__ void csr_row_order(
                const INDEX* ptr, const INDEX* col, const double* data,
                const double* x, double* output, long long rows) {
                long long row = (long long)blockIdx.x * blockDim.x + threadIdx.x;
                if (row >= rows) return;
                double sum = 0.0;
                for (INDEX j = ptr[row]; j < ptr[row + 1]; ++j) {
                    double product = __dmul_rn(data[j], x[col[j]]);
                    sum = __dadd_rn(sum, product);
                }
                // SciPy starts with a zero-initialized output and adds sum.
                output[row] = __dadd_rn(0.0, sum);
            }
            '''.replace('INDEX', index_type)
            self.kernel = cp.RawKernel(kernel_source, 'csr_row_order',
                                       options=('--fmad=false', '--ftz=false'))
            self.g_ptr = cp.asarray(self.matrix.indptr)
            self.g_col = cp.asarray(self.matrix.indices)
            self.g_data = cp.asarray(self.matrix.data)
            self.g_x = cp.empty(self.matrix.shape[1], cp.float64)
            self.g_out = cp.empty(self.matrix.shape[0], cp.float64)
            cp.cuda.get_current_stream().synchronize()
        self.upload_seconds = time.monotonic() - started
        self.resident_bytes = sum(v.nbytes for v in
                                  (self.g_ptr, self.g_col, self.g_data, self.g_x, self.g_out))
        super().__init__(dtype=np.dtype('float64'), shape=self.matrix.shape)

    def _matvec(self, vector):
        x = np.asarray(vector)
        if x.dtype != np.float64 or x.shape not in ((self.shape[1],), (self.shape[1], 1)):
            raise TypeError('Only one native float64 host vector is supported')
        x = np.ascontiguousarray(x.reshape(-1))
        started = time.monotonic()
        cp = self.cp
        with cp.cuda.Device(self.device_id):
            self.g_x.set(x)
            self.kernel(((self.shape[0] + 255) // 256,), (256,),
                        (self.g_ptr, self.g_col, self.g_data, self.g_x,
                         self.g_out, np.int64(self.shape[0])))
            output = cp.asnumpy(self.g_out)  # Blocking D2H; includes launch/copy cost.
        self.calls += 1
        self.total_matvec_seconds += time.monotonic() - started
        if self.verify_each and not _bytes_equal(output, self.matrix @ x):
            raise ExactnessError('CUDA matvec differs from installed SciPy raw float64 bytes')
        return output

    def evidence(self):
        return {'shape': list(self.shape), 'nnz': int(self.matrix.nnz),
                'index_dtype': str(self.matrix.indices.dtype), 'calls': self.calls,
                'upload_seconds': self.upload_seconds, 'resident_bytes': self.resident_bytes,
                'round_trip_vector_bytes_per_call': 16 * self.shape[0],
                'total_matvec_seconds': self.total_matvec_seconds,
                'verify_each': self.verify_each, 'device': self.device_id,
                'accumulation': 'stored_CSR_order_separate_binary64_RN_multiply_add',
                'CPU_CG_unchanged': True, 'global_SciPy_patch': False}


class OptionalExactCG:
    """One CSR upload shared by a stage's RGB solves; CPU audit stays CPU.

    The two integrated callers use callbacks only to count iterations. They
    provide a reset function so a narrowly recognized CUDA OOM can discard the
    failed attempt and restart original CPU CG without changing those counts.
    Other exceptions propagate. No SciPy function is replaced globally.
    """
    def __init__(self, matrix):
        import gpu_gaussian020 as gaussian
        self.matrix = matrix
        self.gaussian = gaussian
        self.operator = None
        self.oom_fallbacks = 0
        self.cuda_disabled = False
        eligible = (sparse.issparse(matrix) and matrix.format == 'csr' and
                    matrix.dtype == np.float64 and matrix.shape[0] == matrix.shape[1]
                    and matrix.shape[0] >= 50000)
        if not eligible or not self._enabled():
            return
        failed = False
        try:
            cp = gaussian._device()
            self.operator = CudaCSRMatvec(matrix, device=cp.cuda.runtime.getDevice())
        except Exception as error:
            if not gaussian._is_cuda_oom(error):
                raise
            failed = True
        if failed:
            self._disable_after_oom()

    def _enabled(self):
        return (not self.cuda_disabled and
                self.gaussian.ndi.gaussian_filter is self.gaussian.gaussian_filter)

    def _disable_after_oom(self):
        # Release only this operator's allocations. Do not alter global CUDA
        # state or production/audit backends from inside a stage.
        self.operator = None
        self.cuda_disabled = True
        self.oom_fallbacks += 1

    def __call__(self, rhs, *, _reset_callback=None, **kwargs):
        if self.operator is None or not self._enabled():
            return CPU_CG(self.matrix, rhs, **kwargs)
        # Callers with irreversible callbacks are outside the narrow restart
        # contract, so keep them on CPU instead of replaying their side effects.
        if kwargs.get('callback') is not None and _reset_callback is None:
            return CPU_CG(self.matrix, rhs, **kwargs)
        original_rhs = np.array(rhs, copy=True)
        original_x0 = None if kwargs.get('x0') is None else np.array(kwargs['x0'], copy=True)
        trial_kwargs = dict(kwargs)
        if 'x0' in trial_kwargs:
            trial_kwargs['x0'] = None if original_x0 is None else original_x0.copy()
        failed = False
        try:
            return CPU_CG(self.operator, original_rhs.copy(), **trial_kwargs)
        except Exception as error:
            if not self.gaussian._is_cuda_oom(error):
                raise
            failed = True
        if failed:
            self._disable_after_oom()
            if _reset_callback is not None:
                _reset_callback()
            retry_kwargs = dict(kwargs)
            if 'x0' in retry_kwargs:
                retry_kwargs['x0'] = original_x0
            return CPU_CG(self.matrix, original_rhs, **retry_kwargs)


def cg_solver(matrix):
    """Prepare only the narrowly approved large-CSR, installed-Gaussian path."""
    return OptionalExactCG(matrix)


def grid_fixture(edge=494):
    """Synthetic 5-point SPD matrix near the observed243,538-row domain size."""
    if edge < 2:
        raise ValueError('edge must be at least2')
    n = edge * edge
    horizontal = np.full(n - 1, -1., np.float64)
    horizontal[np.arange(1, n) % edge == 0] = 0.
    a = sparse.diags((-np.ones(n-edge), horizontal,
                      np.full(n, 4. + float(np.float32(.001))), horizontal,
                      -np.ones(n-edge)), (-edge, -1, 0, 1, edge), format='csr')
    a.eliminate_zeros()
    return a


def _cg_run(operator, rhs, initial):
    trajectory = hashlib.sha256()
    iterations = [0]
    def callback(x):
        # Same CPU callback cost on both sides. Measures every iterate equality.
        trajectory.update(np.ascontiguousarray(x).tobytes())
        iterations[0] += 1
    started = time.monotonic()
    output, info = cg(operator, rhs, x0=initial.copy(), rtol=1e-6, atol=1e-6,
                      maxiter=3000, callback=callback)
    return output, {'seconds': time.monotonic() - started, 'info': int(info),
                    'iterations': iterations[0], 'trajectory_sha256': trajectory.hexdigest(),
                    'solution_sha256': hashlib.sha256(output.tobytes()).hexdigest()}


def benchmark(*, edge=494, device=0, repeats=50, solve=False, matrix_path=None):
    """Bounded explicit benchmark. CUDA unavailable is an error, never a PASS."""
    if repeats < 1:
        raise ValueError('repeats must be positive')
    a = csr_snapshot(sparse.load_npz(matrix_path) if matrix_path else grid_fixture(edge))
    rng = np.random.default_rng(22001)
    vectors = [rng.normal(size=a.shape[0]).astype(np.float64) for _ in range(4)]
    solves = None
    if solve:
        rhs, initial = vectors[0], vectors[1]
        cpu, cpu_cold = _cg_run(a, rhs, initial)
        cold_started = time.monotonic()
        op = CudaCSRMatvec(a, device=device)
        gpu, gpu_cold = _cg_run(op, rhs, initial)
        gpu_cold['including_context_upload_compile_seconds'] = time.monotonic() - cold_started
        cpu_warm_value, cpu_warm = _cg_run(a, rhs, initial)
        gpu_warm_value, gpu_warm = _cg_run(op, rhs, initial)
        exact = all(_bytes_equal(cpu, value) for value in (gpu, cpu_warm_value, gpu_warm_value))
        exact = exact and all(value['info'] == 0 and value['iterations'] == cpu_cold['iterations']
                              and value['trajectory_sha256'] == cpu_cold['trajectory_sha256']
                              for value in (cpu_cold, gpu_cold, cpu_warm, gpu_warm))
        solves = {'CPU_first': cpu_cold, 'GPU_cold_matvec_CPU_CG': gpu_cold,
                  'CPU_warm': cpu_warm, 'GPU_warm_matvec_CPU_CG': gpu_warm,
                  'all_iterates_byte_exact': exact,
                  'timing_includes_same_CPU_per_iteration_SHA_callback': True}
    else:
        op = CudaCSRMatvec(a, device=device)
    first = time.monotonic()
    warm = op @ vectors[0]
    warm_seconds = time.monotonic() - first
    if not _bytes_equal(warm, a @ vectors[0]):
        raise ExactnessError('Warmup matvec failed byte parity')
    for x in vectors:
        if not _bytes_equal(op @ x, a @ x):
            raise ExactnessError('Benchmark vector failed byte parity')
    elapsed = {}
    # Two reversed blocks reduce, but do not eliminate, ambient-load/order bias.
    for block, order in enumerate((('cpu', 'gpu'), ('gpu', 'cpu'))):
        for backend in order:
            operator = a if backend == 'cpu' else op
            started = time.monotonic()
            for i in range(repeats):
                operator @ vectors[i % len(vectors)]
            elapsed[f'{backend}_{block}'] = time.monotonic() - started
    result = {'status': 'PASS_MATVEC_BYTE_PARITY', 'fixture':
              'saved_CSR_matrix_random_RHS' if matrix_path else 'synthetic_5point_grid_not_actual_image',
              'numpy_version': np.__version__, 'scipy_version': scipy.__version__,
              'cupy_version': op.cp.__version__, 'first_timed_matvec_seconds': warm_seconds,
              'repeats_per_block': repeats, 'matvec_timings': elapsed,
              'operator': op.evidence(), 'production_integration': False,
              'limitations': ['Timing includes both vector transfers and host copies.',
                              'Concurrent workload can change wall time.',
                              'Synthetic/random RHS parity is not final image parity.']}
    result['matvec_CPU_over_GPU'] = ((elapsed['cpu_0'] + elapsed['cpu_1']) /
                                    (elapsed['gpu_0'] + elapsed['gpu_1']))
    if solves is not None:
        result['CG'] = solves
        result['status'] = 'PASS_CG_ALL_ITERATES_BYTE_PARITY' if solves['all_iterates_byte_exact'] else 'FAIL_CG_PARITY'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--edge', type=int, default=494)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--solve', action='store_true')
    parser.add_argument('--matrix', type=Path)
    args = parser.parse_args()
    # Reserve exclusively before any costly benchmark; do not overwrite evidence.
    with args.output.open('x') as stream:
        try:
            result = benchmark(edge=args.edge, device=args.device, repeats=args.repeats,
                               solve=args.solve, matrix_path=args.matrix)
        except Exception as error:
            json.dump({'status': 'FAIL', 'error_type': type(error).__name__,
                       'error': str(error), 'production_integration': False}, stream, indent=2)
            stream.write('\n')
            raise
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    if result['status'].startswith('FAIL'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
