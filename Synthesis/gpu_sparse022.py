"""Current exact sparse CUDA/CPU solver; benchmark and profiling commands removed."""

from __future__ import annotations

import time

import numpy as np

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
