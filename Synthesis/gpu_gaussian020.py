"""Narrow Gaussian accelerator preserving SciPy's symmetric accumulation order.

Real 2D and HWC float32/64 order-zero spatial filters are accelerated.
Nearest or zero-constant boundaries use the exact SciPy pair accumulation order.
Weights come from the installed SciPy; axes retain their original order, and
each pass rounds into the original output dtype. No fused multiply-add or fast
math is used. Everything outside this narrow signature uses the CPU function.
Validation must compare final pixels as well as intermediate float arrays.
Algorithm reference: scipy/ndimage/src/ni_filters.c NI_Correlate1D (BSD-3-Clause).
"""
import os
import sys
import multiprocessing
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage._filters import _gaussian_kernel1d

CPU_GAUSSIAN = ndi.gaussian_filter
_kernels = {}
_cp = None
_oom_warning_pid = None


def _device():
    global _cp
    if _cp is None:
        import cupy
        identity=multiprocessing.current_process()._identity
        slot=(identity[0]-1)%2 if identity else os.getpid()%2
        cupy.cuda.Device(int(os.environ.get('EAFD_GPU_DEVICE', slot))).use()
        cupy.get_default_memory_pool().set_limit(size=1_000_000_000)
        # A failed context initialization must not mark the device ready.
        _cp = cupy
    return _cp


def _is_cuda_oom(error):
    cp = _cp if _cp is not None else sys.modules.get('cupy')
    if cp is None:
        return False
    return (isinstance(error, cp.cuda.memory.OutOfMemoryError)
            or (isinstance(error, cp.cuda.runtime.CUDARuntimeError)
                and error.status == 2))


def _gpu_or_cpu(gpu_call, cpu_call):
    """Retry only allocation failures using the original host input/function."""
    try:
        return gpu_call()
    except Exception as error:
        if not _is_cuda_oom(error):
            raise
    # Leave the except suite before releasing cached blocks or calling SciPy:
    # its cleared exception/traceback no longer owns failed GPU temporaries.
    cp = _cp if _cp is not None else sys.modules.get('cupy')
    if cp is not None:
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception as error:
            # Context initialization can itself run out of memory. Other CUDA
            # errors still indicate a real failure and must not be hidden.
            if not _is_cuda_oom(error):
                raise
    global _oom_warning_pid
    pid = os.getpid()
    if _oom_warning_pid != pid:
        print('EAFD020: GPU allocation OOM; retrying this operation with original SciPy CPU.',
              file=sys.stderr, flush=True)
        _oom_warning_pid = pid
    return cpu_call()


def gaussian_filter(a, sigma, order=0, output=None, mode='reflect', cval=0.0,
                    truncate=4.0, *, radius=None, axes=None):
    if (not isinstance(a, np.ndarray) or a.ndim not in (2,3) or
            a.dtype not in (np.dtype('float32'), np.dtype('float64')) or
            not np.isscalar(order) or order != 0 or output is not None or
            mode not in ('constant','nearest') or cval != 0 or axes is not None or radius is not None):
        return CPU_GAUSSIAN(a,sigma,order,output,mode,cval,truncate,radius=radius,axes=axes)
    sigmas = [float(sigma)]*a.ndim if np.isscalar(sigma) else list(sigma)
    if (len(sigmas) != a.ndim or any(not np.isfinite(s) or s < 0 for s in sigmas)
            or (a.ndim==3 and (a.shape[2]>4 or sigmas[2]>1e-15))):
        return CPU_GAUSSIAN(a,sigma,order,output,mode,cval,truncate,radius=radius,axes=axes)
    return _gpu_or_cpu(
        lambda: _gaussian_filter_gpu(a, sigmas[:2], truncate, mode),
        lambda: CPU_GAUSSIAN(a,sigma,order,output,mode,cval,truncate,radius=radius,axes=axes))


def _gaussian_filter_gpu(a, sigmas, truncate, mode):
    cp = _device()
    return cp.asnumpy(_gaussian_filter_device(cp.asarray(np.ascontiguousarray(a)), sigmas, truncate, mode))


def _gaussian_filter_device(current, sigmas, truncate, mode):
    """Exact spatial filtering of an existing contiguous device array.

    Internal caller contract matches the validated host wrapper. Keeping the
    intermediate on-device permits fused pipelines without changing arithmetic.
    """
    cp = _device()
    if (not isinstance(current, cp.ndarray) or current.ndim not in (2, 3)
            or not current.flags.c_contiguous or current.dtype not in (np.float32, np.float64)
            or mode not in ('constant', 'nearest') or len(sigmas) != 2
            or any(not np.isfinite(s) or s < 0 for s in sigmas)
            or (current.ndim == 3 and current.shape[2] > 4)):
        raise ValueError('Unsupported internal device Gaussian signature')
    a = current
    key = a.dtype.str
    if key not in _kernels:
        typ = 'float' if a.dtype == np.float32 else 'double'
        source = r'''
        extern "C" __global__ void gauss(const TYPE* src, TYPE* dst,
               const double* weights, int h, int w, int channels, int radius, int axis, int nearest) {
            int i = blockDim.x * blockIdx.x + threadIdx.x;
            if (i >= h*w*channels) return;
            int spatial=i/channels;
            int y=spatial/w, x=spatial%w, ch=i%channels;
            double v = __dmul_rn((double)src[i], weights[radius]);
            for(int d=radius; d>0; --d) {
                int p=axis==0 ? y-d : x-d;
                int q=axis==0 ? y+d : x+d;
                int size=axis==0 ? h : w;
                if(nearest) {p=p<0?0:p; q=q>=size?size-1:q;}
                double left = p>=0 ? (double)src[(axis==0 ? p*w+x : y*w+p)*channels+ch] : 0.0;
                double right = q<size ? (double)src[(axis==0 ? q*w+x : y*w+q)*channels+ch] : 0.0;
                v = __dadd_rn(v, __dmul_rn(__dadd_rn(left,right), weights[radius-d]));
            }
            dst[i] = (TYPE)v;
        }
        '''.replace('TYPE',typ)
        _kernels[key] = cp.RawKernel(source,'gauss',options=('--fmad=false',))
    for axis,s in enumerate(sigmas):
        if s <= 1e-15:
            continue
        r = int(truncate*s+0.5)
        weights = cp.asarray(_gaussian_kernel1d(s,0,r)[::-1].copy())
        result = cp.empty_like(current)
        _kernels[key](((a.size+255)//256,),(256,),
            (current,result,weights,np.int32(a.shape[0]),np.int32(a.shape[1]),np.int32(a.shape[2] if a.ndim==3 else 1),
             np.int32(r),np.int32(axis),np.int32(mode=='nearest')))
        current = result
    return current


def install():
    if ndi.gaussian_filter not in (CPU_GAUSSIAN,gaussian_filter):
        raise RuntimeError('Unknown Gaussian backend already installed')
    for name,module in tuple(sys.modules.items()):
        if name.startswith(('eafd_synthesis.','eafd019_')) and module is not None:
            for key,value in tuple(vars(module).items()):
                if value is CPU_GAUSSIAN:setattr(module,key,gaussian_filter)
    ndi.gaussian_filter = gaussian_filter


def uninstall():
    for name,module in tuple(sys.modules.items()):
        if name.startswith(('eafd_synthesis.','eafd019_')) and module is not None:
            for key,value in tuple(vars(module).items()):
                if value is gaussian_filter:setattr(module,key,CPU_GAUSSIAN)
    ndi.gaussian_filter=CPU_GAUSSIAN
