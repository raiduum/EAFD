"""Keep SciPy nearest-source tie rules; offload only exact distance arithmetic."""
import sys
import numpy as np
from scipy import ndimage as ndi
from gpu_gaussian020 import _device, _gpu_or_cpu

CPU_EDT = ndi.distance_transform_edt
_kernel = None


def distance_transform_edt(input, sampling=None, return_distances=True,
                           return_indices=False, distances=None, indices=None):
    if (not isinstance(input,np.ndarray) or input.ndim!=2 or input.dtype!=np.bool_ or sampling is not None or
            not return_distances or distances is not None or indices is not None or
            min(input.shape)<64 or input.size>16_777_216):
        return CPU_EDT(input,sampling,return_distances,return_indices,distances,indices)
    return _gpu_or_cpu(
        lambda: _distance_transform_edt_gpu(input, return_indices),
        lambda: CPU_EDT(input,sampling,return_distances,return_indices,distances,indices))


def _distance_transform_edt_gpu(input, return_indices):
    cp=_device()
    # Equal-distance ties cannot change the distance. Keep feature indices on
    # SciPy, but use exact float64 PBA distances when indices are not requested.
    # SciPy's special no-background behavior is retained by the fallback.
    if not return_indices and input.size and not np.all(input):
        from cupyx.scipy.ndimage import distance_transform_edt as cuda_edt
        return cp.asnumpy(cuda_edt(cp.asarray(input),float64_distances=True))
    # This is the identical C feature transform, including equal-distance ties.
    ft=CPU_EDT(input,return_distances=False,return_indices=True)
    global _kernel
    if _kernel is None:
        _kernel=cp.RawKernel(r'''
        extern "C" __global__ void exact_dist(const int* ft, double* out,int h,int w) {
            int i=blockIdx.x*blockDim.x+threadIdx.x;
            if(i>=h*w)return;
            double dy=(double)(ft[i]-i/w);
            double dx=(double)(ft[h*w+i]-i%w);
            out[i]=__dsqrt_rn(__dadd_rn(__dmul_rn(dy,dy),__dmul_rn(dx,dx)));
        }
        ''','exact_dist',options=('--fmad=false',))
    gf=cp.asarray(ft);gd=cp.empty(input.shape,cp.float64)
    _kernel(((input.size+255)//256,),(256,),
            (gf,gd,np.int32(input.shape[0]),np.int32(input.shape[1])))
    d=cp.asnumpy(gd)
    return (d,ft) if return_indices else d


def install():
    if ndi.distance_transform_edt not in (CPU_EDT,distance_transform_edt):
        raise RuntimeError('Unknown distance transform already installed')
    # Bind aliases imported before worker_init as well as module-style calls.
    for name,module in tuple(sys.modules.items()):
        if name.startswith(('eafd_synthesis.','eafd019_')) and module is not None:
            for key,value in tuple(vars(module).items()):
                if value is CPU_EDT:setattr(module,key,distance_transform_edt)
    ndi.distance_transform_edt=distance_transform_edt


def uninstall():
    for name,module in tuple(sys.modules.items()):
        if name.startswith(('eafd_synthesis.','eafd019_')) and module is not None:
            for key,value in tuple(vars(module).items()):
                if value is distance_transform_edt:setattr(module,key,CPU_EDT)
    ndi.distance_transform_edt=CPU_EDT
