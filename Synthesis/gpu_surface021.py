"""Exact low-field pointwise CUDA path; CPU quantiles, exp and source ties.

No approximate statistics or altered material policy. Enabled only while the
approved Gaussian CUDA backend is installed. A CPU audit automatically bypasses
this module, and CUDA allocation failure retries the supplied pure CPU helper.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
import gpu_gaussian020 as gaussian

_KERNELS = {}


def _kernels(cp):
    if not _KERNELS:
        source = r'''
        extern "C" __global__ void weighted_clip(const unsigned char* rgb,
                const bool* support, const double* lower, const double* upper,
                double* weighted, int pixels) {
            int i=blockIdx.x*blockDim.x+threadIdx.x;
            if(i>=pixels*3)return;
            int p=i/3, ch=i%3;
            double value=(double)rgb[i];
            weighted[i]=support[p] ? fmin(fmax(value,lower[ch]),upper[ch]) : 0.0;
        }
        extern "C" __global__ void exact_low(const double* numerator,
                const float* mass, const int* nearest, const float* confidence,
                const double* median, float* output, int h, int w) {
            int i=blockIdx.x*blockDim.x+threadIdx.x;
            int pixels=h*w;
            if(i>=pixels*3)return;
            int p=i/3, ch=i%3;
            int src=nearest[p]*w+nearest[pixels+p];
            // NumPy maximum(float32 mass, Python1e-6) has float32 dtype.
            float denominator=fmaxf(mass[src],(float)1e-6);
            double normalized=__ddiv_rn(numerator[src*3+ch],(double)denominator);
            double residual=__dsub_rn(normalized,median[ch]);
            double scaled=__dmul_rn(residual,(double)confidence[p]);
            output[i]=(float)__dadd_rn(median[ch],scaled);
        }
        '''
        _KERNELS['weighted'] = cp.RawKernel(source,'weighted_clip',options=('--fmad=false',))
        _KERNELS['low'] = cp.RawKernel(source,'exact_low',options=('--fmad=false',))
    return _KERNELS


def _filter_device(cp, array, sigmas):
    helper = getattr(gaussian, '_gaussian_filter_device', None)
    if helper is not None:
        return helper(array, sigmas[:2], 4.0, 'nearest')
    # Conservative compatibility bridge until the Gaussian module exposes its
    # already exact kernel on device arrays. Never substitute CuPy Gaussian.
    host = cp.asnumpy(array)
    return cp.asarray(gaussian.gaussian_filter(host, sigmas, mode='nearest'))


def _gpu_low(rgb, support, sigma):
    values = rgb[support].astype(np.float32)
    q02, median, q98 = np.percentile(values,[2,50,98],axis=0)
    del values
    cp = gaussian._device()
    kernels = _kernels(cp)
    h,w=support.shape; pixels=h*w; grid=((rgb.size+255)//256,)
    g_rgb=cp.asarray(np.ascontiguousarray(rgb))
    g_support=cp.asarray(np.ascontiguousarray(support))
    weighted=cp.empty(rgb.shape,cp.float64)
    kernels['weighted'](grid,(256,),
        (g_rgb,g_support,cp.asarray(q02),cp.asarray(q98),weighted,np.int32(pixels)))
    mass=_filter_device(cp,g_support.astype(cp.float32),[float(sigma),float(sigma)])
    numerator=_filter_device(cp,weighted,[float(sigma),float(sigma),0.0])
    del weighted,g_rgb,g_support
    mass_host=cp.asnumpy(mass)
    trusted=mass_host >= .20
    if not np.any(trusted):
        return np.broadcast_to(median,rgb.shape).astype(np.float32).copy(), {
            'method':'global_clean_median_no_local_mass','trusted_fraction':0.,
            'global_fallback_fraction':1.,'winsor_percentiles':[2,98],
            'minimum_clean_gaussian_mass':.20,'distance_decay_sigma_multiplier':6.}
    # The installed exact EDT keeps the original SciPy nearest feature indices;
    # its distance arithmetic is independently bit-tested. CPU-only fallback is
    # supplied by the caller. NumPy exp and final float32 cast stay on CPU.
    distance,indices=ndi.distance_transform_edt(~trusted,return_indices=True)
    confidence=np.exp(-distance/(6.*sigma)).astype(np.float32)
    del distance,mass_host
    result=cp.empty(rgb.shape,cp.float32)
    kernels['low'](grid,(256,),
        (numerator,mass,cp.asarray(np.ascontiguousarray(indices)),
         cp.asarray(confidence),cp.asarray(median),result,np.int32(h),np.int32(w)))
    output=cp.asnumpy(result)
    return output, {
        'method':'clean_only_winsorized_normalized_Gaussian_then_smooth_field_extension',
        'trusted_fraction':float(np.mean(trusted)),
        'global_fallback_fraction':float(np.mean(confidence<.1)),
        'winsor_percentiles':[2,98],'minimum_clean_gaussian_mass':.20,
        'distance_decay_sigma_multiplier':6.,
        'low_evidence_policy':'smooth clean baseline tends to global clean RGB median with distance'}


def clean_low_field(rgb, support, sigma, *, cpu_fallback):
    """Return exact low field/statistics, or unchanged CPU algorithm on OOM."""
    if (not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=3
            or rgb.shape[2]!=3 or not isinstance(support,np.ndarray)
            or support.dtype!=np.bool_ or support.shape!=rgb.shape[:2]
            or not np.isscalar(sigma) or not np.isfinite(sigma) or sigma<=0
            or not support.any()):
        return cpu_fallback()
    return gaussian._gpu_or_cpu(lambda:_gpu_low(rgb,support,float(sigma)),cpu_fallback)
