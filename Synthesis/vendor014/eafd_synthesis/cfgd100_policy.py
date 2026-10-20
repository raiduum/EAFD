"""Explicit geometry-only retry eligibility for authorized CFGD100."""
import re


class GeometryExhausted(RuntimeError):
    pass


def retryable_geometry(exc):
    from .placement import PlacementError
    from .d_boundary_fill import DBoundaryFillError
    from .gap_fill import NearestSurfaceFillError
    text = str(exc)
    if isinstance(exc, GeometryExhausted):
        return True
    if isinstance(exc, PlacementError):
        return bool(re.match(r'^[CFGD] donor .+ cannot fit without clipping or overlap;', text)) or text.startswith(
            'D fine and bounded legacy searches found no nonclipping component-preserving candidate:') or text == (
            'Insufficient clean surface context; factor pixels are never a statistics fallback')
    if isinstance(exc, DBoundaryFillError):
        return text in {
            'D extension would overwrite C/F/G or leave the circle',
            'dense D extension would overwrite C/F/G or leave the circle',
            'different D owners claim the same outward tail pixel',
            'digital and dense fields assign different D owners to a new pixel',
            'same-owner pure D has no3x3 texture patch; refusing pixel streak fill',
            'nonempty D has no supported raster ray; cannot certify boundary completion',
            'D digital+dense closure did not reach zero gaps within16 iterations'} or text.startswith(
            'D boundary completion exceeds explicit caps:')
    if isinstance(exc, NearestSurfaceFillError):
        return text == 'no immutable fully valid33/17 source patch'
    if type(exc) is ValueError:
        return text in {'No whole safe5px patch for original D owner',
                       'Terminal D texture refresh remains unresolved'}
    return False
