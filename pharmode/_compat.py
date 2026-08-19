"""
Compatibility helpers
=====================
Small shims that let PharmODE run on both NumPy 1.x and 2.x.

`np.trapz` was deprecated in NumPy 2.0 and replaced by `np.trapezoid`.
`trapezoid()` below resolves to whichever is available at import time.
"""

import numpy as _np

__all__ = ["trapezoid"]

if hasattr(_np, "trapezoid"):          # NumPy >= 2.0
    trapezoid = _np.trapezoid
else:                                   # NumPy 1.x
    trapezoid = _np.trapz
