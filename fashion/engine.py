"""Symmetric positive definite ridge solve, in-place for bounded peak memory."""

import sys, ctypes as ct
import numpy as np


def solve(K, Y):
    n = len(K)
    if (
        K.shape != (n, n)
        or K.dtype != np.float32
        or not K.flags.c_contiguous
        or not K.flags.writeable
        or not n
        or Y.ndim != 2
        or n != len(Y)
    ):
        raise ValueError(
            "expected writable C-contiguous float32 Gram and matching targets"
        )
    b = np.array(Y, dtype=np.float32, order="F", copy=True)
    if sys.platform == "darwin":
        lib = ct.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
        fn = getattr(lib, "sposv$NEWLAPACK$ILP64", None)
        if fn is not None:
            number = ct.c_int64
        else:
            number = ct.c_int
            fn = lib.sposv_
            if n >= 46340:
                raise RuntimeError("use Accelerate with ILP64 support")
        size = number(n)
        targets = number(b.shape[1])
        stat = number()
        fn.restype = None
        fn(
            ct.c_char_p(b"U"),
            ct.byref(size),
            ct.byref(targets),
            ct.c_void_p(K.ctypes.data),
            ct.byref(size),
            ct.c_void_p(b.ctypes.data),
            ct.byref(size),
            ct.byref(stat),
        )
        info = stat.value
    else:
        from scipy.linalg.lapack import sposv

        _, b, info = sposv(K.T, b, lower=0, overwrite_a=1, overwrite_b=1)
    if info != 0:
        raise RuntimeError(f"Cholesky failure {info}")
    if not np.isfinite(b).all():
        raise ValueError("nonfinite coefficients")
    return b
