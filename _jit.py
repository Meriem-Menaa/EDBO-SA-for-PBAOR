"""Thin wrapper around numba.njit.

`jit` compiles with numba (cached on disk, so worker processes of the experiment runner do not recompile).
Without numba the code still runs, but roughly 100x slower: use it only for debugging.
"""
from __future__ import annotations

try:
    from numba import njit as _njit

    HAVE_NUMBA = True

    def jit(func):
        return _njit(cache=True)(func)

except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

    def jit(func):
        return func
