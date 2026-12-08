"""Reuse a pure array computation whose complete arguments repeat.

A checked edit can redraw from the clean input several times (a stock-face retry restarts the
whole private stage) and measures the same pixels each time. `arrays` keys a pure function's
result on a digest of all of its arguments, array contents included, so a hit returns exactly
what a fresh call would. Each caller receives its own copy of a writable result.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from functools import wraps
from threading import Lock

import numpy as np

_MISS = object()


class _Unkeyed(TypeError):
    pass


def _feed(digest, value) -> None:
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise _Unkeyed("object array")
        a = np.ascontiguousarray(value)
        digest.update(b"A" + repr((a.shape, a.dtype.str)).encode())
        digest.update(a.view(np.uint8).reshape(-1) if a.size else b"")
    elif isinstance(value, np.generic):
        digest.update(b"G" + repr((value.dtype.str, value.item())).encode())
    elif isinstance(value, (tuple, list)):
        digest.update(b"T(" if isinstance(value, tuple) else b"L(")
        for item in value:
            _feed(digest, item)
        digest.update(b")")
    elif value is None or isinstance(value, (bool, int, float, str, bytes)):
        digest.update(b"V" + repr((type(value).__name__, value)).encode())
    else:
        raise _Unkeyed(type(value).__name__)


def _private(value):
    if isinstance(value, np.ndarray):
        # A read-only result (a broadcast view) cannot be changed through any reference.
        return value.copy() if value.flags.writeable else value
    if value is None:
        return None
    raise _Unkeyed(type(value).__name__)


def arrays(maxsize: int):
    """Memoise a pure function of arrays and plain values that returns an array or None."""
    def decorate(fn):
        cache: OrderedDict[bytes, object] = OrderedDict()
        lock = Lock()

        @wraps(fn)
        def run(*args, **kwargs):
            digest = hashlib.blake2b(digest_size=20)
            try:
                _feed(digest, args)
                _feed(digest, tuple(sorted(kwargs.items())))
            except _Unkeyed:
                return fn(*args, **kwargs)
            key = digest.digest()
            with lock:
                kept = cache.get(key, _MISS)
                if kept is not _MISS:
                    cache.move_to_end(key)
            if kept is not _MISS:
                return _private(kept)
            result = fn(*args, **kwargs)
            try:
                kept = _private(result)
            except _Unkeyed:
                return result
            with lock:
                cache[key] = kept
                cache.move_to_end(key)
                while len(cache) > maxsize:
                    cache.popitem(last=False)
            return result

        run.cache_clear = cache.clear
        return run
    return decorate
