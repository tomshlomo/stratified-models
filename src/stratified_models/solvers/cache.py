"""An explicitly shared, byte-bounded least-recently-used solver cache."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Hashable
from threading import RLock

import numpy as np

from stratified_models.solvers.types import CacheStatistics


def _size(value: object) -> int:
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            msg = "Cache payload arrays cannot contain object references."
            raise TypeError(msg)
        return value.nbytes
    if isinstance(value, (tuple, list)):
        return sum(_size(item) for item in value)
    if isinstance(value, np.number):
        return value.nbytes
    if isinstance(value, (bool, np.bool_)):
        return 1
    if isinstance(value, int):
        return max(8, (value.bit_length() + 8) // 8)
    if isinstance(value, float):
        return 8
    if isinstance(value, complex):
        return 16
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, bytes):
        return len(value)
    msg = "Cache payloads must contain numerical arrays, scalar values, strings, bytes, or tuples/lists of these."
    raise TypeError(msg)


def _freeze(value: object) -> object:
    if isinstance(value, np.ndarray):
        array = np.array(value, copy=True)
        return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, np.number):
        return value.dtype.type(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, complex):
        return complex(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, bytes):
        return bytes(value)
    msg = "Unsupported cache payload."
    raise TypeError(msg)


class SolverCache:
    """Caches numerical operators by exact, caller-supplied dependency keys.

    A cache does not own warm starts. Its byte budget counts stored array/scalar
    payloads and encoded string/byte metadata; Python key/container overhead is
    not included. Calls are thread-safe,
    but two concurrent cache misses may independently compute the same factor.
    """

    def __init__(self, *, max_bytes: int = 256 * 1024 * 1024) -> None:
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes < 0
        ):
            msg = "max_bytes must be a nonnegative integer."
            raise ValueError(msg)
        self._max_bytes = max_bytes
        self._entries: OrderedDict[Hashable, tuple[object, int]] = OrderedDict()
        self._bytes = 0
        self._hits = 0
        self._misses = 0
        self._factorizations = 0
        self._evictions = 0
        self._lock = RLock()

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    def get(self, key: Hashable) -> object | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            self._hits += 1
            self._entries.move_to_end(key)
            return entry[0]

    def put(self, key: Hashable, value: object, *, nbytes: int | None = None) -> bool:
        """Store owned immutable values, with an optional conservative size estimate.

        ``nbytes`` may include extra working/storage costs but cannot underreport
        the measured payload. Unsupported mutable objects are rejected even when
        a size is supplied.
        """
        measured_size = _size(value)
        size = measured_size if nbytes is None else nbytes
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            msg = "nbytes must be a nonnegative integer."
            raise ValueError(msg)
        if size < measured_size:
            msg = "nbytes cannot be smaller than the measured cache payload."
            raise ValueError(msg)
        with self._lock:
            if size > self._max_bytes or self._max_bytes == 0:
                return False
            owned = _freeze(value)
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._bytes -= previous[1]
            while self._entries and self._bytes + size > self._max_bytes:
                _, (_, evicted_size) = self._entries.popitem(last=False)
                self._bytes -= evicted_size
                self._evictions += 1
            self._entries[key] = (owned, size)
            self._bytes += size
            return True

    def record_factorization(self) -> None:
        with self._lock:
            self._factorizations += 1

    def snapshot(self) -> CacheStatistics:
        with self._lock:
            return CacheStatistics(
                hits=self._hits,
                misses=self._misses,
                factorizations=self._factorizations,
                bytes_used=self._bytes,
                entries=len(self._entries),
                evictions=self._evictions,
            )
