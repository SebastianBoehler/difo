"""Bounded process caches for build plans and shared JAX functions."""

from collections import OrderedDict
from threading import Lock

import numpy as np


def frozen(values):
    """``values`` with every NumPy array made read-only, returned as a tuple.

    The plan caches key build arrays by identity and keep them alive. An in-place edit of a
    cached array would go unseen and return the old results; read-only, it raises (as a JAX
    array does). A copy is a new key."""
    values = tuple(values)
    for value in values:
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    return values


class LRU:
    def __init__(self, maxsize):
        self._entries = OrderedDict()
        self._lock = Lock()
        self._maxsize = maxsize

    def get(self, key):
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def __setitem__(self, key, value):
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            if len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)

    def __len__(self):
        with self._lock:
            return len(self._entries)

    def clear(self):
        with self._lock:
            self._entries.clear()
