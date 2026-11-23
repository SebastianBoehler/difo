"""Bounded process caches for build plans and shared JAX functions."""

from collections import OrderedDict
from threading import Lock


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
