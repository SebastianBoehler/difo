"""Native optical matrix assembly. Only component-sized blocks are dense."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SparseBase:
    shape: tuple[int, int]
    positions: np.ndarray
    values: np.ndarray

    def gather(self, updates):
        indices = np.union1d(self.positions, updates)
        base = np.zeros(len(indices), complex)
        base[np.searchsorted(indices, self.positions)] = self.values
        return indices, base


class Carrier:
    """Collect scalar connections and local optical blocks before copying to both sidebands."""

    def __init__(self, size):
        self.size = size
        self.entries = {(i, i): 1 for i in range(size)}

    def __setitem__(self, key, value):
        row, col = key
        if isinstance(row, slice):
            block = np.asarray(value)
            if block.shape != (row.stop - row.start, col.stop - col.start):
                raise ValueError("component matrix has unexpected dimensions")
            for (i, j), element in np.ndenumerate(block):
                self.entries[row.start + i, col.start + j] = element
        else:
            self.entries[row, col] = complex(np.asarray(value).item())

    def finish(self, signal_size):
        n = self.size
        ns = 2 * n + signal_size
        signal = {(i, i): 1 for i in range(2 * n, ns)}
        for (i, j), v in self.entries.items():
            if j < n:
                signal[i, j] = signal[n + i, n + j] = v
        return _pack(n, n + 1, self.entries), _pack(ns, ns + 1, signal), _pack(ns, ns, {})


def _pack(rows, cols, entries):
    positions, values = [], []
    for (i, j), value in entries.items():
        if not (0 <= i < rows and 0 <= j < cols):
            raise IndexError("optical matrix entry out of range")
        if value != 0:
            positions.append(i * cols + j)
            values.append(value)
    flat = np.asarray(positions, dtype=np.int64)
    data = np.asarray(values, dtype=complex)
    flat.setflags(write=False)
    data.setflags(write=False)
    return SparseBase((rows, cols), flat, data)
