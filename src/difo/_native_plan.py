"""Pack build arrays for the native kernel's static topology and entry programs."""

import numpy as np

from ._sparse_build import SparseBase


def winners(flat):
    """Indices of the entries that survive an indexed set, in their original order."""
    _, last = np.unique(flat[::-1], return_index=True)
    return np.sort(flat.size - 1 - last)


def _indices(values, size):
    values = np.asarray(values, dtype=np.int64)
    values = np.where(values < 0, values + size, values)
    if values.size and ((values < 0).any() or (values >= size).any()):
        raise ValueError(f"Invalid static index for dimension {size}")
    return values


def _entries(a, prefix, indices_key, values, extra):
    row, col = np.asarray(a[indices_key]).reshape(2, -1)
    width = values.shape[1]
    flat = (row % values.shape[0]) * width + col % width
    keep = winners(flat)
    if isinstance(values, SparseBase):
        positions, base = values.gather(np.concatenate((flat[keep], extra)))
    else:
        positions = np.unique(np.concatenate((np.flatnonzero(values.ravel()), flat[keep], extra)))
        base = values.ravel()[positions]
    slots = np.searchsorted(positions, flat[keep])
    sources, outputs = np.asarray(a[f"{prefix}_output_indices"]).reshape(2, -1)
    return positions, base, (sources[keep], outputs[keep], slots)


class Plan:
    def __init__(self, a):
        from .components import F0, H_PLANCK, UNIT_VACUUM

        cm = a["carrier_matrix"] if isinstance(a["carrier_matrix"], SparseBase) else np.asarray(a["carrier_matrix"])
        sm = a["signal_matrix"] if isinstance(a["signal_matrix"], SparseBase) else np.asarray(a["signal_matrix"])
        nm = a["noise_matrix"] if isinstance(a["noise_matrix"], SparseBase) else np.asarray(a["noise_matrix"])
        selections = np.asarray(a["noise_selection_vectors"])
        ccv = np.asarray(a["carrier_changing_values"]).T
        scv = np.asarray(a["signal_changing_values"]).T
        self.parameters = np.size(a["parameters"])
        self.nc, self.ns, self.nd = cm.shape[0], sm.shape[0], selections.shape[0]
        self.nc_rows, self.ns_rows = ccv.shape[0], scv.shape[0]
        self.noise_scale = UNIT_VACUUM * H_PLANCK * F0 * 0.25
        if cm.shape != (self.nc, self.nc + 1) or sm.shape != (self.ns, self.ns + 1) or nm.shape != (self.ns, self.ns):
            raise ValueError("Invalid augmented optical matrix dimensions")
        if selections.shape != (self.nd, 1, self.ns):
            raise ValueError("Invalid noise selection vector dimensions")
        self.cci = _indices(a["carrier_changing_parameter_indices"], self.parameters).ravel()
        self.sci = _indices(a["signal_changing_parameter_indices"], self.parameters).ravel()
        if ccv.shape[1] != self.cci.size or scv.shape[1] != self.sci.size:
            raise ValueError("Invalid optical sweep values")
        self.ccv, self.scv = ccv, scv

        rp, cp = np.asarray(a["signal_carrier_placing_indices"]).reshape(2, -1)
        placing = _indices(rp, self.ns) * (self.ns + 1) + _indices(cp, self.ns + 1)
        keep = winners(placing)
        pc = _indices(a["signal_carrier_indices"], self.nc).ravel()
        if placing.size != pc.size:
            raise ValueError("Mismatched signal carrier placements")
        empty = np.empty(0, dtype=np.int64)
        self.cpos, self.cbase, ce = _entries(a, "carrier", "carrier_matrix_indices", cm, empty)
        self.spos, self.sbase, se = _entries(a, "signal", "signal_matrix_indices", sm, placing[keep])
        self.npos, self.nbase, ne = _entries(a, "noise", "noise_system_matrix_indices", nm, empty)
        self.placements = np.column_stack((np.searchsorted(self.spos, placing[keep]), pc[keep]))

        self.selectors = selections.ravel()
        qrow, qdim, qcol = np.asarray(a["qhd_placing_indices"]).reshape(-1, 3).T
        if np.any(qdim != 0):
            raise ValueError("Invalid QHD sweep placement")
        phases = _indices(a["qhd_parameter_indices"], self.parameters).ravel()
        self.phases = np.column_stack((_indices(qrow, self.nd) * self.ns + _indices(qcol, self.ns), phases))
        self.programs = {}
        self.car = self._pack(a, "carrier", ce, self.cci)
        self.sig = self._pack(a, "signal", se, self.sci)
        self.noi = self._pack(a, "noise", ne, self.sci)

    def _pack(self, a, prefix, selected, changing):
        from ._components import COLD_FUNCTIONS
        from ._native_programs import compile_program

        matrix = np.asarray(a[f"{prefix}_function_input_indices"])
        width = matrix.shape[1]
        functions = np.asarray(a[f"{prefix}_function_indices"])
        sources, outputs, slots = selected
        if sources.size and ((sources < 0).any() or (sources >= len(functions)).any()):
            raise ValueError("Invalid component evaluation index")
        if outputs.size and ((outputs < 0).any() or (outputs >= 4).any()):
            raise ValueError("Invalid component output index")

        order = np.argsort(sources, kind="stable")
        sources, outputs, slots = sources[order], outputs[order], slots[order]
        entries, starts, counts = np.unique(sources, return_index=True, return_counts=True)
        inputs = _indices(matrix[entries], self.parameters)
        indices = np.clip(functions[entries], 0, len(COLD_FUNCTIONS) - 1)
        programs = np.empty(entries.size, np.int32)
        swept = np.zeros(entries.size, bool)
        for index in np.unique(indices):
            group = indices == index
            swept_slots = np.flatnonzero(np.isin(inputs[group], changing).all(axis=0))
            key = (int(index), width, tuple(swept_slots))
            code, output, used = compile_program(*key)
            if key not in self.programs:
                self.programs[key] = len(self.programs), code, output
            programs[group] = self.programs[key][0]
            if used and changing.size:
                swept[group] = np.isin(inputs[np.ix_(group, used)], changing).any(axis=1)
        evaluations = np.column_stack((programs, starts, counts, swept))
        return evaluations, inputs, np.column_stack((slots, outputs)), width
