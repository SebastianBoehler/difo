"""Opt-in physics corrections: build a setup so that it agrees with Finesse 3.

differometor's builder departs from Finesse, the code its components are modelled on, in
three places.  ``physics="finesse"`` (``configure(physics="finesse")`` or the ``physics`` argument of
``run_build_step``) corrects them in the built arrays, so every engine -- differometor's own
``simulate``, the JAX engine, the host route, the native kernel -- solves the corrected model
without a change.  The default, ``physics="upstream"``, builds exactly what differometor builds.

1. **Sideband frequencies.**  differometor evaluates a surface (mirror, beamsplitter) and the
   displacement-to-field coupling of a suspended optic at ``+f`` for both sidebands and
   conjugates the lower one; Finesse evaluates the lower sideband at ``-f``.  The two differ in
   the tuning phase, ``2 * tuning * f / f0`` per reflection: 1e-10 on a matrix entry, but it is
   the leading term of everything that cancels between the sidebands.  Measured against
   Finesse: laser amplitude noise at the aLIGO dark port 3e-4 at 5 kHz, laser frequency noise
   5e-6, laser amplitude noise in Voyager's balanced homodyne readout 8e-2; strain transfer
   functions and quantum noise of the stock setups move by less than 1e-9.  The
   displacement-to-field coupling also takes the reflection at the sideband frequency where
   Finesse takes the carrier's (the frequency shift happens at the mirror); that is another
   ``2 n cos(angle) * tuning * f / f0`` on those entries.
2. **The back surface of a beamsplitter between two refractive indices.**  differometor's
   ``reflectivity_right`` applies Snell's law with the two indices exchanged, so the
   reflection phase on the right/bottom side, ``2 * tuning * n_right * cos(beta)``, uses the
   wrong angle whenever the two sides differ, the beamsplitter is tilted and tuned.  Fields
   and noise are off by 5-15 % in the probe setup; none of the stock setups (all indices 1)
   is affected.
3. **Vacuum at every open port.**  differometor injects vacuum fluctuations at the unconnected
   ports of mirrors and beamsplitters only; a ``directional_beamsplitter`` or a ``nothing``
   with an unconnected port gets none, so the vacuum that enters there is missing from the
   quantum noise of every readout it reaches.

The corrections are array edits: a few extra parameters holding multiples of ``f`` (swept with
``f``), one extra function row per surface and per optomechanical coupling for the lower
sideband, and one noise source per open port.  ``docs/accuracy.md`` has the measurements.
"""

from __future__ import annotations

import copy

import numpy as np

MODES = ("upstream", "finesse")
_OPEN_PORT_COMPONENTS = ("directional_beamsplitter", "nothing")


def _layout(setup):
    """Names and indices of the builder for ``setup`` (a NumPy build of a copy)."""
    from . import dropin

    builder = dropin.numpy_builder()
    with dropin.numpy_components():
        instructions, matrices, metadata = builder.build(copy.deepcopy(setup))
    return builder, instructions[4], dict(metadata[4]), int(np.shape(matrices[1])[0])


def open_ports(setup) -> list:
    """``(node, port)`` of the unconnected ports that differometor leaves without vacuum."""
    from differometor.build import PORT_DICTS

    used = set()
    for source, target, data in setup.edges(data=True):
        used.add((source, data.get("source_port", "right")))
        used.add((target, data.get("target_port", "left")))
    for _, data in setup.nodes(data=True):
        if data["component"] in ("laser", "squeezer") and "target" in data:
            used.add((data["target"], data.get("port", "left")))
    return [
        (name, port)
        for name, data in setup.nodes(data=True)
        if data["component"] in _OPEN_PORT_COMPONENTS
        for port in PORT_DICTS[data["component"]]
        if (name, port) not in used
    ]


def finesse_arrays(setup, arrays: dict) -> dict:
    """The ``simulate`` arrays of ``setup`` with Finesse's physics (see the module docstring).

    ``arrays`` is the result of ``run_build_step`` for the same setup, pairs and values; a new
    dict is returned and ``arrays`` is left alone."""
    from differometor import components as C

    from . import _lazy

    builder, names, port_to_index, n = _layout(setup)
    a = {key: (None if value is None else _to_numpy(value)) for key, value in arrays.items()}
    functions = C.FUNCTIONS
    varying = set(a["indices_to_link"].tolist()) | set(a["carrier_changing_parameter_indices"].tolist())
    varying |= set(a["signal_changing_parameter_indices"].tolist())
    varying |= set(a["optimized_parameter_indices"].tolist())
    varying -= {0}  # the builder's placeholder index

    def constant(*indices):
        return not any(int(i) in varying for i in indices)

    # ---- 0. the back surface of a beamsplitter between two refractive indices ---------------
    _back_surfaces(a, names, port_to_index, C, constant)

    # ---- 1. sideband frequencies ---------------------------------------------------------
    frequency_nodes = [name for name, data in setup.nodes(data=True) if data["component"] == "frequency"]
    if frequency_nodes:
        f_index = names.index(f"{frequency_nodes[-1]}_frequency")  # the builder keeps the last one
        if f_index in a["optimized_parameter_indices"].tolist() and f_index != 0:
            raise NotImplementedError("physics='finesse' does not support an optimized signal frequency")
        surface = functions.index(C.surface)
        left = functions.index(C.corrected_optomechanical_phase_left)
        right = functions.index(C.corrected_optomechanical_phase_right)
        inputs = a["signal_function_input_indices"].copy()
        kinds = a["signal_function_indices"]
        out_rows, out_cols = (v.copy() for v in a["signal_output_indices"])
        mat_rows, mat_cols = a["signal_matrix_indices"]
        lower_row = (mat_rows >= n) & (mat_rows < 2 * n)
        lower_optical = lower_row & (mat_cols >= n) & (mat_cols < 2 * n)
        lower_mechanical = lower_row & (mat_cols >= 2 * n)
        base = a["parameters"]

        def reflection_scale(row, kind):
            """``1 + 2 n cos(angle)`` of the reflection in an optomechanical coupling, or None
            when its refractive indices or angle are not constants of the build."""
            slot = inputs[row]
            if kind == left:
                if not constant(slot[4], slot[5]):
                    return None
                index, alpha = base[0, slot[4]].real, np.radians(base[0, slot[5]].real)
                return 1 + 2 * index * np.cos(alpha)
            if not constant(slot[4], slot[5], slot[6]):
                return None
            index_left, index_right = base[0, slot[4]].real, base[0, slot[5]].real
            alpha = np.radians(base[0, slot[6]].real)
            return 1 + 2 * index_right * np.cos(np.arcsin(index_right / index_left * np.sin(alpha)))

        factors = {}  # multiple of f -> index of the parameter that holds it

        def parameter(factor):
            return factors.setdefault(float(factor), base.shape[1] + len(factors))

        new_inputs, new_kinds = [], []

        def lower_copy(row, slot, factor, placed):
            replacement = inputs[row].copy()
            replacement[slot] = parameter(factor)
            out_rows[placed] = len(kinds) + len(new_kinds)
            new_inputs.append(replacement)
            new_kinds.append(kinds[row])

        for row, kind in enumerate(kinds.tolist()):
            mine = out_rows == row
            if kind == surface and inputs.shape[1] > 3 and inputs[row, 3] == f_index:
                # a surface: the lower sideband at -f
                if (mine & lower_optical).any():
                    lower_copy(row, 3, -1.0, mine & lower_optical)
            elif kind in (left, right) and inputs[row, 0] == f_index:
                # displacement -> field: the carrier's reflection, and the sideband's tuning phase
                # tuning * (+-f) / f0.  differometor's function applies the reflection at the
                # frequency it is given, 2 n cos(angle) tuning f / f0 more, so it gets f / scale.
                scale = reflection_scale(row, kind)
                placed = mine & lower_mechanical
                if placed.any():
                    lower_copy(row, 0, -1.0 if scale is None else -1.0 / scale, placed)
                if scale is not None:
                    inputs[row, 0] = parameter(1.0 / scale)
        if factors:
            order = sorted(factors, key=factors.get)
            multiples = np.array(order)
            a["parameters"] = np.concatenate([base, base[:, f_index : f_index + 1] * multiples[None, :]], axis=1)
            a["signal_function_input_indices"] = np.concatenate(
                [inputs, np.array(new_inputs, inputs.dtype).reshape(-1, inputs.shape[1])]
            )
            a["signal_function_indices"] = np.concatenate([kinds, np.array(new_kinds, kinds.dtype)])
            a["signal_output_indices"] = np.stack([out_rows, out_cols])
            swept = a["signal_changing_parameter_indices"]
            where = np.nonzero(swept == f_index)[0]
            if len(where):
                added = np.array([factors[m] for m in order], swept.dtype)
                a["signal_changing_parameter_indices"] = np.concatenate([swept, added])
                values = a["signal_changing_values"]
                a["signal_changing_values"] = np.concatenate([values, values[where[-1]][None, :] * multiples[:, None]])

    # ---- 3. vacuum at the open ports differometor skips -----------------------------------
    ports = [port_to_index[f"{name}.{port}.in"] for name, port in open_ports(setup)]
    if ports:
        inputs = a["noise_function_input_indices"]
        kinds = a["noise_function_indices"]
        out_rows, out_cols = a["noise_output_indices"]
        mat_rows, mat_cols = a["noise_system_matrix_indices"]
        vacuum = functions.index(C.vacuum_quantum_noise)
        rows = len(kinds) + np.arange(len(ports))
        index = np.array(ports)
        a["noise_function_input_indices"] = np.concatenate(
            [inputs, np.zeros((len(ports), inputs.shape[1]), inputs.dtype)]
        )
        a["noise_function_indices"] = np.concatenate([kinds, np.full(len(ports), vacuum, kinds.dtype)])
        a["noise_output_indices"] = np.stack(
            [np.concatenate([out_rows, rows, rows]), np.concatenate([out_cols, np.zeros(2 * len(ports), int)])]
        ).astype(a["noise_output_indices"].dtype)
        a["noise_system_matrix_indices"] = np.stack(
            [np.concatenate([mat_rows, index, index + n]), np.concatenate([mat_cols, index, index + n])]
        ).astype(a["noise_system_matrix_indices"].dtype)

    return {key: (None if value is None else _lazy.as_arrays(value)) for key, value in a.items()}


def _back_surfaces(a, names, port_to_index, C, constant):
    """Reflection at the back (right/bottom) of a beamsplitter whose two sides have different
    refractive indices: differometor's ``reflectivity_right`` applies Snell's law with the two
    indices exchanged.  The correct phase, ``2 tuning n_right cos(beta)`` with ``n_left
    sin(alpha) = n_right sin(beta)``, is what the same function returns for equal indices
    ``n_right`` at the angle ``beta``; ``beta`` becomes a parameter of the build."""
    import warnings

    surface = C.FUNCTIONS.index(C.surface)
    right = C.FUNCTIONS.index(C.corrected_optomechanical_phase_right)
    inputs = a["signal_function_input_indices"]
    if inputs.shape[1] < 7:
        return
    found = {}  # alpha index -> (n_left index, n_right index, beta in degrees, row of the surface)
    for row in np.nonzero(a["signal_function_indices"] == surface)[0]:
        loss, _, _, _, n_left, n_right, alpha = (int(i) for i in inputs[row])
        values = a["parameters"][0]
        sine = values[n_left].real / values[n_right].real * np.sin(np.radians(values[alpha].real))
        if values[n_left] == values[n_right] or sine == 0 or alpha in found:
            continue
        name = names[alpha].rsplit("_", 1)[0]
        if not constant(n_left, n_right, alpha) or abs(sine) >= 1:
            warnings.warn(
                f"physics='finesse': the back surface of {name!r} is not corrected (its angle or refractive "
                "indices vary, or the beam is totally reflected)",
                stacklevel=4,
            )
            continue
        found[alpha] = (n_left, n_right, float(np.degrees(np.arcsin(sine))), int(row), name)
    if not found:
        return
    first = a["parameters"].shape[1]
    betas = {alpha: first + k for k, alpha in enumerate(found)}
    a["parameters"] = np.concatenate(
        [a["parameters"], np.array([[found[alpha][2] for alpha in found]], a["parameters"].dtype)], axis=1
    )

    def substitute(row_inputs):
        alpha = int(row_inputs[6])
        out = row_inputs.copy()
        out[4] = out[5] = found[alpha][1]
        out[6] = betas[alpha]
        return out

    for prefix, key in (("signal", "signal_matrix_indices"), ("carrier", "carrier_matrix_indices")):
        inputs = a[f"{prefix}_function_input_indices"].copy()
        kinds = a[f"{prefix}_function_indices"]
        if inputs.shape[1] < 7:
            continue
        out_rows, out_cols = (v.copy() for v in a[f"{prefix}_output_indices"])
        new_inputs, new_kinds = [], []
        for row, kind in enumerate(kinds.tolist()):
            if int(inputs[row, 6]) not in found:
                continue
            if kind == surface:
                placed = (out_rows == row) & (out_cols == 2)  # output 2 is the back reflection
                if placed.any():
                    out_rows[placed] = len(kinds) + len(new_kinds)
                    new_inputs.append(substitute(inputs[row]))
                    new_kinds.append(kind)
            elif kind == right and prefix == "signal":
                inputs[row] = substitute(inputs[row])
        a[f"{prefix}_function_input_indices"] = np.concatenate(
            [inputs, np.array(new_inputs, inputs.dtype).reshape(-1, inputs.shape[1])]
        )
        a[f"{prefix}_function_indices"] = np.concatenate([kinds, np.array(new_kinds, kinds.dtype)])
        a[f"{prefix}_output_indices"] = np.stack([out_rows, out_cols])

    # The carrier matrix holds the build-time value wherever no carrier function row writes.
    values = a["parameters"][0]
    carrier = a["carrier_matrix"].copy()
    for alpha, (_, n_right, beta, row, name) in found.items():
        loss, reflectivity, tuning = (values[int(i)].real for i in a["signal_function_input_indices"][row][:3])
        phase = 2 * np.radians(tuning) * values[n_right].real * (1 + values[0].real / C.F0) * np.cos(np.radians(beta))
        entry = -np.sqrt((1 - loss) * reflectivity) * np.exp(-1j * phase)
        base = port_to_index[f"{name}.left.in"]
        carrier[base + 5, base + 6] = carrier[base + 7, base + 4] = entry
    a["carrier_matrix"] = carrier


def _to_numpy(value):
    if isinstance(value, tuple):
        return tuple(np.asarray(v) for v in value)
    return np.asarray(value)


def differences(setup) -> dict:
    """What ``physics="finesse"`` changes for ``setup``: the open ports that gain vacuum and
    the number of surfaces and optomechanical couplings whose lower sideband moves to -f."""
    from differometor import components as C

    from . import dropin

    arrays, *_ = dropin.run_build_step(copy.deepcopy(setup), physics="upstream")
    corrected = finesse_arrays(setup, arrays)
    added = np.asarray(corrected["signal_function_indices"])[len(np.asarray(arrays["signal_function_indices"])) :]
    surface = C.FUNCTIONS.index(C.surface)
    return dict(
        open_ports=open_ports(setup),
        lower_sideband_surfaces=int(np.count_nonzero(added == surface)),
        lower_sideband_optomechanical_couplings=int(np.count_nonzero(added != surface)),
    )
