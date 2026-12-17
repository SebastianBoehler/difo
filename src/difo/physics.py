"""The model: where the builder corrects differometor 0.0.5 to agree with Finesse 3.

The setups, the component functions and the builder come from differometor 0.0.5, whose
components are modelled on Finesse 3. differometor departs from Finesse in three places; this
package builds Finesse's model. ``docs/accuracy.md`` has the measurements.

1. **Sideband frequencies.**  differometor evaluates a surface (mirror, beamsplitter) and the
   displacement-to-field coupling of a suspended optic at ``+f`` for both sidebands and
   conjugates the lower one; Finesse evaluates the lower sideband at ``-f``.  The two differ in
   the tuning phase, ``2 * tuning * f / f0`` per reflection: 1e-10 on a matrix entry, but it is
   the leading term of everything that cancels between the sidebands (laser amplitude noise at
   the aLIGO dark port 3e-4 at 5 kHz, laser frequency noise 5e-6, laser amplitude noise in
   Voyager's balanced homodyne readout 8e-2).  The displacement-to-field coupling also takes
   the reflection at the sideband frequency where Finesse takes the carrier's (the frequency
   shift happens at the mirror); that is another ``2 n cos(angle) * tuning * f / f0`` on those
   entries.
2. **The back surface of a beamsplitter between two refractive indices.**  differometor's
   ``reflectivity_right`` applies Snell's law with the two indices exchanged, so the reflection
   phase on the right/bottom side uses the wrong angle whenever the two sides differ and the
   beamsplitter is tilted and tuned (fields and noise off by 5-15 % in a probe setup).  This
   one is corrected in ``components.reflectivity_right`` itself.
3. **Vacuum at every open port.**  differometor injects vacuum fluctuations at the unconnected
   ports of mirrors and beamsplitters only; a ``directional_beamsplitter`` or a ``nothing``
   with an unconnected port gets none, so the vacuum that enters there is missing from the
   quantum noise of every readout it reaches.

``corrected`` applies 1. and 3. to the arrays of the builder: a few extra parameters holding
multiples of ``f`` (swept with ``f``, and linked to it when ``f`` is optimized), one extra
function row per surface and per optomechanical coupling for the lower sideband, and one noise
source per open port.  The arrays keep their names and layout, so every engine solves them
unchanged.

The carrier's reflection in a displacement-to-field coupling is expressed through the
frequency the coupling is evaluated at, ``f / (1 + 2 n cos(angle))``, with the refractive index
and the incidence angle the setup is built with.  If an optimizer or a sweep moves those two
away from the built values, that entry is off by ``2 * tuning * f / f0`` times the change of
``n cos(angle)`` (below 6e-11 for a change of order one).
"""

from __future__ import annotations

import copy

import numpy as np

_OPEN_PORT_COMPONENTS = ("directional_beamsplitter", "nothing")
_LINKS = {}  # factor -> the linking function v -> factor * v


class ModelWarning(UserWarning):
    """The corrections of this module could not be applied to a build."""


def _layout(setup):
    """Parameter names and port indices of the builder for ``setup`` (a NumPy build of a copy)."""
    from . import dropin

    builder = dropin.numpy_builder()
    with dropin.numpy_components():
        instructions, _, metadata = builder.build(copy.deepcopy(setup))
    return instructions[4], dict(metadata[4])


def open_ports(setup) -> list:
    """``(node, port)`` of the unconnected ports of the components that differometor's builder
    leaves without vacuum (``directional_beamsplitter`` and ``nothing``)."""
    from .build import PORT_DICTS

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


def _built_values(a):
    """The parameter row of the build with its links evaluated (a linked parameter is stored
    as a placeholder)."""
    from .build import LINKING_FUNCTIONS

    values = a["parameters"][0].copy()
    links = zip(a["linked_indices"].tolist(), a["linking_function_indices"].tolist(), a["indices_to_link"].tolist())
    for source, kind, target in links:
        if (source, target) != (0, 0):
            function = LINKING_FUNCTIONS[min(max(kind, 0), len(LINKING_FUNCTIONS) - 1)]
            values[target] = complex(np.asarray(function(a["parameters"][0, source])))
    return values


def _link_index(factor) -> int:
    """Index in the builder's ``LINKING_FUNCTIONS`` of ``v -> factor * v``.  One function per
    factor and process."""
    from .build import LINKING_FUNCTIONS

    function = _LINKS.get(factor)
    if function is None:
        function = _LINKS[factor] = lambda v: v * factor
        function.__name__ = f"times_{factor!r}"
    for index in range(len(LINKING_FUNCTIONS) - 1, -1, -1):
        if LINKING_FUNCTIONS[index] is function:
            return index
    LINKING_FUNCTIONS.append(function)
    return len(LINKING_FUNCTIONS) - 1


def corrected(setup, arrays: dict, layout=None) -> dict:
    """The ``simulate`` arrays of ``setup`` with the corrections of this module.

    ``arrays`` is what differometor's builder makes for the setup, pairs and values; a new
    dict is returned and ``arrays`` is left alone.  layout: ``(parameter names,
    port_to_index)`` of the build that made ``arrays``; without it the setup is built once
    more to get them."""
    from . import _lazy
    from . import components as C

    names, port_to_index = _layout(setup) if layout is None else layout
    a = {key: (None if value is None else _to_numpy(value)) for key, value in arrays.items()}
    n = int(a["carrier_matrix"].shape[0])
    functions = C.FUNCTIONS

    # ---- 1. sideband frequencies ---------------------------------------------------------
    frequency_nodes = [name for name, data in setup.nodes(data=True) if data["component"] == "frequency"]
    if frequency_nodes:
        f_index = names.index(f"{frequency_nodes[-1]}_frequency")  # the builder keeps the last one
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
        built = _built_values(a)

        def reflection_scale(row, kind):
            """``1 + 2 n cos(angle)`` of the reflection in an optomechanical coupling at the
            built refractive indices and angle; None for a totally reflected beam."""
            slot = inputs[row]
            if kind == left:
                return 1 + 2 * built[slot[4]].real * np.cos(np.radians(built[slot[5]].real))
            index_left, index_right = built[slot[4]].real, built[slot[5]].real
            with np.errstate(all="ignore"):
                sine = index_left / index_right * np.sin(np.radians(built[slot[6]].real))
            return 1 + 2 * index_right * np.sqrt((1 - sine) * (1 + sine)) if abs(sine) < 1 else None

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
            added = np.array([factors[m] for m in order])
            a["parameters"] = np.concatenate([base, base[:, f_index : f_index + 1] * multiples[None, :]], axis=1)
            a["signal_function_input_indices"] = np.concatenate(
                [inputs, np.array(new_inputs, inputs.dtype).reshape(-1, inputs.shape[1])]
            )
            a["signal_function_indices"] = np.concatenate([kinds, np.array(new_kinds, kinds.dtype)])
            a["signal_output_indices"] = np.stack([out_rows, out_cols])
            # A swept f sweeps its multiples; an optimized f links them (links are evaluated on
            # the row before a sweep replaces values, as in differometor).
            swept = a["signal_changing_parameter_indices"]
            where = np.nonzero(swept == f_index)[0]
            values = a["signal_changing_values"]
            # (not the builder's placeholder sweep: parameter 0 at its own value)
            if len(where) and np.any(values[where[-1]] != base[0, f_index]):
                a["signal_changing_parameter_indices"] = np.concatenate([swept, added.astype(swept.dtype)])
                a["signal_changing_values"] = np.concatenate([values, values[where[-1]][None, :] * multiples[:, None]])
            _link_multiples(a, f_index, multiples, added)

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


def _link_multiples(a, f_index, multiples, added):
    """Make the parameters ``added`` follow ``multiples * f`` when ``f`` is optimized: one
    linking row ``v -> multiple * v`` on ``f`` per multiple.  (``simulate`` inserts the
    optimized values, then evaluates the links; the builder cannot link ``f`` itself.)"""
    if a["optimized_parameters"] is not None or f_index not in a["optimized_parameter_indices"].tolist():
        return
    linked, kinds, targets = (a[key] for key in ("linked_indices", "linking_function_indices", "indices_to_link"))
    if linked.tolist() == [0] and targets.tolist() == [0]:
        # the builder's placeholder (parameter 0 onto itself) is not needed next to real links
        linked, kinds, targets = linked[:0], kinds[:0], targets[:0]
    a["linked_indices"] = np.concatenate([linked, np.full(len(multiples), f_index, linked.dtype)])
    a["linking_function_indices"] = np.concatenate(
        [kinds, np.array([_link_index(float(m)) for m in multiples], kinds.dtype)]
    )
    a["indices_to_link"] = np.concatenate([targets, added.astype(targets.dtype)])


def _to_numpy(value):
    from ._sparse_build import SparseBase

    if isinstance(value, SparseBase):
        return value
    if isinstance(value, tuple):
        return tuple(np.asarray(v) for v in value)
    return np.asarray(value)


def differences(setup) -> dict:
    """What the corrections add to differometor's arrays for ``setup``: the open ports that
    gain vacuum and the number of surfaces and optomechanical couplings whose lower sideband
    moves to -f."""
    from . import _testing, dropin
    from . import components as C

    with _testing.legacy_model():
        arrays, *_ = dropin.run_build_step(copy.deepcopy(setup))
    after = corrected(setup, arrays)
    added = np.asarray(after["signal_function_indices"])[len(np.asarray(arrays["signal_function_indices"])) :]
    surface = C.FUNCTIONS.index(C.surface)
    return dict(
        open_ports=open_ports(setup),
        lower_sideband_surfaces=int(np.count_nonzero(added == surface)),
        lower_sideband_optomechanical_couplings=int(np.count_nonzero(added != surface)),
    )
