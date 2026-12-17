"""Finesse 3 as the physics reference of this package's setups.

* ``to_finesse(setup)`` translates a ``Setup`` into a ``finesse.Model`` with the
  same conventions (a ``Translation``: the model and the map between the two index spaces).
* ``reference(setup, frequencies)`` solves it with Finesse and returns the solution in
  differometor's layout: carrier and sideband fields per matrix index, detector powers,
  demodulated signals, quantum noise, and Finesse's system matrices reordered to
  differometor's unknowns.
* ``evaluate(setup, frequencies, simulate=...)`` runs a ``simulate`` and returns the same
  layout; ``deviations(result, ref)`` is the largest deviation per quantity.
* ``assemble(arrays)`` returns the systems ``simulate`` solves, and
  ``operator_deviations(systems, ref)`` compares them entry by entry with Finesse's: a model
  difference shows there without any solve, hence without conditioning.
* ``truth_simulate`` is the dense solver with every solve refined on a double-double
  residual: it separates rounding in a solver from a difference in the model.

``assemble``, ``truth_simulate`` and ``evaluate`` take ``package="differometor"`` to run the
differometor package's own builder, component functions and solver instead (it must be
installed), which is how ``scripts/finesse_suite.py`` compares differometor 0.0.5 with Finesse.

Finesse is not a dependency of this package: ``pip install finesse`` (3.x) into the environment
that runs this module.  Everything here imports it lazily.

Conventions (checked by ``tests/test_finesse.py``):

* ports: mirror/nothing ``left, right`` = ``p1, p2``; beamsplitter and directional beamsplitter
  ``left, top, right, bottom`` = ``p1, p2, p3, p4``;
* surfaces: ``R = (1 - loss) * reflectivity``, ``T = (1 - loss) * (1 - reflectivity)``,
  ``L = loss``, ``phi = tuning`` (degrees);
* fields: differometor's solution is Finesse's internal field, ``|E|^2 / 2`` watts (an ``ad``
  detector prints ``E / sqrt(2)``); the lower sideband is stored conjugated in both;
* signals: a ``signal`` node on a space is a strain ``h`` on that space, on a laser its ``amp``
  or ``frq`` input; ``frequency`` is ``fsig``; a ``free_mass`` is a ``FreeMass`` on ``mech``
  (differometor's two mechanical unknowns are ``F_z`` and ``z``);
* ``detector`` = ``pd`` (carrier) and ``pd1`` demodulated at ``fsig`` without a phase (signal),
  ``qnoised`` = ``qnoised``.  A ``qhd`` (two photodiodes subtracted with a phase) has no Finesse
  detector: its noise is evaluated from Finesse's own signal matrix ``M`` and quantum-noise
  source matrix ``N``, ``w = M^-H s``, ``S = w^H N w`` with ``s = s_1 + e^{i phase} s_2``; the
  same evaluation reproduces Finesse's ``qnoised`` on each photodiode (``noise_matrix_check``).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

PORTS = {
    "mirror": {"left": "p1", "right": "p2"},
    "nothing": {"left": "p1", "right": "p2"},
    "beamsplitter": {"left": "p1", "top": "p2", "right": "p3", "bottom": "p4"},
    "directional_beamsplitter": {"left": "p1", "top": "p2", "right": "p3", "bottom": "p4"},
}
SOURCES = ("laser", "squeezer")
READOUTS = ("detector", "qnoised")
H_PLANCK = 6.626_070_15e-34


# --------------------------------------------------------------------------------------
# Extended-precision solves (Ogita-Rump-Oishi Dot2 residual, as scripts/truth.py)
# --------------------------------------------------------------------------------------
def _dd_residual_real(A, b, x):
    """b - A @ x for real A (N, M), b (N,), x (M,), accumulated in double-double."""
    from ._compensated import two_prod, two_sum

    s, c = b.copy(), np.zeros_like(b)
    for j in np.nonzero(x)[0]:
        column = A[:, j]
        rows = np.nonzero(column)[0]
        if not len(rows):
            continue
        p, e = two_prod(-column[rows], np.full(len(rows), x[j]))
        t, f = two_sum(s[rows], p)
        s[rows] = t
        c[rows] += f + e
    return s + c


def dd_residual(A, b, x):
    """Complex ``b - A @ x`` with the products and the sum carried in double-double."""
    ar, ai = np.ascontiguousarray(A.real), np.ascontiguousarray(A.imag)
    xs = np.concatenate([x.real, x.imag])
    rr = _dd_residual_real(np.concatenate([ar, -ai], 1), b.real.copy(), xs)
    ri = _dd_residual_real(np.concatenate([ai, ar], 1), b.imag.copy(), xs)
    return rr + 1j * ri


def refined_solve(A, b, iterations=6, factor_cache=None, key=None):
    """Solve the dense system ``A x = b`` by LU with iterative refinement on a double-double
    residual: the solution of the stored float64 system to working precision whenever
    ``cond(A) * eps < 1``, unlike a plain float64 solve."""
    import scipy.linalg as sla

    A, b = np.asarray(A, complex), np.asarray(b, complex)
    if factor_cache is not None and key in factor_cache:
        lu = factor_cache[key]
    else:
        lu = sla.lu_factor(A)
        if factor_cache is not None:
            factor_cache[key] = lu
    x = sla.lu_solve(lu, b)
    for _ in range(iterations):
        x = x + sla.lu_solve(lu, dd_residual(A, b, x))
    return x


# --------------------------------------------------------------------------------------
# differometor -> Finesse
# --------------------------------------------------------------------------------------
def _name(name: str) -> str:
    """A Finesse element name for a differometor node or edge name."""
    safe = "".join(c if c.isalnum() else "_" for c in name)
    return safe if safe[0].isalpha() else "n" + safe


def resolve(setup):
    """Build a copy of ``setup``: ``(setup_copy, value, layout)``.

    ``value(component, property)`` is the numeric property after parameter linking; ``layout``
    holds the builder's index bookkeeping."""
    from . import build as B

    setup = copy.deepcopy(setup)
    (_, _, noise_instructions, _, names), matrices, meta = B.build(setup)
    parameters = np.array(matrices[0])[0]
    linked, functions, targets = (np.asarray(m) for m in matrices[7:10])
    for source, function, target in zip(linked, functions, targets):
        if int(target) == 0 and int(source) == 0:
            continue  # the builder's placeholder link
        parameters[int(target)] = complex(np.asarray(B.LINKING_FUNCTIONS[int(function)](parameters[int(source)])))

    def value(component: str, prop: str) -> float:
        return float(parameters[names.index(f"{component}_{prop}")].real)

    carrier_size = int(np.asarray(matrices[1]).shape[0])
    layout = dict(
        port_to_index=dict(meta[4]),
        carrier_size=carrier_size,
        block_size=int(np.asarray(matrices[2]).shape[0]) - 2 * carrier_size,
        noise_sources=sorted(noise_instructions),
    )
    return setup, value, layout


@dataclass
class Translation:
    """A Finesse model of a differometor setup and the map between the two."""

    model: object
    index_to_node: dict  # carrier matrix index -> Finesse optical node name
    block_nodes: dict  # offset in the block after the two sidebands -> Finesse signal/mechanical node name
    detectors: dict  # differometor detector -> (Finesse node name, sideband)
    noise_detectors: list  # rows of ``noise``: ("qnoised", name, node) or ("qhd", name, node1, node2, phase)
    carrier_size: int
    block_size: int
    notes: list = field(default_factory=list)

    def unknowns(self):
        """Finesse ``(node, sideband order)`` of each differometor signal unknown, or None."""
        n = self.carrier_size
        out = [None] * (2 * n + self.block_size)
        for index, node in self.index_to_node.items():
            out[index] = (node, 1)
            out[n + index] = (node, -1)
        for offset, node in self.block_nodes.items():
            out[2 * n + offset] = (node, 0)
        return out


def to_finesse(setup) -> Translation:
    """Translate a differometor ``Setup`` into a ``finesse.Model`` (see the module docstring)."""
    import finesse
    from finesse import components as C

    setup, value, layout = resolve(setup)
    model = finesse.Model()
    nodes = {name: dict(data) for name, data in setup.nodes(data=True)}
    elements, notes = {}, []

    for name, data in nodes.items():
        kind = data["component"]
        if kind == "oscillator" or (
            kind == "signal"
            and data["target"].endswith("_force")
            and data["target"][:-6] in nodes
            and nodes[data["target"][:-6]]["component"] in ("free_mass", "oscillator")
        ):
            raise ValueError(f"unsupported Finesse mechanical component {name!r}")
        if kind == "laser":
            elements[name] = C.Laser(_name(name), P=value(name, "power"), phase=value(name, "phase"))
        elif kind == "squeezer":
            elements[name] = C.Squeezer(_name(name), db=value(name, "db"), angle=value(name, "angle"))
        elif kind in ("mirror", "beamsplitter"):
            loss, reflectivity = value(name, "loss"), value(name, "reflectivity")
            args = dict(
                R=(1 - loss) * reflectivity, T=(1 - loss) * (1 - reflectivity), L=loss, phi=value(name, "tuning")
            )
            if kind == "mirror":
                elements[name] = C.Mirror(_name(name), **args)
            else:
                elements[name] = C.Beamsplitter(_name(name), alpha=value(name, "alpha"), **args)
        elif kind == "directional_beamsplitter":
            elements[name] = C.DirectionalBeamsplitter(_name(name))
        elif kind == "nothing":
            elements[name] = C.Nothing(_name(name))
        else:
            continue
        model.add(elements[name])

    def port(name, port_name):
        kind = nodes[name]["component"]
        if kind in SOURCES or kind == "open end":
            return elements[name].p1
        return getattr(elements[name], PORTS[kind][port_name])

    # Matrix index -> Finesse node, in the builder's order: the space endpoints of sources and
    # of readouts that terminate an edge first, then the port pairs of the matrix components.
    index_to_node, spaces = {}, {}
    cursor = 0
    for source, target, data in setup.edges(data=True):
        edge = f"{source}_{target}"
        if nodes[target]["component"] in READOUTS:
            # A readout at the end of a space is an open end; Finesse needs a component there.
            elements[target] = C.Nothing(_name(target) + "_end")
            model.add(elements[target])
            nodes[target]["component"] = "open end"
            notes.append(f"{target}: readout at the end of the space {edge}")
        if nodes[source]["component"] in SOURCES:
            index_to_node[cursor] = f"{_name(source)}.p1.i"
            index_to_node[cursor + 1] = f"{_name(source)}.p1.o"
            cursor += 2
        if nodes[target]["component"] == "open end":
            index_to_node[cursor] = f"{_name(target)}_end.p1.o"
            index_to_node[cursor + 1] = f"{_name(target)}_end.p1.i"
            cursor += 2
        model.connect(
            port(source, data["source_port"]),
            port(target, data["target_port"]),
            L=value(edge, "length"),
            nr=value(edge, "refractive_index"),
            name=_name(edge),
        )
        spaces[edge] = model.elements[_name(edge)]
    for key, index in layout["port_to_index"].items():
        name, port_name, direction = key.split(".")
        index_to_node[index] = (
            f"{_name(name)}.{PORTS[nodes[name]['component']][port_name]}.{'i' if direction == 'in' else 'o'}"
        )

    # A source attached to a component port without an edge is a zero-length space.
    for name, data in nodes.items():
        if data["component"] in SOURCES and not str(data.get("target", "")).endswith("_source"):
            target = data["target"]
            model.connect(elements[name].p1, port(target, data["port"]), L=0, name=_name(f"{name}_{target}_attach"))
            notes.append(f"{name}: attached to {target}.{data['port']} through a zero-length space")

    # The block after the two sidebands, in the order the builder walks the nodes.
    block_nodes = {}
    offset = 0
    model.fsig.f = 1.0
    for name, data in nodes.items():
        kind = data["component"]
        if kind == "frequency":
            model.fsig.f = value(name, "frequency")
        elif kind == "signal":
            target = data["target"]
            if target in nodes and nodes[target]["component"] == "laser":
                port_name = {"amplitude": "amp", "frequency": "frq"}[data["target_property"]]
                node = getattr(elements[target], port_name)
                block_nodes[offset] = f"{_name(target)}.{port_name}.i"
            else:
                node = spaces[target].h
                block_nodes[offset] = f"{_name(target)}.h.i"
            model.add(
                C.SignalGenerator(_name(name), node, amplitude=value(name, "amplitude"), phase=value(name, "phase"))
            )
            offset += 1
        elif kind == "free_mass":
            target = data["target"]
            model.add(C.FreeMass(_name(name), elements[target].mech, mass=value(name, "mass")))
            block_nodes[offset] = f"{_name(target)}.mech.F_z"
            block_nodes[offset + 1] = f"{_name(target)}.mech.z"
            offset += 2

    def readout_node(name):
        data = nodes[name]
        target = data["target"]
        if target.endswith("_target"):
            return f"{_name(name)}_end.p1.i"
        direction = "i" if data["direction"] == "in" else "o"
        return f"{_name(target)}.{PORTS[nodes[target]['component']][data['port']]}.{direction}"

    detectors, noise_detectors = {}, []
    for name, data in setup.nodes(data=True):
        kind = data["component"]
        if kind == "detector":
            detectors[name] = (readout_node(name), data.get("sideband", "upper"))
        elif kind == "qnoised" and not data.get("auxiliary"):
            noise_detectors.append(("qnoised", name, readout_node(name)))
        elif kind == "qhd":
            noise_detectors.append(
                ("qhd", name, readout_node(data["detector1"]), readout_node(data["detector2"]), value(name, "phase"))
            )

    return Translation(
        model=model,
        index_to_node=index_to_node,
        block_nodes=block_nodes,
        detectors=detectors,
        noise_detectors=noise_detectors,
        carrier_size=layout["carrier_size"],
        block_size=layout["block_size"],
        notes=notes,
    )


def _grab_action(translation, rows, matrices, exact):
    """A Finesse action that records the solved fields and, optionally, the system matrices."""
    from finesse.analysis.actions import Action
    from finesse.components.general import NoiseType

    model = translation.model
    n = translation.carrier_size
    optical = {index: model.get(node) for index, node in translation.index_to_node.items()}
    unknowns = translation.unknowns()
    singles = [model.get(d[2]) for d in translation.noise_detectors if d[0] == "qnoised"]
    pairs = [(model.get(d[2]), model.get(d[3]), d[4]) for d in translation.noise_detectors if d[0] == "qhd"]

    class Grab(Action):
        def __init__(self):
            super().__init__("differometor_grab")

        def _requests(self, model, memo, first=True):
            pass

        def _do(self, state):
            sim = state.sim
            carrier, signal = sim.carrier, sim.signal
            orders = {f.audio_order: f.index for f in signal.optical_frequencies.frequencies}
            row = dict(carrier=np.full(n, np.nan, complex), solution=np.full(len(unknowns), np.nan, complex))
            for index, node in optical.items():
                row["carrier"][index] = carrier.get_out(node, 0, 0)

            def position(unknown):
                node, order = unknown
                return signal.field(model.get(node), orders[order] if order else 0, 0)

            where = np.array([-1 if unknown is None else position(unknown) for unknown in unknowns])
            mapped = where >= 0
            row["solution"][mapped] = np.asarray(signal.out_view)[where[mapped]]
            quantum = signal._noise_matrices.get(NoiseType.QUANTUM)
            if quantum is None or not (matrices or exact or singles or pairs):
                rows.append(row)
                return
            M = signal.M().to_scipy_csc().astype(complex).toarray()
            # Finesse stores the noise sources transposed with respect to their use (N is
            # Hermitian; only a squeezer at a complex angle tells the two apart).
            N = quantum.to_scipy_csc().astype(complex).toarray().T
            carrier_field = {
                node: carrier.get_out(node, 0, 0) for node in set(singles) | {p for a, b, _ in pairs for p in (a, b)}
            }
            if exact:
                # Finesse's own systems solved in extended precision.  A source row holds only
                # its diagonal, so its right-hand side is the solved value itself.
                def sources(matrix, solution):
                    lonely = np.count_nonzero(matrix, axis=1) == 1
                    return np.where(lonely, matrix.diagonal() * solution, 0)

                Mc = carrier.M().to_scipy_csc().astype(complex).toarray()
                xc = refined_solve(Mc, sources(Mc, np.asarray(carrier.out_view)))
                xs = refined_solve(M, sources(M, np.asarray(signal.out_view)))
                row["exact_carrier"] = np.full(n, np.nan, complex)
                for index, node in optical.items():
                    row["exact_carrier"][index] = xc[carrier.field(node, 0, 0)]
                row["exact_solution"] = np.full(len(unknowns), np.nan, complex)
                row["exact_solution"][mapped] = xs[where[mapped]]
                carrier_field = {node: xc[carrier.field(node, 0, 0)] for node in carrier_field}

            def selection(node):
                s = np.zeros(M.shape[0], complex)
                field_c = carrier_field[node] * np.sqrt(2)
                s[signal.field(node, orders[1], 0)] = field_c
                s[signal.field(node, orders[-1], 0)] = np.conj(field_c)
                return s

            MH = M.conj().T
            cache = {}

            def asd(s):
                w = refined_solve(MH, s, factor_cache=cache, key="H")
                cov = refined_solve(M, N @ w, factor_cache=cache, key="M")
                total = 2 * np.sum((cov * np.conj(s)).real)
                return np.sqrt(sim.model_settings.UNIT_VACUUM * total * H_PLANCK * sim.model_settings.f0 * 0.25)

            row["matrix_qnoised"] = np.array([asd(selection(node)) for node in singles])
            row["matrix_qhd"] = np.array(
                [asd(selection(a) + np.exp(1j * np.radians(phase)) * selection(b)) for a, b, phase in pairs]
            )
            if matrices:
                # Finesse's systems restricted to differometor's unknowns, in differometor's order.
                # ``outside`` counts couplings between those and any other Finesse unknown.
                pick = where[mapped]
                rest = np.setdiff1d(np.arange(M.shape[0]), pick)
                outside = int(np.count_nonzero(M[np.ix_(pick, rest)]) + np.count_nonzero(M[np.ix_(rest, pick)]))
                outside += int(np.count_nonzero(N[np.ix_(pick, rest)]) + np.count_nonzero(N[np.ix_(rest, pick)]))
                size = len(unknowns)
                Ms, Ns = np.full((size, size), np.nan, complex), np.full((size, size), np.nan, complex)
                Ms[np.ix_(mapped, mapped)] = M[np.ix_(pick, pick)]
                Ns[np.ix_(mapped, mapped)] = N[np.ix_(pick, pick)]
                row.update(signal_matrix=Ms, noise_matrix=Ns, outside=outside)
                if not rows:
                    Mc = carrier.M().to_scipy_csc().astype(complex).toarray()
                    cpick = np.array([carrier.field(optical[i], 0, 0) if i in optical else -1 for i in range(n)])
                    cmap = cpick >= 0
                    Mcs = np.full((n, n), np.nan, complex)
                    Mcs[np.ix_(cmap, cmap)] = Mc[np.ix_(cpick[cmap], cpick[cmap])]
                    row["carrier_matrix"] = Mcs
            rows.append(row)

    return Grab()


def reference(setup, frequencies, matrices=False, exact=True, translation: Translation | None = None) -> dict:
    """Solve ``setup`` with Finesse over the signal ``frequencies`` (Hz).

    Returns arrays in differometor's layout: ``carrier`` (N,), ``upper``/``lower`` sideband
    fields (N, F), ``block`` (the mechanical and signal unknowns, (S, F)), ``detector_power``
    (D,), ``detector_signal`` (D, F) complex ``pd1`` outputs and ``noise`` (Q, F) in the row
    order of ``simulate``.  With ``matrices=True`` also ``carrier_matrix`` (N, N),
    ``signal_matrix`` and ``noise_matrix`` (F, n, n): Finesse's systems in differometor's
    unknowns (NaN where a differometor unknown has no Finesse counterpart).

    ``exact`` (default) adds ``out["exact"]``, the same quantities from Finesse's own matrices
    solved in extended precision (``refined_solve``).  Finesse's sparse solve carries its own
    rounding error, up to 1e-4 relative on a dark-port transfer function; ``exact`` is the
    yardstick for anything tighter.  Its entries still contain Finesse's float64 carrier."""
    import finesse
    from finesse import detectors as D
    from finesse.analysis.actions import Noxaxis, Series

    finesse.configure(plotting=False)
    translation = translation or to_finesse(setup)
    model = translation.model
    frequencies = np.atleast_1d(np.asarray(frequencies, float))
    n = translation.carrier_size

    names = {}
    for k, (name, (node, _)) in enumerate(translation.detectors.items()):
        names[name] = (f"pdc{k}", f"pds{k}")
        model.add(D.PowerDetector(f"pdc{k}", model.get(node)))
        model.add(D.PowerDetectorDemod1(f"pds{k}", model.get(node), f=model.fsig.f.ref, phase=None))
    for k, entry in enumerate(translation.noise_detectors):
        if entry[0] == "qnoised":
            model.add(D.QuantumNoiseDetector(f"qn{k}", model.get(entry[2]), nsr=False))
        else:
            model.add(D.QuantumNoiseDetector(f"qn{k}a", model.get(entry[2]), nsr=False))
            model.add(D.QuantumNoiseDetector(f"qn{k}b", model.get(entry[3]), nsr=False))
    if not translation.noise_detectors:
        # the quantum-noise source matrix only exists when a noise detector asks for it
        model.add(D.QuantumNoiseDetector("qnprobe", model.get(next(iter(translation.index_to_node.values())))))

    rows, solutions = [], []
    grab = _grab_action(translation, rows, matrices, exact)
    for f in frequencies:
        model.fsig.f = float(f)
        solutions.append(model.run(Series(Noxaxis(name="point"), grab)))

    def collect(key):
        return np.array([np.asarray(s["point"][key]).reshape(()) for s in solutions])

    solution = np.stack([r["solution"] for r in rows], 1)
    out = dict(
        frequencies=frequencies,
        carrier=rows[0]["carrier"],
        upper=solution[:n],
        lower=solution[n : 2 * n],
        block=solution[2 * n :],
        detectors=list(translation.detectors),
        detector_power=np.array([collect(names[name][0])[0].real for name in translation.detectors]),
        detector_signal=np.array([collect(names[name][1]) for name in translation.detectors]).reshape(
            len(translation.detectors), len(frequencies)
        ),
        translation=translation,
    )
    noise, checks = [], [0.0]
    q = h = 0
    for k, entry in enumerate(translation.noise_detectors):
        if entry[0] == "qnoised":
            api = collect(f"qn{k}").real
            checks.append(float(np.max(np.abs(np.array([r["matrix_qnoised"][q] for r in rows]) - api) / np.abs(api))))
            noise.append(api)
            q += 1
        else:
            noise.append(np.array([r["matrix_qhd"][h] for r in rows]))
            h += 1
    out["noise"] = np.array(noise).reshape(len(translation.noise_detectors), len(frequencies))
    out["noise_matrix_check"] = max(checks)
    if exact:
        xc = rows[0]["exact_carrier"]
        xs = np.stack([r["exact_solution"] for r in rows], 1)
        index_of = {node: index for index, node in translation.index_to_node.items()}
        at = np.array([index_of[node] for node, _ in translation.detectors.values()], int)
        matrix_noise, q, h = [], 0, 0
        for entry in translation.noise_detectors:
            key, k = ("matrix_qnoised", q) if entry[0] == "qnoised" else ("matrix_qhd", h)
            matrix_noise.append(np.array([r[key][k] for r in rows]))
            q, h = q + (entry[0] == "qnoised"), h + (entry[0] != "qnoised")
        out["exact"] = dict(
            frequencies=frequencies,
            carrier=xc,
            upper=xs[:n],
            lower=xs[n : 2 * n],
            block=xs[2 * n :],
            detector_power=0.5 * np.abs(xc[at]) ** 2,
            detector_signal=np.conj(xc[at])[:, None] * xs[:n][at] + xc[at][:, None] * xs[n : 2 * n][at],
            noise=np.array(matrix_noise).reshape(len(translation.noise_detectors), len(frequencies)),
        )
    if matrices:
        out["carrier_matrix"] = rows[0]["carrier_matrix"]
        out["signal_matrix"] = np.stack([r["signal_matrix"] for r in rows])
        out["noise_matrix"] = np.stack([r["noise_matrix"] for r in rows])
        out["outside"] = max(r["outside"] for r in rows)
    return out


# --------------------------------------------------------------------------------------
# differometor side
# --------------------------------------------------------------------------------------
def _package(package):
    """``(build module, dense solver module)`` of this package or of the differometor package."""
    import importlib

    if package == "differometor":
        return importlib.import_module("differometor.build"), importlib.import_module("differometor.simulate")
    return importlib.import_module(f"{__package__}.build"), importlib.import_module(f"{__package__}._dense")


def assemble(arrays, carrier_solve=refined_solve, package=None) -> dict:
    """The systems ``simulate`` solves for ``arrays``, assembled with the component functions
    and in the order of operations of the dense solver.

    Returns ``carrier_matrix`` (N, N), ``carrier_rhs`` (N,), ``carrier`` (N,), ``signal_matrix``
    (F, n, n), ``signal_rhs`` (F, n), ``noise_matrix`` (F, n, n) and ``selection`` (D, n), for
    the first carrier point, and ``signal_dark`` (n, n): the signal couplings scaled by a
    carrier field below 1e-9 of the largest (rounding noise in any code).  The carrier that scales the signal couplings is solved with
    ``carrier_solve`` (extended precision by default)."""
    import jax
    import jax.numpy as jnp
    from jax import lax, vmap

    builder, dense = _package(package)
    LINKING_FUNCTIONS, expand_parameters, update = builder.LINKING_FUNCTIONS, dense.expand_parameters, dense.update

    # a build in a process that has not imported JAX returns NumPy arrays
    a = {k: (None if v is None else jax.tree.map(jnp.asarray, v)) for k, v in arrays.items()}
    x = a["optimized_parameters"]
    parameters = a["parameters"]
    if x is not None:
        parameters = parameters.at[[0], a["optimized_parameter_indices"]].set(
            jnp.asarray(x)[a["optimized_value_indices"]]
        )
    linked = vmap(lambda i, v: lax.switch(i, LINKING_FUNCTIONS, v))(
        a["linking_function_indices"], parameters[0, a["linked_indices"]]
    )
    parameters = parameters.at[[0], a["indices_to_link"]].set(linked)
    qhd_phases = np.exp(1j * np.pi / 180 * np.asarray(parameters[0, a["qhd_parameter_indices"]]))

    def fill(matrix, prefix, key="matrix_indices"):
        return vmap(update, in_axes=(0, None, None, None, None, None))(
            parameters,
            matrix,
            a[f"{prefix}_function_input_indices"],
            a[f"{prefix}_output_indices"],
            a[f"{prefix}_{key}"],
            a[f"{prefix}_function_indices"],
        )

    parameters = expand_parameters(parameters, a["carrier_changing_parameter_indices"], a["carrier_changing_values"])
    carrier_matrix = np.asarray(fill(a["carrier_matrix"], "carrier"))[0]
    carrier = carrier_solve(carrier_matrix[:, :-1], carrier_matrix[:, -1])
    parameters = expand_parameters(parameters[:1], a["signal_changing_parameter_indices"], a["signal_changing_values"])
    signal = np.array(fill(a["signal_matrix"], "signal"))
    rows, cols = (np.asarray(v) for v in a["signal_carrier_placing_indices"])
    scaled_by = np.asarray(a["signal_carrier_indices"]).ravel()
    signal[:, rows, cols] = -signal[:, rows, cols] * carrier[scaled_by]
    # couplings scaled by a carrier field that is zero up to rounding (a dark port)
    dark = np.zeros(signal.shape[1:], bool)
    dark[rows, cols] = np.abs(carrier[scaled_by]) < 1e-9 * np.max(np.abs(carrier))
    n = carrier.shape[0]
    signal[:, n : 2 * n, n : 2 * n] = np.conj(signal[:, n : 2 * n, n : 2 * n])
    signal[:, 2 * n :, :n] = np.conj(signal[:, 2 * n :, :n])
    signal[:, n : 2 * n, 2 * n :] = np.conj(signal[:, n : 2 * n, 2 * n :])
    noise = np.asarray(fill(a["noise_matrix"], "noise", key="system_matrix_indices"))

    selection = np.array(a["noise_selection_vectors"])[:, 0, :]
    placing = np.asarray(a["qhd_placing_indices"]).reshape(-1, 3)
    for (detector, _, column), phase in zip(placing, qhd_phases):
        selection[detector, column] *= phase
    selection[:, :n] = selection[:, :n] * carrier
    selection[:, n : 2 * n] = np.conj(selection[:, n : 2 * n] * carrier)
    return dict(
        carrier_matrix=carrier_matrix[:, :-1],
        carrier_rhs=carrier_matrix[:, -1],
        carrier=carrier,
        signal_matrix=signal[:, :, :-1],
        signal_dark=dark[:, :-1],
        signal_rhs=signal[:, :, -1],
        noise_matrix=noise,
        selection=selection,
    )


def truth_simulate(_package_name=None, **arrays):
    """The dense solver with every solve refined on a double-double residual
    (``refined_solve``): the exact solution of the float64 systems of ``arrays``.  It separates
    rounding in a solver from a difference in the model."""
    import jax
    import jax.numpy as jnp

    module = _package(_package_name)[1]

    def solve_np(matrix, rhs):
        matrix, rhs = np.asarray(matrix, complex), np.asarray(rhs, complex)
        matrix = np.broadcast_to(matrix, rhs.shape[:-1] + matrix.shape[-2:])
        out = np.empty(rhs.shape, complex)
        cache = {}
        for index in np.ndindex(*rhs.shape[:-1]):
            a = matrix[index]
            out[index] = refined_solve(a, rhs[index], factor_cache=cache, key=a.__array_interface__["data"][0])
        return out

    def solve(matrix, rhs):
        return jax.pure_callback(
            solve_np,
            jax.ShapeDtypeStruct(rhs.shape, jnp.complex128),
            matrix.astype(jnp.complex128),
            rhs.astype(jnp.complex128),
            vmap_method="broadcast_all",
        )

    original = module.solve
    module.solve = solve
    try:
        return module.simulate(**arrays)
    finally:
        module.solve = original


def evaluate(setup, frequencies, simulate=None, build=None, arrays=None, package=None) -> dict:
    """Run ``simulate`` on ``setup`` and return the result in the layout of ``reference``.
    ``simulate`` and ``build`` default to this package's ``simulate`` and ``run_build_step``
    (with ``package="differometor"``: the differometor package's); ``arrays=(arrays,
    detector_indices)`` skips the build."""
    from .components import power_detector, signal_detector

    if package == "differometor":
        dense = _package(package)[1]
        default_simulate, run_build_step = dense.simulate, dense.run_build_step
    else:
        from .dropin import run_build_step
        from .dropin import simulate as default_simulate
    simulate = simulate or default_simulate
    frequencies = np.atleast_1d(np.asarray(frequencies, float))
    if arrays is None:
        arrays, detector_indices, *_ = (build or run_build_step)(
            copy.deepcopy(setup), [("f", "frequency")], frequencies
        )
    else:
        arrays, detector_indices = arrays
    carrier, signal, noise = (np.asarray(v) for v in simulate(**arrays))
    n = carrier.shape[0]
    detector_indices = np.asarray(detector_indices)
    carrier = carrier[:, 0]
    signal = signal.reshape(signal.shape[0], -1)
    demodulated = np.stack([np.asarray(signal_detector(carrier, signal[:, k])) for k in range(signal.shape[1])], 1)
    index = detector_indices % n  # a detector on the lower sideband sits n further
    return dict(
        frequencies=frequencies,
        carrier=carrier,
        upper=signal[:n],
        lower=signal[n : 2 * n],
        block=signal[2 * n :],
        detector_power=np.asarray(power_detector(carrier))[index],
        detector_signal=demodulated[index],
        noise=noise.reshape(-1, len(frequencies)),
        arrays=(arrays, detector_indices),
    )


def sensitivity(result: dict):
    """Quantum-noise-limited sensitivity ``noise / |signal|`` of a result: one noise output read
    by one detector, or by the difference of two (balanced homodyne); None otherwise."""
    noise, signal = np.asarray(result["noise"]), np.asarray(result["detector_signal"])
    if noise.shape[0] != 1 or signal.shape[0] not in (1, 2):
        return None
    transfer = np.abs(signal[0] - signal[1]) if signal.shape[0] == 2 else np.abs(signal[0])
    return noise[0] / transfer


def _scaled(a, b, axis=None):
    a, b = np.asarray(a), np.asarray(b)
    if not b.size:
        return 0.0
    scale = np.max(np.abs(b), axis=axis, keepdims=axis is not None)
    return float(np.max(np.abs(a - b) / np.where(scale > 0, scale, 1.0)))


def _relative(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))) if b.size else 0.0


def deviations(result: dict, ref: dict) -> dict:
    """Largest deviation of ``result`` from ``ref`` per quantity.

    Fields are scaled by the largest reference field (per frequency for the sidebands): a node
    that carries no light has no relative error.  Powers, demodulated signals, noise and
    sensitivity are plain relative errors."""
    known = np.isfinite(ref["carrier"])
    out = dict(
        carrier=_scaled(result["carrier"][known], ref["carrier"][known]),
        sidebands=max(
            _scaled(result["upper"][known], ref["upper"][known], axis=0),
            _scaled(result["lower"][known], ref["lower"][known], axis=0),
        ),
        detector_power=_relative(result["detector_power"], ref["detector_power"]),
        detector_signal=_relative(result["detector_signal"], ref["detector_signal"]),
        noise=_relative(result["noise"], ref["noise"]),
    )
    s, s_ref = sensitivity(result), sensitivity(ref)
    if s is not None and s_ref is not None:
        out["sensitivity"] = _relative(s, s_ref)
    return out


def entry_deviations(ours, theirs, floor=1e-13, ignore=None):
    """Entrywise comparison of two matrices (or stacks) on the unknowns both know.

    Returns ``(relative, structural, worst)``: the largest ``|a - b| / max(|a|, |b|)`` over
    entries present in both, the number of entries present in one and absent in the other,
    and the index of the worst entry.  Entries below ``floor`` times the larger of their row
    and column off-diagonal scales are ignored: a coupling scaled by a carrier field that
    vanishes (a dark port) is rounding noise on both sides."""
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    known = np.isfinite(theirs) if ignore is None else np.isfinite(theirs) & ~ignore
    a, b = np.where(known, ours, 0), np.where(known, theirs, 0)
    size = np.maximum(np.abs(a), np.abs(b))
    off = np.where(np.eye(a.shape[-1], dtype=bool), 0, size)
    scale = np.maximum(off.max(axis=-1, keepdims=True), off.max(axis=-2, keepdims=True))
    relevant = (size > floor * scale) & (size > 0)
    missing = relevant & ((a == 0) != (b == 0))
    both = relevant & (a != 0) & (b != 0)
    error = np.where(both, np.abs(a - b) / np.where(size > 0, size, 1), 0)
    worst = np.unravel_index(np.argmax(np.where(missing, np.inf, error)), error.shape)
    return float(error.max()) if both.any() else 0.0, int(np.count_nonzero(missing)), tuple(int(i) for i in worst)


def operator_deviations(systems: dict, ref: dict) -> dict:
    """Compare differometor's systems (``assemble``) with Finesse's (``reference(...,
    matrices=True)``) entry by entry.  Per matrix: ``(largest relative entry error, entries
    that exist on one side only, index of the worst entry)``; ``outside`` counts Finesse
    couplings between differometor's unknowns and unknowns differometor does not have.  No solve
    is involved, so conditioning plays no role; signal couplings scaled by a vanishing carrier
    field (``signal_dark``) are left out."""
    return dict(
        carrier_matrix=entry_deviations(systems["carrier_matrix"], ref["carrier_matrix"]),
        signal_matrix=entry_deviations(systems["signal_matrix"], ref["signal_matrix"], ignore=systems["signal_dark"]),
        noise_matrix=entry_deviations(systems["noise_matrix"], ref["noise_matrix"]),
        outside=ref["outside"],
    )
