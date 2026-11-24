"""Cases of the three-way comparison (``scripts/compare.py``): the same interferometers, readouts
and sweeps for this package, differometor 0.0.5 and Finesse 3.

Every case is a differometor-style ``Setup`` plus its optimization parameters, built with the
``setups`` module of the tool that runs it (this package's or differometor's: same code, same
result). Finesse gets the same model through ``finesse_reference`` (see ``compare_worker``).
This module needs NumPy only, so each tool's worker can import it.
"""

from __future__ import annotations

import numpy as np

# dfbench's bounds for a random UIFO design
UIFO_BOUNDS = {
    "db": [0, 10],
    "angle": [-360, 360],
    "power": [0, 200],
    "tuning": [-360, 360],
    "mass": [0.01, 200],
    "length": [0.1, 4000],
    "reflectivity": [0, 1],
}

# case -> (kind, argument, readout mode, (first, last) of the sweep)
CASES = {
    "aligo": ("stock", "aligo", "space_modulation", (5.0, 5000.0)),
    "voyager": ("stock", "voyager", "space_modulation", (5.0, 5000.0)),
    "fabry-perot": ("textbook", "fabry_perot", "space_modulation", (1.0, 5000.0)),
    "michelson": ("textbook", "michelson", "space_modulation", (1.0, 5000.0)),
    "aligo-am": ("stock", "aligo", "amplitude_modulation", (5.0, 5000.0)),
    "voyager-am": ("stock", "voyager", "amplitude_modulation", (5.0, 5000.0)),
    # random UIFO topologies (dfbench): seed 2 is the first seed whose readout is a single
    # photodiode, so that all three tools print the same quantum-noise-limited sensitivity
    "uifo2": ("uifo", (2, 2), "space_modulation", (20.0, 5000.0)),
    "uifo3": ("uifo", (3, 2), "space_modulation", (20.0, 5000.0)),
    "uifo4": ("uifo", (4, 2), "space_modulation", (20.0, 5000.0)),
    # a carrier sweep: the beamsplitter tuning of Voyager, in degrees
    "voyager-tuning": ("stock", "voyager", "space_modulation", (0.0, 1.0)),
}
LABELS = {
    "fabry-perot": "Fabry–Pérot cavity, strain",
    "michelson": "Michelson, strain",
    "aligo": "aLIGO, strain",
    "aligo-am": "aLIGO, laser amplitude",
    "voyager": "Voyager, strain",
    "voyager-am": "Voyager, laser amplitude",
    "uifo2": "UIFO 2×2, strain",
    "uifo3": "UIFO 3×3, strain",
    "uifo4": "UIFO 4×4, strain",
    "voyager-tuning": "Voyager, carrier tuning sweep",
}


def set_value(name, prop, value, setup):
    """``differometor.utils.set_value`` (which needs JAX to import): set a node or edge property."""
    store = setup.edges if "_" in name else setup.nodes
    store[name].setdefault("properties", {})[prop] = value


def _pairs(setup, properties):
    """Every (component, property) of ``setup`` whose property is one of ``properties``."""
    return [tuple(pair) for pair in setup.parameters if pair[1] in properties]


def fabry_perot(setups):
    """A suspended Fabry-Perot cavity, slightly detuned, read out in transmission."""
    S = setups.Setup()
    S.add("laser", "l0", power=10, phase=0)
    S.add("mirror", "m1", reflectivity=0.9, loss=1e-5, tuning=0)
    S.add("mirror", "m2", reflectivity=0.99, loss=1e-5, tuning=0.3)
    S.add("free_mass", "m1sus", mass=40, target="m1")
    S.add("free_mass", "m2sus", mass=40, target="m2")
    S.space("l0", "m1", length=1)
    S.space("m1", "m2", length=4000)
    S.add("frequency", "f", frequency=10)
    S.add("signal", "sig0", target="m1_m2", phase=0)
    S.add("qnoised", "noise", target="m2", port="right", direction="out")
    S.add("detector", "det", target="m2", port="right", direction="out")
    return S, _pairs(S, ("power", "reflectivity", "loss", "tuning", "mass", "length"))


def michelson(setups):
    """A Michelson with suspended end mirrors and a dark-fringe offset."""
    S = setups.Setup()
    S.add("laser", "l0", power=20, phase=0)
    S.add("beamsplitter", "bs", reflectivity=0.5, loss=0, alpha=45)
    # Keep transmission positive so the optimized loss and reflectivity have finite derivatives.
    S.add("mirror", "mx", reflectivity=0.99998, loss=1e-5, tuning=0)
    S.add("mirror", "my", reflectivity=0.99998, loss=1e-5, tuning=89.0)
    S.add("free_mass", "mxsus", mass=10, target="mx")
    S.add("free_mass", "mysus", mass=10, target="my")
    S.space("l0", "bs", length=1)
    S.space("bs", "mx", length=1000, source_port="right")
    S.space("bs", "my", length=1000.5, source_port="top")
    S.add("frequency", "f", frequency=10)
    S.add("signal", "sig0", target="bs_mx", phase=0)
    S.add("signal", "sig1", target="bs_my", phase=180)
    S.add("qnoised", "noise", target="bs", port="bottom", direction="out")
    S.add("detector", "det", target="bs", port="bottom", direction="out")
    return S, _pairs(S, ("power", "reflectivity", "loss", "tuning", "mass", "length"))


def uifo(setups, size, seed, design_seed=0):
    """dfbench's random UIFO topology ``(size, seed)`` at a random design inside its bounds."""
    S, pairs, *_ = setups.uifo(size=size, mode="space_modulation", random=True, verbose=True, random_seed=seed)
    pairs = setups.constrain_inter_grid_cell_spaces(pairs, list(UIFO_BOUNDS))
    rng = np.random.default_rng([seed, design_seed])
    for pair in pairs:
        group = pair if isinstance(pair[0], list) else [pair]
        low, high = UIFO_BOUNDS[group[0][1]]
        value = float(low + (high - low) * rng.uniform())
        for component, prop in group:
            set_value(component, prop, value, S)
    return S, pairs


def make(case, setups):
    """``(setup, optimization pairs)`` of a case, built with the given ``setups`` module."""
    kind, argument, mode, _ = CASES[case]
    if kind == "textbook":
        return globals()[argument](setups)
    if kind == "stock":
        return getattr(setups, argument)(mode)
    return uifo(setups, *argument)


def sweep(case, points):
    """``(changing pairs, values (1, points))`` of a case: its signal frequencies in Hz, or the
    carrier tuning in degrees."""
    low, high = CASES[case][3]
    if case.endswith("-tuning"):
        return [("bs", "tuning")], np.linspace(low, high, points)[None]
    return [("f", "frequency")], np.logspace(np.log10(low), np.log10(high), points)[None]


def flat(pairs):
    """Optimization pairs as a list of groups: a group shares one optimized value."""
    return [[tuple(p) for p in pair] if isinstance(pair[0], (list, tuple)) else [tuple(pair)] for pair in pairs]


def properties(pairs):
    """The property name of each optimized value (of the first member of its group)."""
    return [group[0][1] for group in flat(pairs)]


EPS = 1e-6


def designs(x0, props, count, seed=0, u=None):
    """``count`` designs next to ``x0``, the same for every tool: each value moves by a relative
    ``EPS * u`` with ``u`` uniform in [0.5, 1), towards zero (a reflectivity of 1 stays
    physical); a refractive index moves up, and a value of exactly zero becomes ``EPS * u``."""
    x0 = np.asarray(x0, float)
    if u is None:
        u = np.random.default_rng(seed).uniform(0.5, 1.0, size=(count, x0.size))
    sign = np.where(np.array([p == "refractive_index" for p in props]), 1.0, -1.0)
    return np.where(x0 == 0, EPS * u, x0 * (1 + sign * EPS * u))
