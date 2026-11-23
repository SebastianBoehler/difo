"""Finesse 3 reference suite: differometor 0.0.5, this package and Finesse on the same setups.

For every case the script reports

* the operator-level comparison (``finesse_reference.operator_deviations``): the largest
  relative difference of a matrix entry between the assembled systems and Finesse's, and the
  number of entries that exist on one side only -- for the differometor package and for this
  package;
* the largest deviation per output quantity from Finesse's own matrices solved in extended
  precision (``reference(...)["exact"]``), for: Finesse's printed outputs, the differometor
  package (its builder and its solver), and this package;
* the rounding error of each solver on its own model (distance from ``truth_simulate``).

    python scripts/finesse_suite.py                      # all cases
    python scripts/finesse_suite.py voyager aligo fabry  # cases whose name contains a word
    python scripts/finesse_suite.py --list
    python scripts/finesse_suite.py --out results.json --markdown table.md

Needs Finesse 3 and the differometor package (``pip install finesse differometor``) in the
environment; neither is a dependency of this package.  ``tests/test_finesse.py`` runs a subset
as tests.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
import warnings

import numpy as np

QUANTITIES = ("carrier", "sidebands", "detector_power", "detector_signal", "noise", "sensitivity")
UIFO_BOUNDS = {
    "db": [0, 10],
    "angle": [-360, 360],
    "power": [0, 200],
    "tuning": [-360, 360],
    "mass": [0.01, 200],
    "length": [0.1, 4000],
    "reflectivity": [0, 1],
}


# --------------------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------------------
def fabry_perot(mode="space_modulation"):
    """A suspended Fabry-Perot cavity, slightly detuned, read out in transmission."""
    from differometor_fast.setups import Setup

    S = Setup()
    S.add("laser", "l0", power=10, phase=0)
    S.add("mirror", "m1", transmissivity=0.1, loss=1e-5, tuning=0)
    S.add("mirror", "m2", transmissivity=0.01, loss=1e-5, tuning=0.3)
    S.add("free_mass", "m1sus", mass=40, target="m1")
    S.add("free_mass", "m2sus", mass=40, target="m2")
    S.space("l0", "m1", length=1)
    S.space("m1", "m2", length=4000)
    S.add("frequency", "f", frequency=10)
    _signals(S, mode, {"m1_m2": 0}, ["l0"])
    S.add("qnoised", "noise", target="m2", port="right", direction="out")
    S.add("detector", "det", target="m2", port="right", direction="out")
    return S


def michelson(mode="space_modulation"):
    """A simple Michelson with suspended end mirrors and a dark-fringe offset."""
    from differometor_fast.setups import Setup

    S = Setup()
    S.add("laser", "l0", power=20, phase=0)
    S.add("beamsplitter", "bs", reflectivity=0.5, loss=0, alpha=45)
    S.add("mirror", "mx", transmissivity=1e-5, loss=1e-5, tuning=0)
    S.add("mirror", "my", transmissivity=1e-5, loss=1e-5, tuning=89.0)
    S.add("free_mass", "mxsus", mass=10, target="mx")
    S.add("free_mass", "mysus", mass=10, target="my")
    S.space("l0", "bs", length=1)
    S.space("bs", "mx", length=1000, source_port="right")
    S.space("bs", "my", length=1000.5, source_port="top")
    S.add("frequency", "f", frequency=10)
    _signals(S, mode, {"bs_mx": 0, "bs_my": 180}, ["l0"])
    S.add("qnoised", "noise", target="bs", port="bottom", direction="out")
    S.add("detector", "det", target="bs", port="bottom", direction="out")
    return S


def recycled_michelson(mode="space_modulation"):
    """A power-recycled Michelson with arm cavities-free arms, a dark-port readout and a
    squeezer behind a signal mirror."""
    from differometor_fast.setups import Setup

    S = Setup()
    S.add("laser", "l0", power=50, phase=0)
    S.add("mirror", "prm", transmissivity=0.05, loss=2e-5, tuning=90)
    S.add("beamsplitter", "bs", reflectivity=0.5, loss=1e-5, alpha=45)
    S.add("mirror", "mx", transmissivity=1e-5, loss=2e-5, tuning=90)
    S.add("mirror", "my", transmissivity=1e-5, loss=2e-5, tuning=0.02)
    S.add("mirror", "sm", transmissivity=0.3, loss=2e-5, tuning=30)
    S.add("squeezer", "sq", db=6, angle=40)
    for mirror, mass in (("prm", 5), ("mx", 20), ("my", 20), ("bs", 8), ("sm", 3)):
        S.add("free_mass", f"{mirror}sus", mass=mass, target=mirror)
    S.space("l0", "prm", length=2)
    S.space("prm", "bs", length=6)
    S.space("bs", "mx", length=3000, source_port="right")
    S.space("bs", "my", length=3000.2, source_port="top")
    S.space("bs", "sm", length=7, source_port="bottom")
    S.space("sq", "sm", length=1, target_port="right")
    S.add("frequency", "f", frequency=10)
    _signals(S, mode, {"bs_mx": 0, "bs_my": 180}, ["l0"])
    S.add("qnoised", "noise", target="sm", port="right", direction="out")
    S.add("detector", "det", target="sm", port="right", direction="out")
    return S


def _signals(S, mode, spaces, lasers):
    import jax.numpy as jnp

    for k, (space, phase) in enumerate(spaces.items() if mode == "space_modulation" else ()):
        S.add("signal", f"sig{k}", target=space, phase=phase)
    for laser in lasers if mode != "space_modulation" else ():
        if mode == "amplitude_modulation":
            S.add("signal", f"sig{laser}", target=f"{laser}_amplitude", amplitude=(f"{laser}_power", jnp.sqrt))
        else:
            S.add("signal", f"sig{laser}", target=f"{laser}_frequency")


def stock(name, mode):
    from differometor_fast import setups

    return getattr(setups, name)(mode)[0]


def voyager_without_squeezer(mode="space_modulation"):
    """Voyager with the squeezer taken out: the injection port of the isolator ``dbs2`` is
    open, and the vacuum that enters there is the one that reaches the dark port."""
    from differometor_fast.setups import Setup, voyager

    S, _ = voyager(mode)
    T = Setup()
    for name, node in S.nodes(data=True):
        if name == "sq":
            continue
        T._nodes[name] = copy.deepcopy(node)
    for source, target, edge in S.edges(data=True):
        if "sq" in (source, target):
            continue
        T._edges[(source, target)] = copy.deepcopy(edge)
    return T


def open_nothing(mode="space_modulation"):
    """A cavity whose output passes a ``nothing`` with an open port before the photodiode:
    the vacuum entering that port reflects off the cavity into the photodiode."""
    from differometor_fast.setups import Setup

    S = Setup()
    S.add("laser", "l0", power=2, phase=0)
    S.add("mirror", "m1", transmissivity=0.3, loss=1e-5, tuning=10)
    S.add("mirror", "m2", transmissivity=0.2, loss=1e-5, tuning=25)
    S.add("nothing", "out")
    S.add("free_mass", "m2sus", mass=1, target="m2")
    S.space("l0", "m1", length=1)
    S.space("m1", "m2", length=100)
    S.space("m2", "out", length=3)
    S.add("frequency", "f", frequency=10)
    _signals(S, mode, {"m1_m2": 0}, ["l0"])
    S.add("qnoised", "noise", target="out", port="right", direction="out")
    S.add("detector", "det", target="out", port="right", direction="out")
    return S


def refractive(mode="space_modulation"):
    """Refractive indices, a beamsplitter away from 45 degrees with a suspension, laser phases
    and a second laser: the conventions the stock setups do not exercise."""
    from differometor_fast.setups import Setup

    S = Setup()
    S.add("laser", "l0", power=5, phase=20)
    S.add("laser", "l1", power=0.3, phase=-70)
    S.add("mirror", "m1", transmissivity=0.2, loss=1e-4, tuning=12)
    S.add("beamsplitter", "bs", reflectivity=0.4, loss=1e-4, tuning=33, alpha=30)
    S.add("mirror", "mx", transmissivity=0.01, loss=1e-4, tuning=-48)
    S.add("mirror", "my", transmissivity=0.02, loss=1e-4, tuning=71)
    for mirror, mass in (("m1", 2), ("bs", 1), ("mx", 3), ("my", 0.5)):
        S.add("free_mass", f"{mirror}sus", mass=mass, target=mirror)
    S.space("l0", "m1", length=1)
    S.space("m1", "bs", length=5, refractive_index=1.45)
    S.space("bs", "mx", length=700, source_port="right", refractive_index=1.1)
    S.space("bs", "my", length=650, source_port="top", refractive_index=1.45)
    S.space("l1", "bs", length=2, target_port="bottom", refractive_index=1.1)
    S.add("frequency", "f", frequency=10)
    _signals(S, mode, {"bs_mx": 0, "bs_my": 180, "m1_bs": 45}, ["l0", "l1"])
    S.add("qnoised", "noise", target="mx", port="right", direction="out")
    S.add("detector", "det", target="mx", port="right", direction="out")
    return S


def uifo(size, seed, mode, design_seed=0):
    """A random UIFO topology (dfbench's ``UIFOProblem(size, topology_seed=seed)``) at a random
    design inside dfbench's bounds."""
    from differometor_fast import setups
    from differometor_fast.utils import set_value

    S, pairs, centers, boundaries = setups.uifo(
        size=size, mode="space_modulation", random=True, verbose=True, random_seed=seed
    )
    if mode != "space_modulation":
        S, _ = setups.uifo(size=size, mode=mode, centers=centers, boundaries=boundaries)
    pairs = setups.constrain_inter_grid_cell_spaces(pairs, list(UIFO_BOUNDS))
    rng = np.random.default_rng([seed, design_seed])
    for pair in pairs:
        group = pair if isinstance(pair[0], list) else [pair]
        low, high = UIFO_BOUNDS[group[0][1]]
        value = float(low + (high - low) * rng.uniform())
        for component, prop in group:
            set_value(component, prop, value, S)
    return S


def cases():
    out = {}
    modes = ("space_modulation", "amplitude_modulation", "frequency_modulation")
    short = {
        "space_modulation": "strain",
        "amplitude_modulation": "laser-amplitude",
        "frequency_modulation": "laser-frequency",
    }
    for builder in (fabry_perot, michelson, recycled_michelson):
        for mode in modes:
            out[f"{builder.__name__}/{short[mode]}"] = (lambda b=builder, m=mode: b(m), "geom:1:5000:7")
    for name in ("aligo", "voyager"):
        for mode in modes:
            out[f"{name}/{short[mode]}"] = (lambda n=name, m=mode: stock(n, m), "geom:5:5000:9")
    for size, seed in ((2, 3), (2, 11), (3, 1491006541), (3, 42), (3, 7)):
        for mode in modes:
            out[f"uifo{size}-{seed}/{short[mode]}"] = (lambda s=size, t=seed, m=mode: uifo(s, t, m), "geom:20:5000:5")
    out["probe-refractive/strain"] = (lambda: refractive("space_modulation"), "geom:1:5000:7")
    out["probe-refractive/laser-amplitude"] = (lambda: refractive("amplitude_modulation"), "geom:1:5000:7")
    out["probe-open-nothing/strain"] = (lambda: open_nothing("space_modulation"), "geom:1:5000:7")
    out["probe-voyager-no-squeezer/strain"] = (lambda: voyager_without_squeezer("space_modulation"), "geom:5:5000:9")
    return out


def grid(spec):
    kind, low, high, count = spec.split(":")
    return np.geomspace(float(low), float(high), int(count))


# --------------------------------------------------------------------------------------
# One case
# --------------------------------------------------------------------------------------
def run_case(name, builder, frequencies, truth=True):
    import functools
    import importlib

    import differometor_fast as dff
    from differometor_fast import finesse_reference as FR
    from differometor_fast import physics

    setup = builder()
    start = time.time()
    ref = FR.reference(setup, frequencies, matrices=True)
    exact = ref["exact"]
    row = dict(case=name, frequencies=[float(f) for f in frequencies], unknowns=int(ref["signal_matrix"].shape[-1]))
    row["finesse_noise_matrix_check"] = ref["noise_matrix_check"]
    row["differences"] = {
        k: (v if isinstance(v, int) else [list(p) for p in v]) for k, v in physics.differences(setup).items()
    }
    results = {"finesse": ref}
    builds = {}
    for mode, package in (("differometor", "differometor"), ("ours", None)):
        build = importlib.import_module("differometor.simulate").run_build_step if package else dff.run_build_step
        arrays, detectors, *_ = build(copy.deepcopy(setup), [("f", "frequency")], np.asarray(frequencies)[None])
        builds[mode] = (arrays, detectors)
        operator = FR.operator_deviations(FR.assemble(arrays, package=package), ref)
        row[f"operator_{mode}"] = {k: (list(v[:2]) if isinstance(v, tuple) else v) for k, v in operator.items()}
    results["differometor"] = FR.evaluate(setup, frequencies, arrays=builds["differometor"], package="differometor")
    results["ours"] = FR.evaluate(setup, frequencies, arrays=builds["ours"])
    row["vs_finesse"] = {key: FR.deviations(result, exact) for key, result in results.items()}
    if truth:
        for mode, package in (("differometor", "differometor"), ("ours", None)):
            exact_model = FR.evaluate(
                setup, frequencies, simulate=functools.partial(FR.truth_simulate, package), arrays=builds[mode]
            )
            row.setdefault("vs_truth", {})[mode] = FR.deviations(results[mode], exact_model)
            row["vs_finesse"][f"truth_{mode}"] = FR.deviations(exact_model, exact)
    row["seconds"] = time.time() - start
    return row


RECORDED = (
    "fabry_perot/strain",
    "michelson/laser-amplitude",
    "recycled_michelson/strain",
    "recycled_michelson/laser-amplitude",
    "probe-refractive/strain",
    "probe-open-nothing/strain",
    "probe-voyager-no-squeezer/strain",
    "aligo/strain",
    "aligo/laser-amplitude",
    "voyager/strain",
    "uifo2-3/strain",
)


def record(path, names=RECORDED, points=4):
    """Write Finesse's values (its own matrices solved in extended precision) for a few cases
    to ``path``: ``tests/test_physics.py`` checks the builds against them in an environment
    without Finesse."""
    from differometor_fast import finesse_reference as FR

    known = cases()
    out = {}
    for name in names:
        builder, spec = known[name]
        frequencies = grid(spec)
        frequencies = np.geomspace(frequencies[0], frequencies[-1], points)
        exact = FR.reference(builder(), frequencies)["exact"]
        out[name] = dict(
            frequencies=[float(f) for f in frequencies],
            detector_power=[float(v) for v in exact["detector_power"]],
            detector_signal=[[float(abs(v)) for v in row] for row in exact["detector_signal"]],
            noise=[[float(v) for v in row] for row in exact["noise"]],
        )
        print(name, flush=True)
    with open(path, "w") as handle:
        json.dump(dict(finesse="3.0.2", cases=out), handle, indent=1)


def markdown(rows):
    lines = [
        "| setup | quantity | Finesse printed | differometor 0.0.5 | this package |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        for quantity in QUANTITIES:
            if quantity not in row["vs_finesse"]["differometor"]:
                continue
            cells = [f"{row['vs_finesse'][key][quantity]:.1e}" for key in ("finesse", "differometor", "ours")]
            lines.append(f"| {row['case']} | {quantity} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("words", nargs="*", help="run the cases whose name contains one of these")
    parser.add_argument("--list", action="store_true")
    parser.add_argument(
        "--no-truth", action="store_true", help="skip the extended-precision runs of differometor's model"
    )
    parser.add_argument("--out", default="")
    parser.add_argument("--markdown", default="")
    parser.add_argument("--record", default="", help="write Finesse's values for the recorded cases to this JSON")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    if args.record:
        record(args.record)
        return
    selected = {k: v for k, v in cases().items() if not args.words or any(w in k for w in args.words)}
    if args.list:
        print("\n".join(selected))
        return
    rows = []
    for name, (builder, spec) in selected.items():
        try:
            row = run_case(name, builder, grid(spec), truth=not args.no_truth)
        except Exception as error:  # noqa: BLE001  (a case that cannot run is a finding)
            row = dict(case=name, error=f"{type(error).__name__}: {error}")
        rows.append(row)
        print(json.dumps(row), flush=True)
        if args.out:
            with open(args.out, "w") as handle:
                json.dump(rows, handle, indent=1)
    good = [row for row in rows if "error" not in row]
    if args.markdown:
        with open(args.markdown, "w") as handle:
            handle.write(markdown(good) + "\n")


if __name__ == "__main__":
    main()
