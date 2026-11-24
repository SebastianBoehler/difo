"""Accuracy matrix: every engine of difo against the extended-precision truth of its model.

For each case (``compare_cases.CASES`` plus the ill-conditioned extras below) and grid size,
the engines a user can reach are run through the public paths:

* ``native``: the C++ kernel (the default for concrete calls; ``difo.value_and_grad``);
* ``numpy``: the NumPy host kernel (what runs without the compiled kernel);
* ``jax``: the JAX engine (``configure(profile="jax")``; ``jax.grad`` for the gradient).

and compared with ``accuracy_truth.TruthContext`` (the same float64 systems solved to their
correctly rounded solution). Quantities: detector power, demodulated signal at each detector,
quantum noise, quantum-noise-limited sensitivity (balanced homodyne: difference of two
detectors), and the gradient of the mean log sensitivity. Each entry is the largest relative
error over the sweep (``|a - b| / |b|``); the gradient is normwise (``|g - g*| / |g*|``).

    python scripts/accuracy_matrix.py --points 100 --out results.json [--cases ...] [--engines ...]
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import warnings
from contextlib import contextmanager

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import compare_cases as C  # noqa: E402

import difo  # noqa: E402
from difo import _entries, _fused, _host, setups  # noqa: E402

# ill-conditioned extras: (base case, override of the sweep or the design)
EXTRAS = {
    # Voyager at its 0° beamsplitter-tuning resonance (signal-matrix condition ~1e17)
    "voyager-tuning0": ("voyager-tuning", dict(tuning=[0.0, 1e-3, 0.25])),
    # a weak UIFO topology on GraviTune's 4-8 Hz grid
    "uifo3-weak-4_8": ("uifo3", dict(seed=2140138500, band=(4.0, 8.0))),
    # a saturated design: half of the UIFO parameters pushed to their bounds
    "uifo3-saturated": ("uifo3", dict(saturate=1428616627)),
}
ENGINES = ("native", "numpy", "jax")
QUANTITIES = ("power", "signal", "noise", "sensitivity", "gradient")


# ------------------------------------------------------------------------------- cases
def build(case, points, only=None):
    """``(arrays, ports, x0)`` of a case on a grid of ``points`` (a carrier sweep: only its
    value ``only``, when given)."""
    base, extra = EXTRAS.get(case, (case, {}))
    if "seed" in extra or "saturate" in extra:
        setup, pairs = C.uifo(setups, 3, extra.get("seed", 2))
    else:
        setup, pairs = C.make(base, setups)
    if base.endswith("-tuning"):
        changing = [("bs", "tuning")]
        values = np.asarray(extra.get("tuning", np.linspace(0.0, 1.0, points)), float)[None]
        if only is not None:
            values = values[:, only : only + 1]
    else:
        changing, values = C.sweep(base, points)
        if "band" in extra:
            values = np.logspace(*np.log10(extra["band"]), points)[None]
    arrays, ports, *_ = difo.run_build_step(setup, changing, values, pairs)
    arrays.pop("optimized_parameters", None)
    x0 = np.asarray(difo.dropin.initial_parameters(arrays), float)
    if "saturate" in extra:
        rng = np.random.default_rng(extra["saturate"])
        lo, hi = (np.array([C.UIFO_BOUNDS[p][k] for p in C.properties(pairs)], float) for k in (0, 1))
        # as dfbench's saturated points: half of the logits at +-15...27, i.e. values within
        # 1e-7...1e-12 of a bound; laser powers stay at the top so the readout is lit
        z = rng.uniform(15, 27, x0.size) * rng.choice([-1, 1], x0.size)
        z = np.where(np.array([p == "power" for p in C.properties(pairs)]), np.abs(z), z)
        edge = lo + (hi - lo) / (1 + np.exp(-z))
        x0 = np.where(rng.random(x0.size) < 0.5, edge, x0)
    return arrays, np.asarray(ports).ravel(), x0


@contextmanager
def numpy_engine():
    """Plan ``_fused.Context`` on the NumPy kernel even when the compiled one exists."""
    original = _fused._native_supported
    _fused._native_supported = lambda a: False
    try:
        yield
    finally:
        _fused._native_supported = original


def _numpy_applicable(arrays):
    with numpy_engine():
        return _fused.applicable(arrays)


def fresh(arrays):
    """A copy with new array objects (engines cache plans by array identity)."""
    return {k: (copy.deepcopy(v) if not isinstance(v, np.ndarray) else v.copy()) for k, v in arrays.items()}


# ------------------------------------------------------------------------------- readout
def readout(carrier, signal, noise, ports):
    """``(power (D, C), signal (D, K), noise (Q, K), sensitivity (K,))`` of one result; the
    sensitivity's transfer function (a balanced readout: the difference of two photodiodes)
    as ``difo.losses.MeanLogSensitivity`` of the difo under test computes it."""
    carrier, signal, noise = (np.asarray(v) for v in (carrier, signal, noise))
    n = carrier.shape[0]
    idx = ports % n
    fields = carrier[idx]  # (D, C)
    detected = np.conj(fields) * signal[idx] + fields * signal[n + idx]
    noise = noise.reshape(-1, detected.shape[-1])
    loss = mls(ports)
    transfer = np.abs(loss._readout(carrier, signal, noise.reshape(-1))[3])
    return 0.5 * np.abs(fields) ** 2, detected, noise, noise[0] / transfer


def mls(ports):
    return difo.losses.MeanLogSensitivity(ports)


# ------------------------------------------------------------------------------- engines
def run_host(arrays, x, ports, *, numpy=False, truth=False):
    """Outputs and gradient through ``_host`` (``difo.simulate`` / ``difo.value_and_grad``)."""
    a = fresh(arrays)
    _host.clear()
    if truth:
        import accuracy_truth as T  # needs this tree's difo; the engines run on any difo

        front = _host.Front.__new__(_host.Front)
        with numpy_engine():
            _host.Front.__init__(front, a)
        with _entries.host_analysis():
            front.context = T.TruthContext(a)
        _host._FRONTS[_host._key(a)] = (front, tuple(a.values()))
    if numpy or truth:
        with numpy_engine():  # what ``difo.simulate`` runs without the compiled kernel
            outputs = _host.simulate(x, a)
            value, grad = difo.value_and_grad(mls(ports), x, a)
    else:
        outputs = difo.simulate(x, **a)
        value, grad = difo.value_and_grad(mls(ports), x, a)
    context = _host.front(a).context
    info = dict(native=context._native is not None)
    if truth:
        info.update(steps_max=int(max(s for s, _ in context.steps)), resolution=float(max([0.0, *context.unconverged])))
    _host.clear()
    return outputs, float(value), np.asarray(grad), info


def run_jax(arrays, x, ports):
    import jax
    import jax.numpy as jnp

    difo.configure(profile="jax")
    try:
        a = fresh(arrays)
        n = int(np.asarray(a["carrier_matrix"]).shape[0])
        idx = jnp.asarray(ports % n)

        def outputs(x):
            return difo.simulate(x, **a)

        def loss(x):
            carrier, signal, noise = outputs(x)
            fields = carrier[idx]
            detected = jnp.conj(fields) * signal[idx] + fields * signal[n + idx]
            transfer = detected[0] - detected[1] if len(ports) == 2 else detected[0]
            spectrum = noise.reshape(-1, detected.shape[-1])[0]
            return jnp.mean(jnp.log(spectrum / jnp.abs(transfer)))

        out = jax.jit(outputs)(jnp.asarray(x))
        value, grad = jax.jit(jax.value_and_grad(loss))(jnp.asarray(x))
        return [np.asarray(v) for v in out], float(value), np.asarray(grad), dict(engine=difo._profile._profile)
    finally:
        difo.configure(profile="default")


# ------------------------------------------------------------------------------- compare
def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.abs(a - b) / np.abs(b)
    r = np.where((b == 0) & (a == 0), 0.0, r)
    return float(np.max(r)) if r.size else 0.0


def errors(result, truth, ports):
    (out, value, grad, _), (tout, tvalue, tgrad, _) = result, truth
    got, ref = readout(*out, ports), readout(*tout, ports)
    row = {q: rel(g, r) for q, g, r in zip(QUANTITIES[:4], got, ref)}
    row["loss"] = abs(value - tvalue) / abs(tvalue)
    row["gradient"] = float(np.linalg.norm(grad - tgrad) / np.linalg.norm(tgrad))
    return row


def cached_truth(case, points, arrays, ports, x0, folder):
    """The truth of a case, from ``folder`` when it was computed before (same design)."""
    path = os.path.join(folder, f"truth-{case}@{points}.npz") if folder else ""
    if path and os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        if np.array_equal(z["x"], x0):
            info = json.loads(str(z["info"]))
            return [z["carrier"], z["signal"], z["noise"]], float(z["value"]), z["grad"], info
    t0 = time.perf_counter()
    sweep = int(np.shape(arrays["carrier_changing_values"])[1])
    if sweep == 1:
        truth = run_host(arrays, x0, ports, truth=True)
    else:  # the NumPy kernel solves one carrier point: one truth per point
        parts = [run_host(build(case, points, only=k)[0], x0, ports, truth=True) for k in range(sweep)]
        outputs = [np.concatenate([np.atleast_1d(p[0][i]) for p in parts], -1) for i in range(3)]
        info = dict(steps_max=max(p[3]["steps_max"] for p in parts), resolution=max(p[3]["resolution"] for p in parts))
        truth = (outputs, float(np.mean([p[1] for p in parts])), np.mean([p[2] for p in parts], axis=0), info)
    truth[3]["seconds"] = time.perf_counter() - t0
    if path:
        os.makedirs(folder, exist_ok=True)
        (carrier, signal, noise), value, grad, info = truth
        np.savez(path, x=x0, carrier=carrier, signal=signal, noise=noise, value=value, grad=grad, info=json.dumps(info))
    return truth


def conditioning(arrays, ports, x0, samples=8, seed=0):
    """The largest relative change of each quantity when every optimized value moves by one
    unit in the last place (random signs; ``samples`` draws), through ``difo.simulate`` and
    ``difo.value_and_grad``: how precisely the inputs determine the outputs. A float64
    result is as accurate as the problem allows once its error is below this."""
    rng = np.random.default_rng(seed)
    a = fresh(arrays)
    base = readout(*difo.simulate(x0, **a), ports)
    grad = np.asarray(difo.value_and_grad(mls(ports), x0, a)[1])
    worst = dict.fromkeys(QUANTITIES, 0.0)
    for _ in range(samples):
        x = x0 * (1 + np.finfo(float).eps * rng.choice([-1.0, 1.0], x0.size))
        out = readout(*difo.simulate(x, **a), ports)
        g = np.asarray(difo.value_and_grad(mls(ports), x, a)[1])
        for q, o, b in zip(QUANTITIES, out, base):
            worst[q] = max(worst[q], rel(o, b))
        worst["gradient"] = max(worst["gradient"], float(np.linalg.norm(g - grad) / np.linalg.norm(grad)))
    _host.clear()
    return worst


def record(path, results, truths):
    """The truth values and achieved errors of the cases at one grid, for the regression tests
    (``tests/test_accuracy.py``); complex arrays as ``[real, imag]``."""

    def plain(v):
        v = np.asarray(v)
        return [v.real.tolist(), v.imag.tolist()] if np.iscomplexobj(v) else v.tolist()

    out = {}
    for key, entry in results.items():
        (outputs, value, grad, _), ports, x0 = truths[key]
        power, signal, noise, sens = readout(*outputs, ports)
        out[key] = dict(
            case=entry["case"],
            points=entry["points"],
            x0=plain(x0),
            truth=dict(power=plain(power), signal=plain(signal), noise=plain(noise), sensitivity=plain(sens)),
            loss=value,
            gradient=plain(grad),
            conditioning=entry.get("conditioning"),
            errors={
                e: {q: entry[e].get(q) for q in (*QUANTITIES, "loss")}
                for e in ENGINES
                if e in entry and "error" not in entry[e] and "skipped" not in entry[e]
            },
        )
    import platform

    out = dict(platform=f"{sys.platform}-{platform.machine()}", cases=out)
    with open(path, "w") as handle:
        json.dump(out, handle, indent=1)


def run_case(case, points, engines, folder="", with_conditioning=False, truths=None):
    arrays, ports, x0 = build(case, points)
    truth = cached_truth(case, points, arrays, ports, x0, folder)
    if truths is not None:
        truths[f"{case}@{points}"] = (truth, ports, x0)
    entry = dict(case=case, points=points, truth=truth[3])
    if with_conditioning:
        entry["conditioning"] = conditioning(arrays, ports, x0)
    for engine in engines:
        try:
            if engine == "jax":
                result = run_jax(arrays, x0, ports)
            elif engine == "numpy" and not _numpy_applicable(arrays):
                entry[engine] = dict(skipped="carrier sweep: without the kernel difo runs the JAX engine")
                continue
            else:
                result = run_host(arrays, x0, ports, numpy=engine == "numpy")
            entry[engine] = dict(errors(result, truth, ports), **result[3])
        except Exception as exc:  # noqa: BLE001
            entry[engine] = dict(error=f"{type(exc).__name__}: {exc}")
    return entry


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--points", type=int, nargs="+", default=[100])
    ap.add_argument("--cases", nargs="*", default=[c for c in C.CASES] + list(EXTRAS))
    ap.add_argument("--engines", nargs="*", default=list(ENGINES))
    ap.add_argument("--out", default="")
    ap.add_argument("--truth", default="", help="folder that caches the truth of each case")
    ap.add_argument("--conditioning", action="store_true", help="also the 1-ulp input sensitivity")
    ap.add_argument("--record", default="", help="write truth values and errors for the tests")
    args = ap.parse_args()
    truths = {} if args.record else None
    results = json.load(open(args.out)) if args.out and os.path.exists(args.out) else {}
    for points in args.points:
        for case in args.cases:
            if case in EXTRAS and points != args.points[0]:
                continue  # the extras have a fixed sweep
            entry = run_case(case, points, args.engines, args.truth, args.conditioning, truths)
            results[f"{case}@{points}"] = entry
            short = {
                e: {q: f"{entry[e].get(q, float('nan')):.1e}" for q in QUANTITIES}
                for e in args.engines
                if "skipped" not in entry[e] and "error" not in entry[e]
            }
            print(case, points, json.dumps(short), json.dumps(entry["truth"]), flush=True)
            if args.out:
                with open(args.out, "w") as handle:
                    json.dump(results, handle, indent=1)
    if args.record:
        record(args.record, {k: v for k, v in results.items() if k in truths}, truths)


if __name__ == "__main__":
    main()
