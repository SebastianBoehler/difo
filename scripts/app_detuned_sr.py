"""Application pilot: retune aLIGO's signal recycling for a kHz band with each simulator.

A public design task (no external data): starting from ``setups.aligo()``, choose the signal-
recycling mirror reflectivity and tuning, the squeezing angle, the PRM and the two ITM
reflectivities to minimise the mean log quantum-noise-limited strain sensitivity over a band
(default 1-4 kHz, the neutron-star post-merger band that detuned signal recycling targets).
Every tool runs the same multistart L-BFGS-B (SciPy) from the same seeded starts in the unit
box; only the source of the value and gradient differs:

* ``difo``          native adjoint gradient (``difo.value_and_grad``)
* ``differometor``  ``jax.jit(jax.value_and_grad(...))`` of differometor 0.0.5
* ``difo-fd``       difo values with forward differences (N + 1 evaluations per gradient), the
                    gradient a non-differentiable simulator such as Finesse 3 provides

Each tool runs in its own process (``--tool``); ``--all`` runs the three and writes one JSON.
The JSON keeps every start's trace (wall time, best value, evaluations), so the time to reach a
given value is read off afterwards. Finesse itself is not run here; its forward-difference
cost is projected from the evaluation count and a measured warm Finesse evaluation time
(``--finesse-eval-ms``, default 10.2 ms: aLIGO, 100 frequencies, docs/benchmarks.md).

Not modelled: optical-spring stability, thermal and other classical noise, control loops.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

PAIRS = [
    ("srm", "reflectivity"),
    ("srm", "tuning"),
    ("sq1", "angle"),
    ("prm", "reflectivity"),
    ("itmx", "reflectivity"),
    ("itmy", "reflectivity"),
]
BOUNDS = np.array([(0.5, 0.99), (-180.0, 0.0), (0.0, 180.0), (0.9, 0.99), (0.98, 0.995), (0.98, 0.995)])
if os.environ.get("APP_FIX_ITM") == "1":  # keep the arm cavities (a facility constraint) at aLIGO's values
    PAIRS, BOUNDS = PAIRS[:4], BOUNDS[:4]


def starts(count, seed):
    """Seeded starts in the unit box; start 0 is the stock aLIGO design (filled in later)."""
    return np.random.default_rng(seed).uniform(size=(count, len(PAIRS)))


def to_x(u):
    return BOUNDS[:, 0] + np.clip(u, 0, 1) * (BOUNDS[:, 1] - BOUNDS[:, 0])


def to_u(x):
    return (x - BOUNDS[:, 0]) / (BOUNDS[:, 1] - BOUNDS[:, 0])


def build(df, band, points):
    setup, _ = df.setups.aligo()
    values = np.logspace(np.log10(band[0]), np.log10(band[1]), points)[None]
    if "jax" in sys.modules:
        values = sys.modules["jax"].numpy.asarray(values)
    arrays, ports, *_ = df.run_build_step(setup, [("f", "frequency")], values, PAIRS)
    arrays.pop("optimized_parameters", None)
    where = np.asarray(arrays["optimized_value_indices"])
    x0 = np.zeros(int(where.max()) + 1)
    x0[where] = np.asarray(arrays["parameters"])[0, np.asarray(arrays["optimized_parameter_indices"])].real
    return arrays, np.asarray(ports).ravel(), x0


def objective(tool, band, points):
    """``(value_and_grad(x), value(x), x0)`` for one tool, physical parameters ``x``."""
    if tool == "differometor":
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        import differometor as df

        arrays, ports, x0 = build(df, band, points)
        n = arrays["carrier_matrix"].shape[0]
        index = ports % n
        sidebands = np.concatenate((index, index + n))

        def loss(x):
            carrier, signal, noise = df.simulate(x, **arrays)
            detected = df.signal_detector(carrier[index], signal[sidebands])
            return jnp.mean(jnp.log(noise.reshape(-1, detected.shape[-1])[0] / jnp.abs(detected[0])))

        vg = jax.jit(jax.value_and_grad(loss))
        val = jax.jit(loss)

        def value_and_grad(x):
            v, g = vg(jnp.asarray(x))
            return float(v), np.asarray(g)

        return value_and_grad, lambda x: float(val(jnp.asarray(x))), x0

    import difo as df

    arrays, ports, x0 = build(df, band, points)
    loss = df.losses.MeanLogSensitivity(ports)

    def value_and_grad(x):
        v, g = df.value_and_grad(loss, np.asarray(x, float), arrays)
        return float(v), np.asarray(g)

    def value(x):
        carrier, signal, noise = df.host.simulate(np.asarray(x, float), arrays)
        return float(loss(carrier, signal, noise)[0])

    return value_and_grad, value, x0


def run_tool(args):
    from scipy.optimize import minimize

    t_start = time.perf_counter()
    value_and_grad, value, x0 = objective(args.tool, args.band, args.points)
    v0, g0 = value_and_grad(x0)  # first result (and compilation for differometor)
    t_first = time.perf_counter() - t_start
    scale = BOUNDS[:, 1] - BOUNDS[:, 0]
    U = starts(args.starts, args.seed)
    U[0] = to_u(x0)
    calls = dict(sim=0)
    trace, best = [], [np.inf]

    def record(f):
        best[0] = min(best[0], f)
        trace.append((time.perf_counter() - t_start, best[0], calls["sim"]))

    def fun(u):
        x = to_x(u)
        if args.tool == "difo-fd":
            f = value(x)
            calls["sim"] += 1
            g = np.empty_like(u)
            for i in range(u.size):  # forward differences in the unit box
                up = u.copy()
                up[i] = up[i] + args.fd_step if up[i] + args.fd_step <= 1 else up[i] - args.fd_step
                g[i] = (value(to_x(up)) - f) / (up[i] - u[i])
                calls["sim"] += 1
            record(f)
            return f, g
        f, gx = value_and_grad(x)
        calls["sim"] += 1
        record(f)
        return f, gx * scale

    runs = []
    for k, u in enumerate(U):
        t0 = time.perf_counter()
        res = minimize(
            fun,
            u,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, 1)] * u.size,
            options=dict(maxiter=args.maxiter, ftol=1e-12, gtol=1e-9),
        )
        runs.append(
            dict(
                start=k,
                f=float(res.fun),
                x=to_x(res.x).tolist(),
                nit=int(res.nit),
                nfev=int(res.nfev),
                seconds=time.perf_counter() - t0,
                message=str(res.message),
            )
        )
    return dict(
        tool=args.tool,
        band=args.band,
        points=args.points,
        pairs=PAIRS,
        bounds=BOUNDS.tolist(),
        x0=x0.tolist(),
        f0=v0,
        grad0=np.asarray(g0).tolist(),
        first_result_s=t_first,
        total_s=time.perf_counter() - t_start,
        simulator_calls=calls["sim"],
        best=float(min(r["f"] for r in runs)),
        runs=runs,
        trace=trace,
    )


def gradient_check(args):
    """Adjoint gradient against central differences in each coordinate (difo only)."""
    value_and_grad, value, x0 = objective("difo", args.band, args.points)
    _, g = value_and_grad(x0)
    out = []
    for i in range(x0.size):
        h = 1e-6 * (BOUNDS[i, 1] - BOUNDS[i, 0])
        e = np.zeros_like(x0)
        e[i] = h
        out.append(((value(x0 + e) - value(x0 - e)) / (2 * h), float(g[i])))
    return out


def summarize(results, finesse_ms):
    best = min(r["best"] for r in results.values())
    lines = [f"global best mean ln sensitivity: {best:.6f}"]
    for tool, r in results.items():
        hit = next((t for t, b, _ in r["trace"] if b <= best + 1e-3), None)
        line = (
            f"{tool:13s} best {r['best']:.6f}  total {r['total_s']:.2f} s  first {r['first_result_s']:.2f} s  "
            f"calls {r['simulator_calls']}  time to best+1e-3 {hit if hit is None else round(hit, 2)} s"
        )
        if tool == "difo-fd":
            line += f"  projected Finesse FD {r['simulator_calls'] * finesse_ms / 1e3:.1f} s"
        lines.append(line)
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tool", choices=("difo", "differometor", "difo-fd"))
    p.add_argument("--all", action="store_true", help="run every tool in its own process")
    p.add_argument("--check", action="store_true", help="adjoint vs central differences at the stock design")
    p.add_argument("--band", type=float, nargs=2, default=(1000.0, 4000.0))
    p.add_argument("--points", type=int, default=100)
    p.add_argument("--starts", type=int, default=16)
    p.add_argument("--maxiter", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fd-step", type=float, default=1e-6)
    p.add_argument("--finesse-eval-ms", type=float, default=10.2)
    p.add_argument("--out", default="app_detuned_sr.json")
    p.add_argument("--fix-itm", action="store_true", help="optimise SRM, squeezing angle and PRM only")
    args = p.parse_args()
    if args.fix_itm and os.environ.get("APP_FIX_ITM") != "1":
        os.environ["APP_FIX_ITM"] = "1"
        os.execv(sys.executable, [sys.executable, *sys.argv])
    if args.check:
        for i, (fd, ad) in enumerate(gradient_check(args)):
            print(PAIRS[i], f"central {fd:+.9e}  adjoint {ad:+.9e}  rel {abs(fd - ad) / max(abs(ad), 1e-300):.1e}")
        return
    if args.tool:
        print(json.dumps(run_tool(args)))
        return
    results = {}
    for tool in ("difo", "differometor", "difo-fd"):
        cmd = [
            sys.executable,
            __file__,
            "--tool",
            tool,
            "--band",
            *map(str, args.band),
            "--points",
            str(args.points),
            "--starts",
            str(args.starts),
            "--maxiter",
            str(args.maxiter),
            "--seed",
            str(args.seed),
            "--fd-step",
            str(args.fd_step),
        ]
        out = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ), check=True)
        results[tool] = json.loads(out.stdout.strip().splitlines()[-1])
        print(tool, "done", round(results[tool]["total_s"], 2), "s", file=sys.stderr)
    meta = dict(
        machine=platform.platform(),
        processor=platform.processor(),
        python=platform.python_version(),
        finesse_eval_ms=args.finesse_eval_ms,
        date=time.strftime("%Y-%m-%d"),
    )
    with open(args.out, "w") as fh:
        json.dump(dict(meta=meta, results=results), fh)
    print(summarize(results, args.finesse_eval_ms))


if __name__ == "__main__":
    main()
