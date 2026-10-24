"""Parity harness (CPU or GPU): the fast engine vs the refined reference vs differometor.

Per topology, one ``jit(value_and_grad)`` per implementation, in bounded x; the z-space
(dfbench sigmoid) gradient is reported too.  Points per topology:
  rand*   z ~ N(0, 2^2)
  edge*   half the coordinates z ~ N(0, 2^2), the rest +-U(15, 27) (saturated / near-resonance)
  design* optional: bounded design vectors from a JSONL file with fields
          {"topology_seed", "task", "best_bounded", "best"} (none are shipped with this repo)
Implementations:
  ref     differometor 0.0.5 (UIFOProblem._eval_core)
  refin   differometor + 3 float64 refinement steps on every dense solve (the yardstick)
  fast    the default engine (root LU, carrier refine 3, core refine 2), per point
  fastb   the default engine through vmap over all points of a topology (the optimizer path)
  plain   root LU with carrier refine 3 and no core refinement (diagnostic)
  dense   the dense-LU fallback (with the default refinement)
  jointb  the default engine with joint component evaluation (``joint_entries=True``), vmap
  noshare the default engine with trace sharing off (``shared_traces=False``)
  scatter / scatterb  the in-place ("scatter") sparse-LU level form (the CPU default since
          2026-10-24), per point / vmap
  sharecb one carrier solve for all three setups (``share_carrier``, default since 2026-10-24), vmap
  leanb   scatter + share_carrier, vmap
  legacyb the default before 2026-10-24 (concat level form, one carrier solve per setup), vmap
Also recorded: the conditioning floor (refin at x * (1 +- eps)) and static-pivot health.
``--grid`` runs on another frequency grid (``differometor_fast.grids``; the fast cores are
built with allow_unverified=True so unregistered grids can be checked); ``--screen`` also
runs the build-time health screen per topology (what ``kind="auto"`` would decide).

    python scripts/parity.py --random-seeds 50 --out results_parity.jsonl
    python scripts/parity.py --grid gravitune:4_8 --screen --out results_parity_4_8.jsonl
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import time
import zlib

import jax
import jax.numpy as jnp
import numpy as np

import differometor_fast as dff
from differometor_fast import reference as R
from differometor_fast.health import pivot_health

GROUPS = ("hard", "soft", "detector")
TOL_LOSS, TOL_GRAD = 1e-12, 1e-9
CORES = {"fast": dict(kind="root"), "fastb": dict(kind="root"), "plain": dict(kind="root", core_refine=0),
         "dense": dict(kind="dense"), "jointb": dict(kind="root", joint_entries=True),
         "noshare": dict(kind="root", shared_traces=False), "scatter": dict(kind="root", level_mode="scatter"),
         "scatterb": dict(kind="root", level_mode="scatter"), "sharecb": dict(kind="root", share_carrier=True),
         "leanb": dict(kind="root", level_mode="scatter", share_carrier=True),
         "legacyb": dict(kind="root", share_carrier=False)}  # + concat on CPU (x_functions)
BATCHED = ("fastb", "jointb", "scatterb", "sharecb", "leanb", "legacyb")


def x_functions(prob, impls):
    fns = {}
    for name in impls:
        kw = dict(CORES.get(name, {}))
        if name == "legacyb" and jax.default_backend() == "cpu":
            kw["level_mode"] = "concat"  # the CPU default before 2026-10-24 (GPU: elementwise, unchanged)
        core = {"ref": lambda: R.differometor_eval_core(prob), "refin": lambda: R.refined_eval_core(prob)}.get(
            name, lambda: dff.make_eval_core(prob, allow_unverified=True, **kw))()
        vg = jax.value_and_grad(R.objective_x(prob, core), has_aux=True)
        fns[name] = jax.jit(jax.vmap(vg)) if name in BATCHED else jax.jit(vg)
    return fns


def dxdz(x, bounds):
    lo, hi = np.asarray(bounds[0]), np.asarray(bounds[1])
    s = np.clip((np.asarray(x) - lo) / (hi - lo), 0.0, 1.0)
    return (hi - lo) * s * (1 - s)


def logit_x(z, bounds):
    from differometor.utils import sigmoid_bounding
    return np.asarray(sigmoid_bounding(jnp.asarray(z), jnp.asarray(bounds)))


def _rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    nb = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / nb) if nb > 0 else float(np.linalg.norm(a - b))


def compare(a, b, jac):
    (la, aa), ga = a
    (lb, ab), gb = b
    ga, gb = np.asarray(ga), np.asarray(gb)
    pw = max(float(np.max(np.abs(np.asarray(aa["power_values"][g]) - np.asarray(ab["power_values"][g]))
                       / np.maximum(np.abs(np.asarray(ab["power_values"][g])), 1e-300), initial=0.0)) for g in GROUPS)
    return dict(loss_rel=float(abs(float(la) - float(lb)) / max(abs(float(lb)), 1e-300)),
                grad_rel=_rel(ga, gb), gradz_rel=_rel(ga * jac, gb * jac), powers_rel=pw,
                violations_abs=float(np.max(np.abs(np.asarray(aa["violations"]) - np.asarray(ab["violations"])), initial=0.0)),
                feasible_equal=bool(aa["is_feasible"] == ab["is_feasible"]),
                finite=bool(np.isfinite(float(la)) and np.all(np.isfinite(ga))))


def points_for(seed, prob, n_rand, n_edge, designs):
    rng = np.random.default_rng(seed % 2**32)
    pts = [(f"rand{k}", logit_x(rng.normal(0, 2, prob.n_params), prob.bounds), None) for k in range(n_rand)]
    for k in range(n_edge):
        z = rng.normal(0, 2, prob.n_params)
        m = rng.random(prob.n_params) < 0.5
        z[m] = rng.choice([-1, 1], m.sum()) * rng.uniform(15, 27, m.sum())
        pts.append((f"edge{k}", logit_x(z, prob.bounds), None))
    pts += [(f"design:{d['task']}", np.asarray(d["best_bounded"], float), d.get("best")) for d in designs]
    return pts


def run_topology(seed, n_rand, n_edge, designs, impls, grid=dff.grids.DEFAULT_GRID, screen=False):
    import warnings
    t0 = time.perf_counter()
    prob = dff.make_uifo_problem(grid, size=3, topology_seed=seed)
    share = dff.can_share_core(prob)
    rep = None
    if screen:
        from differometor_fast.health import screen as health_screen
        rep = health_screen(prob)
    warnings.filterwarnings("ignore", message="differometor_fast is verified")
    fns = x_functions(prob, impls)
    health = jax.jit(pivot_health(prob))
    t_build = time.perf_counter() - t0
    pts = points_for(seed, prob, n_rand, n_edge, designs)
    xs_all = jnp.asarray(np.stack([p[1] for p in pts]))
    batched = {k: jax.device_get(fns[k](xs_all)) for k in BATCHED if k in fns}
    rows = []
    for i_pt, (tag, x, best) in enumerate(pts):
        x = jnp.asarray(x)
        jac = dxdz(x, prob.bounds)
        t1 = time.perf_counter()
        out = {k: jax.device_get(f(x)) for k, f in fns.items() if k not in BATCHED}
        for k, res in batched.items():
            out[k] = jax.tree_util.tree_map(lambda v: v[i_pt], res)
        lo, hi = np.asarray(prob.bounds[0]), np.asarray(prob.bounds[1])
        s = np.clip((np.asarray(x) - lo) / (hi - lo), 1e-300, 1 - 1e-16)
        h = jax.device_get(health(jnp.asarray(np.log(s) - np.log1p(-s))))
        row = dict(seed=seed, point=tag, grid=grid, n_params=prob.n_params, share_core=bool(share),
                   homodyne=bool(prob._homodyne), eval_s=time.perf_counter() - t1)
        if rep is not None:
            row.update({f"screen.{k}": rep[k] for k in ("ok", "max_growth", "backward", "min_rel_pivot")})
        if "ref" in out:
            row.update(loss_ref=float(out["ref"][0][0]), feasible_ref=bool(out["ref"][0][1]["is_feasible"]))
        if best is not None and "ref" in out:
            row.update(best_logged=float(best), ref_vs_logged_abs=abs(float(out["ref"][0][0]) - float(best)))
        row.update({f"pivot.{k}": [float(v[0]), float(v[1])] for k, v in h.items()})
        if "refin" in fns:  # conditioning floor: a 1-ulp relative input perturbation
            sgn = np.random.default_rng(zlib.crc32(f"{seed}:{tag}".encode())).choice([-1.0, 1.0], x.shape[0])
            (lp, _), gp = jax.device_get(fns["refin"](x * (1 + sgn * np.finfo(float).eps)))
            (l0, _), g0 = out["refin"]
            row["floor.loss_rel"] = float(abs(float(lp) - float(l0)) / max(abs(float(l0)), 1e-300))
            row["floor.grad_rel"] = _rel(gp, g0)
        for a in out:
            for b in ("refin", "ref"):
                if a != b and b in out and not (a == "refin" and b == "ref"):
                    row.update({f"{a}_vs_{b}.{m}": v for m, v in compare(out[a], out[b], jac).items()})
        rows.append(row)
    return rows, t_build


def _ok(r, pair, floor_k):
    fl, fg = floor_k * r.get("floor.loss_rel", 0.0), floor_k * r.get("floor.grad_rel", 0.0)
    return (r[f"{pair}.loss_rel"] <= max(TOL_LOSS, fl) and r[f"{pair}.grad_rel"] <= max(TOL_GRAD, fg)
            and r[f"{pair}.feasible_equal"])


def summarize(rows):
    s = dict(n_points=len(rows), n_topologies=len({r["seed"] for r in rows}))
    for pair in sorted({k.split(".")[0] for r in rows for k in r if "_vs_" in k and not k.startswith("ref_vs_logged")}):
        for m in ("loss_rel", "grad_rel", "gradz_rel", "powers_rel", "violations_abs"):
            v = [r[f"{pair}.{m}"] for r in rows if f"{pair}.{m}" in r]
            if v:
                s[f"{pair}.{m}.max"], s[f"{pair}.{m}.p50"] = float(np.max(v)), float(np.median(v))
        s[f"{pair}.feasible_equal.all"] = all(r.get(f"{pair}.feasible_equal", True) for r in rows)
        s[f"{pair}.finite.all"] = all(r.get(f"{pair}.finite", True) for r in rows)
        if pair.endswith("_vs_refin"):
            s[f"{pair}.failures_beyond_10x_floor"] = [(r["seed"], r["point"]) for r in rows
                                                      if f"{pair}.loss_rel" in r and not _ok(r, pair, 10.0)]
    for m in ("loss_rel", "grad_rel"):
        v = [r[f"floor.{m}"] for r in rows if f"floor.{m}" in r]
        if v:
            s[f"floor.{m}.max"], s[f"floor.{m}.p50"] = float(np.max(v)), float(np.median(v))
    for k in ("q", "ampl", "freq"):
        s[f"pivot.{k}.max_growth"] = max(r[f"pivot.{k}"][1] for r in rows)
    s["share_core.topologies_false"] = sorted({r["seed"] for r in rows if not r["share_core"]})
    scr = {r["seed"]: r["screen.ok"] for r in rows if "screen.ok" in r}
    if scr:
        s["screen.topologies_flagged"] = sorted(k for k, ok in scr.items() if not ok)
        s["screen.n_topologies"] = len(scr)
    s["grids"] = sorted({r.get("grid", dff.grids.DEFAULT_GRID) for r in rows})
    return s


def load_designs(path, per_topo):
    if not path:
        return {}
    by = collections.defaultdict(list)
    for line in open(path):
        if line.strip():
            d = json.loads(line)
            by[int(d["topology_seed"])].append(d)
    return {t: (sorted(ds, key=lambda d: d.get("best", 0.0)) if per_topo <= 0 else
                sorted(ds, key=lambda d: d.get("best", 0.0))[:per_topo]) for t, ds in by.items()}


def main(argv=None, default_out="results_parity.jsonl"):
    ap = argparse.ArgumentParser()
    ap.add_argument("--random-seeds", type=int, default=50, help="number of random topology seeds")
    ap.add_argument("--seed-base", type=int, default=20261017)
    ap.add_argument("--extra-seeds", type=int, nargs="*", default=[1491006541, 1, 42, 7, 2026])
    ap.add_argument("--n-rand", type=int, default=2)
    ap.add_argument("--n-edge", type=int, default=1)
    ap.add_argument("--designs", default="", help="optional JSONL of design points (see module docstring)")
    ap.add_argument("--design-per-topo", type=int, default=0, help="best k designs per topology (<=0: all)")
    ap.add_argument("--impls", nargs="+", default=["ref", "refin", "fast", "dense"])
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th topology starting at i")
    ap.add_argument("--grid", default=dff.grids.DEFAULT_GRID, help="frequency grid id (differometor_fast.grids)")
    ap.add_argument("--screen", action="store_true", help="also run health.screen per topology")
    ap.add_argument("--out", default=default_out)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed_base)
    seeds = list(a.extra_seeds) + [int(s) for s in rng.integers(0, 2**31 - 1, a.random_seeds)]
    designs = load_designs(a.designs, a.design_per_topo)
    jobs = [(s, a.n_rand, a.n_edge, []) for s in seeds] + [(t, 0, 0, ds) for t, ds in sorted(designs.items())]
    i, n = (int(v) for v in a.shard.split("/"))
    jobs = jobs[i::n]
    done = set()
    for f in glob.glob(a.out):
        done |= {(r["seed"], r["point"]) for r in map(json.loads, open(f)) if r.get("point") != "ERROR"}
    print(json.dumps(dict(backend=jax.default_backend(), devices=[str(d) for d in jax.devices()], n_jobs=len(jobs))), flush=True)
    for seed, nr, ne, ds in jobs:
        tags = [f"rand{k}" for k in range(nr)] + [f"edge{k}" for k in range(ne)] + [f"design:{d['task']}" for d in ds]
        if all((seed, t) in done for t in tags):
            continue
        try:
            rows, tb = run_topology(seed, nr, ne, ds, a.impls, a.grid, a.screen)
        except Exception as exc:  # record and continue
            rows, tb = [dict(seed=seed, point="ERROR", error=f"{type(exc).__name__}: {exc}"[:500])], 0.0
        with open(a.out, "a") as fh:
            for r in rows:
                r.update(build_s=tb, backend=jax.default_backend())
                fh.write(json.dumps(r) + "\n")
        print(json.dumps({k: rows[0].get(k) for k in ("seed", "point", "fast_vs_refin.loss_rel", "fast_vs_refin.grad_rel")}),
              flush=True)
    allrows = list(map(json.loads, open(a.out)))
    s = summarize([r for r in allrows if r.get("point") != "ERROR"])
    s["errors"] = [r for r in allrows if r.get("point") == "ERROR"]
    with open(a.out.replace(".jsonl", "_summary.json"), "w") as fh:
        json.dump(s, fh, indent=1)
    print("SUMMARY " + json.dumps(s, indent=1), flush=True)
    return s


if __name__ == "__main__":
    main()
