"""Worker of ``scripts/compare.py``: one measurement in the interpreter of one tool.

``compare.py`` starts this file in a fresh process of the tool's own virtual environment:

    session  one workload of one case, timed phase by phase (``MARK`` lines, then one ``ROW``)
    outputs  the tool's outputs on the accuracy grid, written to an ``.npz``
    recipe   the Finesse model of a case as plain data (needs ``finesse_reference``)
    truth    Finesse's own matrices solved in extended precision (needs ``finesse_reference``)
    judge    deviations of every tool's ``outputs`` from ``truth``
    probe    versions and capabilities of the environment

The three tools (``--tool``): ``difo`` (this package),
``differometor`` and ``finesse``.  Everything a tool is asked to do goes through its public API.
"""

from __future__ import annotations

import time

T0 = time.perf_counter()  # the clock of "import -> first result" starts here

import argparse  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
RSS_UNIT = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, kB on Linux


class Marks:
    """Wall time, CPU time (all threads of the process) and peak RSS at the end of each phase.
    A phase may carry its ``result``, so the driver keeps it when a later phase fails."""

    def __init__(self):
        self.wall, self.cpu, self.phases = T0, 0.0, {}

    def __call__(self, name, **extra):
        wall, cpu = time.perf_counter(), time.process_time()
        usage = resource.getrusage(resource.RUSAGE_SELF)
        phase = dict(
            wall_s=wall - self.wall,
            cpu_s=cpu - self.cpu,
            since_start_s=wall - T0,
            cpu_since_start_s=cpu,
            peak_rss_mb=usage.ru_maxrss * RSS_UNIT / 2**20,
            **extra,
        )
        self.phases[name] = phase
        self.wall, self.cpu = time.perf_counter(), time.process_time()
        print("MARK " + json.dumps({name: phase}), flush=True)
        return phase


def repeat(call, inputs, minimum, maximum, budget):
    """Time ``call(inputs[k])`` at least ``minimum`` times, and up to ``maximum`` while the total
    stays within ``budget`` seconds.  Returns the medians of wall and CPU time, and the count."""
    import statistics

    walls, cpus = [], []
    for k in range(maximum):
        cpu, wall = time.process_time(), time.perf_counter()
        call(inputs[k % len(inputs)])
        walls.append(time.perf_counter() - wall)
        cpus.append(time.process_time() - cpu)
        if k + 1 >= minimum and sum(walls) > budget:
            break
    return dict(
        ms=statistics.median(walls) * 1e3,
        cpu_ms=statistics.median(cpus) * 1e3,
        min_ms=min(walls) * 1e3,
        max_ms=max(walls) * 1e3,
        n=len(walls),
    )


# --------------------------------------------------------------------------------------
# difo and differometor: the same script, a different import
# --------------------------------------------------------------------------------------
def load(tool, jax_first):
    """``(df, setups)``: the simulator module and its ``setups``; JAX first when the session
    uses it (as a user script would import it at the top)."""
    if jax_first:
        import jax  # noqa: F401
    if tool == "differometor":
        import differometor as df
        from differometor import setups
    else:
        import difo as df
        from difo import setups
    return df, setups


def built(df, setups, case, points):
    """Build a case: ``(arrays, detector indices, x0, property of each optimized value)``."""
    import compare_cases as C
    import numpy as np

    setup, pairs = C.make(case, setups)
    changing, values = C.sweep(case, points)
    if "jax" in sys.modules:  # differometor's own builder expects a JAX array
        values = sys.modules["jax"].numpy.asarray(values)
    arrays, ports, *_ = df.run_build_step(setup, changing, values, pairs)
    arrays.pop("optimized_parameters", None)
    where = np.asarray(arrays["optimized_value_indices"])
    x0 = np.zeros(int(where.max()) + 1)
    x0[where] = np.asarray(arrays["parameters"])[0, np.asarray(arrays["optimized_parameter_indices"])].real
    return arrays, np.asarray(ports).ravel(), x0, C.properties(pairs)


def reader(df, xp, arrays, ports):
    """``read(x) -> (power, demodulated signal, noise, sensitivity)`` at the readout of a case:
    photodiode power (D, C), ``pd1`` signal (D, K), quantum noise (Q, K) and the
    quantum-noise-limited sensitivity (K,), a balanced homodyne reading the difference of its
    two photodiodes."""
    import numpy as np

    carrier_size = arrays["carrier_matrix"].shape[0]
    index = ports % carrier_size
    sidebands = np.concatenate((index, index + carrier_size))

    def read(x):
        carrier, signal, noise = df.simulate(x, **arrays)
        fields = carrier[index]
        detected = df.signal_detector(fields, signal[sidebands])
        power = df.power_detector(fields)
        noise = noise.reshape(-1, detected.shape[-1])
        transfer = xp.abs(detected[0] - detected[1]) if len(index) == 2 else xp.abs(detected[0])
        return power, detected, noise, noise[0] / transfer

    return read


def session(args):
    marks = Marks()
    native = args.tool == "difo" and args.kind in ("eager", "batch")
    df, setups = load(args.tool, jax_first=args.kind != "eager" and not native)
    marks("import")
    import compare_cases as C
    import numpy as np

    arrays, ports, x0, props = built(df, setups, args.case, args.points)
    marks("build")
    row = dict(parameters=int(x0.size), jax_at_build="jax" in sys.modules)
    timing = (args.reps, args.max_reps, args.budget)
    log_mean = lambda sens: float(np.mean(np.log(np.asarray(sens))))  # noqa: E731

    if args.kind == "eager":
        on_jax = "jax" in sys.modules
        xp = sys.modules["jax"].numpy if on_jax else np
        read = reader(df, xp, arrays, ports)

        def call(x):
            out = read(xp.asarray(x))
            return [np.asarray(v) for v in out]

        out = call(x0)
        marks("first")
        row.update(loss=log_mean(out[3]), jax_after_first="jax" in sys.modules)
        X = C.designs(x0, props, args.max_reps, seed=1)
        row["warm"] = repeat(call, X, *timing)
        row["warm_loss"] = log_mean(call(X[0])[3])
        marks("warm", result=row["warm"])
        if native and args.gradient:
            from compare_native import check_gradient

            loss = df.losses.MeanLogSensitivity(ports)

            def value_and_grad(x):
                return df.value_and_grad(loss, x, arrays)

            value, gradient = value_and_grad(x0)
            marks("grad_first")
            check_gradient(args.case, value, gradient)
            row.update(grad_loss=float(value), grad_norm=float(np.linalg.norm(gradient)))
            row["grad"] = repeat(value_and_grad, X, *timing)
            marks("grad", result=row["grad"])
    elif native:
        from compare_native import batch_session

        batches = [C.designs(x0, props, args.batch, seed=10 + k) for k in range(max(2, min(args.max_reps, 8)))]
        row.update(batch_session(args, df, arrays, ports, batches, marks, repeat, timing))
    else:
        import jax
        import jax.numpy as jnp

        read = reader(df, jnp, arrays, ports)
        loss = lambda x: jnp.mean(jnp.log(read(x)[3]))  # noqa: E731
        ready = jax.block_until_ready
        if args.kind == "jit":
            forward = jax.jit(read)
            out = ready(forward(jnp.asarray(x0)))
            marks("first")
            row["loss"] = log_mean(out[3])
            X = [jnp.asarray(x) for x in C.designs(x0, props, args.max_reps, seed=1)]
            row["warm"] = repeat(lambda x: ready(forward(x)), X, *timing)
            row["warm_loss"] = log_mean(forward(X[0])[3])
            marks("warm", result=row["warm"])
            value_and_grad = jax.jit(jax.value_and_grad(loss))
            value, gradient = ready(value_and_grad(jnp.asarray(x0)))
            marks("grad_first")
            if not (np.isfinite(value) and np.isfinite(gradient).all()):
                raise ValueError(f"{args.case}: value and gradient must be finite at the starting design")
            row.update(grad_loss=float(value), grad_norm=float(jnp.linalg.norm(gradient)))
            row["grad"] = repeat(lambda x: ready(value_and_grad(x)), X, *timing)
            marks("grad", result=row["grad"])
        else:
            batches = [jnp.asarray(C.designs(x0, props, args.batch, seed=10 + k)) for k in range(min(args.max_reps, 8))]
            forward = jax.jit(jax.vmap(loss))
            out = ready(forward(batches[0]))
            marks("batch_first")
            row["batch_loss"] = float(out[0])
            row["batch"] = repeat(lambda x: ready(forward(x)), batches[1:], *timing)
            marks("batch", result=row["batch"])
            value_and_grad = jax.jit(jax.vmap(jax.value_and_grad(loss)))
            values, gradients = ready(value_and_grad(batches[0]))
            marks("batch_grad_first")
            if not (np.isfinite(values).all() and np.isfinite(gradients).all()):
                raise ValueError(f"{args.case}: batched values and gradients must be finite")
            row["batch_grad"] = repeat(lambda x: ready(value_and_grad(x)), batches[1:], *timing)
            marks("batch_grad", result=row["batch_grad"])
        row["device"] = str(jax.devices()[0])
    row["jax_imported"] = "jax" in sys.modules
    if args.tool == "difo":
        native = sys.modules.get(f"{df.__name__}._native")
        row["native_kernel_loaded"] = bool(native and native.available())
    row["phases"] = marks.phases
    return row


def outputs(args):
    """The tool's outputs at the built design on the accuracy grid, through its default path."""
    if args.tool == "finesse":
        return finesse_outputs(args)
    import numpy as np

    df, setups = load(args.tool, jax_first=False)
    arrays, ports, x0, _ = built(df, setups, args.case, args.points)
    xp = sys.modules["jax"].numpy if "jax" in sys.modules else np
    power, detected, noise, sens = (np.asarray(v) for v in reader(df, xp, arrays, ports)(xp.asarray(x0)))
    np.savez(args.out, power=power[:, 0], signal=detected, noise=noise, sensitivity=sens)
    return dict(saved=args.out)


# --------------------------------------------------------------------------------------
# Finesse: the same model from a recipe (plain data written by ``recipe`` below)
# --------------------------------------------------------------------------------------
FINESSE_ATTRIBUTE = {
    "tuning": "phi",
    "alpha": "alpha",
    "power": "P",
    "phase": "phase",
    "db": "db",
    "angle": "angle",
    "mass": "mass",
    "length": "L",
    "refractive_index": "nr",
}


def from_recipe(R, tied=False):
    """The ``finesse.Model`` of a recipe, through Finesse's Python API, with the readouts of the
    case: ``pd`` and ``pd1`` at ``fsig`` on every photodiode, ``qnoised`` on every noise readout
    (Finesse 3 has no balanced-homodyne noise detector: one ``qnoised`` per homodyne port).

    ``tied`` makes every surface's ``T`` the expression ``1 - R - L``, the Finesse way to let an
    action change a reflectivity or a loss (a ``Change`` of R, T and L one by one fails the
    R + T + L = 1 check)."""
    import finesse
    from finesse import components as C
    from finesse import detectors as D

    model = finesse.Model()
    for e in R["elements"]:
        kind, name = e["kind"], e["name"]
        if kind == "laser":
            element = C.Laser(name, P=e["power"], phase=e["phase"])
        elif kind == "squeezer":
            element = C.Squeezer(name, db=e["db"], angle=e["angle"])
        elif kind in ("mirror", "beamsplitter"):
            loss, reflectivity = e["loss"], e["reflectivity"]
            surface = dict(R=(1 - loss) * reflectivity, T=(1 - loss) * (1 - reflectivity), L=loss, phi=e["tuning"])
            element = (
                C.Mirror(name, **surface) if kind == "mirror" else C.Beamsplitter(name, alpha=e["alpha"], **surface)
            )
            if tied:
                element.T = 1 - element.R.ref - element.L.ref
        elif kind == "directional_beamsplitter":
            element = C.DirectionalBeamsplitter(name)
        else:
            element = C.Nothing(name)
        model.add(element)
    for s in R["spaces"]:
        medium = {} if s["refractive_index"] is None else dict(nr=s["refractive_index"])
        model.connect(model.get(s["a"]), model.get(s["b"]), L=s["length"], name=s["name"], **medium)
    model.fsig.f = R["fsig"]
    for s in R["signals"]:
        model.add(C.SignalGenerator(s["name"], model.get(s["node"]), amplitude=s["amplitude"], phase=s["phase"]))
    for m in R["masses"]:
        model.add(C.FreeMass(m["name"], model.get(m["target"] + ".mech"), mass=m["mass"]))
    for k, (_, node) in enumerate(R["detectors"]):
        model.add(D.PowerDetector(f"pdc{k}", model.get(node)))
        model.add(D.PowerDetectorDemod1(f"pds{k}", model.get(node), f=model.fsig.f.ref, phase=None))
    for k, entry in enumerate(R["noise"]):
        for suffix, node in zip(("",) if entry[0] == "qnoised" else ("a", "b"), entry[2:4]):
            model.add(D.QuantumNoiseDetector(f"qn{k}{suffix}", model.get(node), nsr=False))
    return model


class Knobs:
    """The optimization parameters of a case as Finesse parameters: ``targets(group, value)``
    lists the ``(element, attribute, value)`` assignments that set one optimized value; the
    attribute ``RTL`` stands for the three surface coefficients together."""

    def __init__(self, model, R):
        self.model, self.R = model, R
        self.entries = {e["key"]: dict(e) for e in R["elements"] + R["spaces"] + R["masses"]}
        self.unmapped = [g for g, group in enumerate(R["pairs"]) if not all(self._known(c, p) for c, p in group)]

    def _known(self, component, prop):
        entry = self.entries.get(component)
        return bool(entry) and (prop in ("reflectivity", "loss") or prop in FINESSE_ATTRIBUTE) and prop in entry

    def targets(self, group, value):
        if group in self.unmapped:
            return []
        out = []
        for component, prop in self.R["pairs"][group]:
            entry = self.entries[component]
            element = self.model.get(entry["name"])
            entry[prop] = value
            if prop in ("reflectivity", "loss"):
                loss, reflectivity = entry["loss"], entry["reflectivity"]
                out.append((element, "RTL", ((1 - loss) * reflectivity, (1 - loss) * (1 - reflectivity), loss)))
            else:
                out.append((element, FINESSE_ATTRIBUTE[prop], value))
            if prop == "power":  # a laser-amplitude signal carries sqrt(power)
                for s in self.R["signals"]:
                    if s.get("sqrt_of") == component:
                        out.append((self.model.get(s["name"]), "amplitude", value**0.5))
        return out

    def design(self, x):
        return [target for group, value in enumerate(x) for target in self.targets(group, float(value))]

    def apply(self, x):
        """Set a design on the model (``set_RTL`` for the surfaces)."""
        for element, attribute, value in self.design(x):
            if attribute == "RTL":
                element.set_RTL(*value)
            else:
                setattr(element, attribute, value)

    def changes(self, x):
        """A design as the dictionary of a ``Change`` action, for a model built ``tied``."""
        out = {}
        for element, attribute, value in self.design(x):
            if attribute == "RTL":
                out[element.R], out[element.L] = value[0], value[2]
            else:
                out[getattr(element, attribute)] = value
        return out


def finesse_axis(model, R, points, name="xaxis"):
    from finesse.analysis.actions import Xaxis

    axis = R["axis"]
    return Xaxis(model.get(axis["parameter"]), axis["mode"], axis["first"], axis["last"], points - 1, name=name)


def finesse_read(out, R):
    """``(power, demodulated signal, noise, sensitivity)`` of a Finesse solution; ``noise`` holds
    one row per ``qnoised``, and the sensitivity is None where Finesse cannot print it."""
    import numpy as np

    count = len(R["detectors"])
    power = np.array([np.asarray(out[f"pdc{k}"]).real for k in range(count)])
    detected = np.array([np.asarray(out[f"pds{k}"]) for k in range(count)])
    rows = [f"qn{k}{s}" for k, e in enumerate(R["noise"]) for s in (("",) if e[0] == "qnoised" else ("a", "b"))]
    noise = np.array([np.asarray(out[name]).real for name in rows])
    return power, detected, noise, (noise[0] / np.abs(detected[0]) if printable(R) else None)


def printable(R):
    """Whether Finesse prints the sensitivity of the case: one photodiode with a ``qnoised``."""
    return len(R["detectors"]) == 1 and len(R["noise"]) == 1 and R["noise"][0][0] == "qnoised"


def finesse_import():
    import finesse
    import finesse.analysis.actions  # noqa: F401
    import finesse.components  # noqa: F401
    import finesse.detectors  # noqa: F401

    finesse.configure(plotting=False)
    return finesse


def load_recipe(args):
    with open(os.path.join(args.recipes, f"{args.case}.json")) as handle:
        return json.load(handle)


_POOL = {}


def _pool_start(recipe_json, points):
    finesse_import()
    R = json.loads(recipe_json)
    model = from_recipe(R, tied=True)
    _POOL.update(R=R, model=model, knobs=Knobs(model, R), points=points)
    try:
        finesse_series([R["x0"]])
        _POOL["series"] = True
    except Exception:  # noqa: BLE001  (a parameter Finesse cannot change inside one run)
        _POOL["series"] = False
        finesse_loop([R["x0"]])


def _pool_run(X):
    return finesse_series(X) if _POOL["series"] else finesse_loop(X)


def finesse_loop(X, state=None):
    """The plain loop: set a design on the model, ``model.run`` the sweep, next design."""
    state = state or _POOL
    model, R, knobs = state["model"], state["R"], state["knobs"]
    out = []
    for x in X:
        knobs.apply(x)
        out.append(finesse_loss(finesse_read(model.run(finesse_axis(model, R, state["points"])), R)))
    return out


def finesse_series(X, state=None):
    """Finesse's batch: one ``model.run`` of a ``Series`` that changes the parameters and sweeps,
    design after design.  Returns the mean log sensitivity (or of the first noise row) of each."""
    from finesse.analysis.actions import Change, Series

    state = state or _POOL
    model, R, knobs = state["model"], state["R"], state["knobs"]
    actions = []
    for k, x in enumerate(X):
        actions.append(Change(knobs.changes(x)))
        actions.append(finesse_axis(model, R, state["points"], name=f"design{k}"))
    out = model.run(Series(*actions))
    return [finesse_loss(finesse_read(out[f"design{k}"], R)) for k in range(len(X))]


def finesse_loss(read):
    import numpy as np

    _, detected, noise, sens = read
    if sens is None:  # balanced homodyne: a surrogate with the same cost (the printable noise row)
        sens = noise[0] / np.abs(detected[0] - detected[-1])
    return float(np.mean(np.log(sens)))


def finesse_session(args):
    marks = Marks()
    finesse_import()
    marks("import")
    import compare_cases as C
    import numpy as np

    R = load_recipe(args)
    model = from_recipe(R)
    knobs = Knobs(model, R)
    marks("build")
    x0, props = np.array(R["x0"]), C.properties(R["pairs"])
    row = dict(parameters=int(x0.size), unmapped_parameters=len(knobs.unmapped), sensitivity_printable=printable(R))
    timing = (args.reps, args.max_reps, args.budget)
    state = dict(model=model, R=R, knobs=knobs, points=args.points)

    def call(x):
        knobs.apply(x)
        return finesse_read(model.run(finesse_axis(model, R, args.points)), R)

    if args.kind == "eager":
        out = finesse_read(model.run(finesse_axis(model, R, args.points)), R)
        marks("first")
        row["loss"] = finesse_loss(out)
        X = C.designs(x0, props, args.max_reps, seed=1)
        row["warm"] = repeat(call, X, *timing)
        row["warm_loss"] = finesse_loss(call(X[0]))
        marks("warm", result=row["warm"])
        if args.gradient:
            # forward differences: N + 1 runs, each a real change of one optimized value
            steps = C.designs(x0, props, 1, u=np.ones((1, x0.size)))[0]
            wall, cpu = time.perf_counter(), time.process_time()
            base = finesse_loss(call(x0))
            gradient = np.zeros(x0.size)
            for group in range(x0.size):
                x = x0.copy()
                x[group] = steps[group]
                gradient[group] = (finesse_loss(call(x)) - base) / (steps[group] - x0[group])
            knobs.apply(x0)
            if not (np.isfinite(base) and np.isfinite(gradient).all()):
                raise ValueError(f"{args.case}: finite-difference values and gradients must be finite")
            row["fd_grad"] = dict(
                s=time.perf_counter() - wall,
                cpu_s=time.process_time() - cpu,
                runs=int(x0.size) + 1,
                norm=float(np.linalg.norm(gradient)),
            )
            marks("fd_grad")
    else:
        batches = [C.designs(x0, props, args.batch, seed=10 + k) for k in range(min(args.max_reps, 8))]

        out = finesse_loop(batches[0], state)
        marks("batch_first")
        row["batch_loss"] = out[0]
        row["batch_loop"] = repeat(lambda X: finesse_loop(X, state), batches[1:], *timing)
        marks("batch_loop", result=row["batch_loop"])
        tied = from_recipe(R, tied=True)  # its own model: set_RTL in the loop replaces a tied T
        tied = dict(model=tied, R=R, knobs=Knobs(tied, R), points=args.points)
        try:
            row["batch_series_loss"] = finesse_series(batches[0], tied)[0]
            row["batch_series"] = repeat(lambda X: finesse_series(X, tied), batches[1:], *timing)
        except Exception as error:  # noqa: BLE001  (a parameter Finesse cannot change inside one run)
            row["batch_series_error"] = f"{type(error).__name__}: {' '.join(str(error).split())[:200]}"
        marks("batch_series")
        if args.pool > 1:
            import multiprocessing

            context = multiprocessing.get_context("spawn")
            with context.Pool(args.pool, initializer=_pool_start, initargs=(json.dumps(R), args.points)) as pool:
                split = lambda X: [X[k :: args.pool] for k in range(args.pool)]  # noqa: E731
                pool.map(_pool_run, split(batches[0]))
                marks("pool_start")
                row["batch_pool"] = repeat(lambda X: pool.map(_pool_run, split(X)), batches[1:], *timing)
                row["batch_pool"]["processes"] = args.pool
            children = resource.getrusage(resource.RUSAGE_CHILDREN)
            marks("batch_pool", children_cpu_s=children.ru_utime + children.ru_stime)
    import finesse

    row.update(finesse=finesse.__version__, phases=marks.phases)
    return row


def finesse_outputs(args):
    import numpy as np

    finesse_import()
    R = load_recipe(args)
    model = from_recipe(R)
    power, detected, noise, sens = finesse_read(model.run(finesse_axis(model, R, args.points)), R)
    np.savez(
        args.out,
        power=power[:, 0],
        signal=detected,
        noise=noise if printable(R) else np.full((1, args.points), np.nan),
        sensitivity=sens if printable(R) else np.full(args.points, np.nan),
    )
    return dict(saved=args.out, sensitivity_printable=printable(R))


# --------------------------------------------------------------------------------------
# The tools environment: Finesse plus this package (``finesse_reference``)
# --------------------------------------------------------------------------------------
def reference_module():
    return importlib.import_module("difo.finesse_reference")


def make_recipe(FR, setup, pairs, case):
    """The Finesse model of ``finesse_reference.to_finesse(setup)`` as plain data, element by
    element, with the raw differometor values (so an optimized value can be changed later)."""
    import compare_cases as C

    setup, value, _ = FR.resolve(setup)
    name = FR._name
    nodes = {key: dict(data) for key, data in setup.nodes(data=True)}
    elements, spaces, signals, masses = [], [], [], []
    finesse_name = {}
    for key, data in nodes.items():
        kind = data["component"]
        entry = dict(kind=kind, key=key, name=name(key))
        if kind == "laser":
            entry.update(power=value(key, "power"), phase=value(key, "phase"))
        elif kind == "squeezer":
            entry.update(db=value(key, "db"), angle=value(key, "angle"))
        elif kind in ("mirror", "beamsplitter"):
            entry.update(loss=value(key, "loss"), reflectivity=value(key, "reflectivity"), tuning=value(key, "tuning"))
            if kind == "beamsplitter":
                entry["alpha"] = value(key, "alpha")
        elif kind not in ("directional_beamsplitter", "nothing"):
            continue
        elements.append(entry)
        finesse_name[key] = entry["name"]

    def port(key, port_name):
        kind = nodes[key]["component"]
        if kind in FR.SOURCES or kind == "open end":
            return f"{finesse_name[key]}.p1"
        return f"{finesse_name[key]}.{FR.PORTS[kind][port_name]}"

    for source, target, data in setup.edges(data=True):
        edge = f"{source}_{target}"
        if nodes[target]["component"] in FR.READOUTS:
            # a readout at the end of a space is an open end; Finesse needs a component there
            finesse_name[target] = name(target) + "_end"
            elements.append(dict(kind="nothing", key=f"{target} (open end)", name=finesse_name[target]))
            nodes[target]["component"] = "open end"
        spaces.append(
            dict(
                key=edge,
                name=name(edge),
                a=port(source, data["source_port"]),
                b=port(target, data["target_port"]),
                length=value(edge, "length"),
                refractive_index=value(edge, "refractive_index"),
            )
        )
    for key, data in nodes.items():
        if data["component"] in FR.SOURCES and not str(data.get("target", "")).endswith("_source"):
            target = data["target"]
            spaces.append(
                dict(
                    key=f"{key} (attached)",
                    name=name(f"{key}_{target}_attach"),
                    a=port(key, None),
                    b=port(target, data["port"]),
                    length=0,
                    refractive_index=None,
                )
            )
    fsig = 1.0
    space_name = {s["key"]: s["name"] for s in spaces}
    for key, data in nodes.items():
        kind = data["component"]
        if kind == "frequency":
            fsig = value(key, "frequency")
        elif kind == "signal":
            target = data["target"]
            entry = dict(key=key, name=name(key), amplitude=value(key, "amplitude"), phase=value(key, "phase"))
            if target in nodes and nodes[target]["component"] == "laser":
                entry["node"] = (
                    f"{finesse_name[target]}." + {"amplitude": "amp", "frequency": "frq"}[data["target_property"]]
                )
                linked = data.get("properties", {}).get("amplitude")
                if isinstance(linked, (tuple, list)) and linked[0] == f"{target}_power":
                    entry["sqrt_of"] = target
            else:
                entry["node"] = f"{space_name[target]}.h"
            signals.append(entry)
        elif kind == "free_mass":
            masses.append(dict(key=key, name=name(key), target=finesse_name[data["target"]], mass=value(key, "mass")))

    def readout_node(key):
        data = nodes[key]
        target = data["target"]
        if target.endswith("_target"):
            return f"{name(key)}_end.p1.i"
        return f"{finesse_name[target]}.{FR.PORTS[nodes[target]['component']][data['port']]}.{data['direction'][0]}"

    detectors, noise = [], []
    for key, data in setup.nodes(data=True):
        kind = data["component"]
        if kind == "detector":
            detectors.append([key, readout_node(key)])
        elif kind == "qnoised" and not data.get("auxiliary"):
            noise.append(["qnoised", key, readout_node(key)])
        elif kind == "qhd":
            noise.append(
                ["qhd", key, readout_node(data["detector1"]), readout_node(data["detector2"]), value(key, "phase")]
            )
    groups = C.flat(pairs)
    (changing, _), (first, last) = C.sweep(case, 2), C.CASES[case][3]
    if changing[0][1] == "frequency":
        axis = dict(parameter="fsig.f", mode="log", first=first, last=last)
    else:
        axis = dict(parameter=f"{finesse_name[changing[0][0]]}.phi", mode="lin", first=first, last=last)
    return dict(
        case=case,
        elements=elements,
        spaces=spaces,
        fsig=fsig,
        signals=signals,
        masses=masses,
        detectors=detectors,
        noise=noise,
        axis=axis,
        pairs=[[list(member) for member in group] for group in groups],
        x0=[value(*group[0]) for group in groups],
    )


def recipe(args):
    """Write the recipe of a case and check it: the model built from it prints the same
    KatScript as ``finesse_reference.to_finesse``, and its parameter vector is the one the
    builder hands to ``simulate``."""
    import numpy as np

    FR = reference_module()
    import compare_cases as C

    import difo as df
    from difo import setups

    setup, pairs = C.make(args.case, setups)
    R = make_recipe(FR, setup, pairs, args.case)
    finesse_import()
    mine = from_recipe(dict(R, detectors=[], noise=[]))
    theirs = FR.to_finesse(C.make(args.case, setups)[0]).model
    lines = lambda model: sorted(line.strip() for line in model.unparse().splitlines() if line.strip())  # noqa: E731
    same_model = lines(mine) == lines(theirs)
    _, _, x0, _ = built(df, setups, args.case, 2)
    same_x0 = bool(np.array_equal(x0, np.array(R["x0"])))
    knobs = Knobs(from_recipe(R), R)
    R["katscript"] = from_recipe(R).unparse()
    with open(args.out, "w") as handle:
        json.dump(R, handle, indent=1)
    unmapped = [R["pairs"][g][0] for g in knobs.unmapped]
    return dict(case=args.case, same_model=same_model, same_x0=same_x0, parameters=len(R["x0"]), unmapped=unmapped)


def truth(args):
    """Finesse's carrier, signal and quantum-noise matrices solved in extended precision."""
    import numpy as np

    FR = reference_module()
    import compare_cases as C

    from difo import setups

    setup, _ = C.make(args.case, setups)
    _, values = C.sweep(args.case, args.points)
    reference = FR.reference(setup, values[0])
    exact = reference["exact"]
    np.savez(
        args.out,
        power=exact["detector_power"],
        signal=exact["detector_signal"],
        noise=exact["noise"],
        sensitivity=FR.sensitivity(exact),
        frequencies=values[0],
    )
    return dict(case=args.case, noise_matrix_check=float(reference["noise_matrix_check"]))


def judge(args):
    """Largest relative deviation of every tool's outputs from the truth, per quantity."""
    import numpy as np

    out = {}
    reference = np.load(os.path.join(args.folder, f"truth-{args.case}.npz"))
    for tool in args.tools:
        path = os.path.join(args.folder, f"{tool}-{args.case}.npz")
        if not os.path.exists(path):
            continue
        result = np.load(path)
        row = {}
        for quantity in ("power", "signal", "noise", "sensitivity"):
            a, b = result[quantity], reference[quantity]
            if a.shape != b.shape or not np.all(np.isfinite(a)):
                row[quantity] = None  # the tool does not print this quantity for this readout
            else:
                row[quantity] = float(np.max(np.abs(a - b) / np.abs(b)))
        out[tool] = row
    return out


def probe(args):
    import platform

    import numpy

    row = dict(python=platform.python_version(), numpy=numpy.__version__, executable=sys.executable)
    from importlib import metadata

    for name in ("jax", "jaxlib", "scipy", "finesse", "differometor", "difo"):
        try:
            row[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    if args.tool == "difo":
        import difo
        from difo import _native

        row.update(
            package="difo",
            version=difo.__version__,
            jax_on_import="jax" in sys.modules,
            native_kernel=_native.available(),
            module_file=difo.__file__,
        )
    if "jax" in row:
        import jax

        row["jax_devices"] = [str(d) for d in jax.devices()]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("session", "outputs", "recipe", "truth", "judge", "probe"))
    parser.add_argument("--tool", default="difo", choices=("difo", "differometor", "finesse"))
    parser.add_argument("--case", default="aligo")
    parser.add_argument("--points", type=int, default=100)
    parser.add_argument("--kind", default="eager", choices=("eager", "jit", "batch", "batch-jax"))
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--reps", type=int, default=5, help="least number of warm repeats")
    parser.add_argument("--max-reps", type=int, default=25)
    parser.add_argument("--budget", type=float, default=2.0, help="seconds of warm repeats beyond the least number")
    parser.add_argument("--gradient", action="store_true", help="Finesse: measure a finite-difference gradient")
    parser.add_argument("--pool", type=int, default=0, help="Finesse batch: also a pool of this many processes")
    parser.add_argument("--recipes", default="", help="folder of the Finesse recipes")
    parser.add_argument("--folder", default="", help="judge: folder of the outputs")
    parser.add_argument("--tools", nargs="*", default=["difo", "differometor", "finesse"])
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    import warnings

    warnings.filterwarnings("ignore")
    if args.mode == "session":
        row = finesse_session(args) if args.tool == "finesse" else session(args)
    else:
        row = globals()[args.mode](args)
    print("ROW " + json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
