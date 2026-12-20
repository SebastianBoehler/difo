"""Time the same full-field mean-log-noise gradient on the CPU and Apple GPU."""

from time import perf_counter

import numpy as np

import difo


def measure(setup, pairs, batch):
    arrays, *_ = difo.run_build_step(setup, [("f", "frequency")], np.geomspace(20, 5000, 50), pairs)
    x = np.asarray(difo.initial_parameters(arrays)).real
    arrays.pop("optimized_parameters")
    designs = x * np.linspace(1.0, 1.0 - 1e-6, batch)[:, None]
    timings = {"cpu": [], "metal": []}
    worst = 0.0
    for repeat in range(8):
        results = {}
        for device in reversed(timings) if repeat % 2 else timings:
            difo.configure(device=device)
            start = perf_counter()
            results[device] = difo.value_and_grad(difo.losses.mean_log_noise, designs, arrays)
            elapsed = perf_counter() - start
            if repeat:
                timings[device].append(elapsed * 1000)
        for actual, expected, tolerance in zip(results["metal"], results["cpu"], (1e-12, 1e-9), strict=True):
            diff = np.linalg.norm((actual - expected).reshape(batch, -1), axis=1)
            scale = np.linalg.norm(expected.reshape(batch, -1), axis=1)
            relative = diff / np.maximum(scale, np.finfo(float).tiny)
            if not np.all(relative <= tolerance):
                raise ArithmeticError(f"CPU and Metal differ by {relative.max()} relative, limit {tolerance}")
            worst = max(worst, relative.max())
    return np.median(timings["cpu"]), np.median(timings["metal"]), worst


def main():
    print("layout batch cpu_ms metal_ms worst_relative_error")
    for name in ("aligo", "voyager", 2, 3, 4, 5):
        difo.configure(device="cpu")
        if isinstance(name, int):
            setup, pairs, *_ = difo.setups.uifo(size=name, random=True, random_seed=2)
        else:
            setup, pairs = getattr(difo.setups, name)()
        for batch in (1, 32, 65):
            cpu, metal, error = measure(setup, pairs, batch)
            print(name, batch, f"{cpu:.3f} {metal:.3f} {error:.3g}", flush=True)


if __name__ == "__main__":
    main()
