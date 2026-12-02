"""Compare complete centered HG coupling matrices with Finesse (same process).

Run with difo and Finesse installed. Optional, no new runtime dependency.
Reports warm call times, excluding imports/JIT, and compares complex coefficients.
"""

import argparse
import json
import platform
from statistics import median
from time import perf_counter

import numpy as np

from difo import spatial


def measure(fn, repeats):
    for _ in range(5):
        fn()
    samples = []
    for _ in range(7):
        start = perf_counter()
        for _ in range(repeats):
            fn()
        samples.append((perf_counter() - start) * 1e6 / repeats)
    return dict(p50_us=median(samples), min_us=min(samples), max_us=max(samples))


def run(orders, repeats):
    import finesse
    from finesse.knm.bayerhelms import make_bayerhelms_matrix

    qx1, qx2, qy1, qy2 = 1 + 3j, 2 + 4j, 0.3 + 2.3j, -1.1 + 3.7j
    rows = []
    for order in orders:

        def difo_matrix():
            return spatial.coupling_matrix(qx1, qx2, order=order, q_y_in=qy1, q_y_out=qy2)

        def finesse_matrix():
            return make_bayerhelms_matrix(qx1, qx2, qy1, qy2, 0, 0, maxtem=order, parallel=False)

        a = difo_matrix()
        reference = finesse_matrix()
        np.testing.assert_array_equal(spatial.modes(order), reference.modes)
        error = float(np.max(np.abs(a - np.asarray(reference.data))))
        if error > 3e-13:
            raise RuntimeError(f"Finesse parity failed for order {order}: {error}")
        t1 = measure(difo_matrix, repeats)
        t2 = measure(finesse_matrix, repeats)
        rows.append(dict(order=order, modes=len(a), difo=t1, finesse=t2, max_complex_error=error))
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        finesse=finesse.__version__,
        machine=platform.machine(),
        platform=platform.platform(),
        calls_per_sample=repeats,
        rows=rows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--orders", type=int, nargs="+", default=[0, 4, 8, 12, 16])
    cli.add_argument("--repeats", type=int, default=100)
    args = cli.parse_args()
    if args.repeats < 1:
        cli.error("--repeats must be positive")
    print(json.dumps(run(args.orders, args.repeats), indent=2))
