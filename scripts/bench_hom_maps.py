"""Benchmark one smooth scalar screen projection (difo and Finesse installed)."""

import json
import platform
from statistics import median
from time import perf_counter

import finesse
import numpy as np
from finesse.knm import Map

from difo import spatial, spatial_maps


def elapsed(fn):
    fn()
    samples = []
    for _ in range(7):
        start = perf_counter()
        fn()
        samples.append((perf_counter() - start) * 1000)
    return median(samples)


def compare(order):
    x = np.linspace(-0.006, 0.006, 401)
    y = np.linspace(-0.007, 0.007, 403)
    xx, yy = np.meshgrid(x, y)
    k = 2 * np.pi / 1.064e-6
    opd = 5e-5 * xx + 2e-5 * yy
    amplitude = np.exp(-(xx**2 + 2 * yy**2) / 0.004**2)
    m = Map(x, y, opd=opd, amplitude=amplitude)
    q = finesse.BeamParam(q=1j)
    modes = list(spatial.modes(order))
    z = spatial_maps.screen_from_opd(opd, amplitude)

    def ours():
        return spatial_maps.project_screen(x, y, z, complex(q), order=order)

    def ours_full():
        return spatial_maps.project_screen(x, y, spatial_maps.screen_from_opd(opd, amplitude), complex(q), order=order)

    def reference():
        return m.scatter_matrix(q, k, 1, modes)

    error = float(np.max(np.abs(ours() - np.asarray(reference().data))))
    if error > 2e-10:
        raise AssertionError(f"Finesse parity failed: {error}")
    return dict(
        order=order,
        modes=len(modes),
        grid=[len(y), len(x)],
        difo_projection_ms=elapsed(ours),
        difo_encode_plus_projection_ms=elapsed(ours_full),
        finesse_scatter_ms=elapsed(reference),
        max_complex_error=error,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                system=platform.platform(),
                python=platform.python_version(),
                numpy=np.__version__,
                finesse=finesse.__version__,
                rows=[compare(o) for o in (4, 8)],
            ),
            indent=2,
        )
    )
