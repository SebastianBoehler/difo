"""Reproduce the reduced carrier benchmark of Finesse's first DRFPMI example."""

import argparse
import json
from time import perf_counter

import numpy as np

from difo.spatial_network import PortNetwork

PORTS = ("PRM.p1.o", "SRM.p2.o", "ETMX.p2.o", "ETMY.p2.o", "ITMX.p2.o", "ITMY.p2.o")
MIRRORS = {
    "PRM": (0.03, 90),
    "ITMX": (0.014, 89.997),
    "ETMX": (0.01, 89.997),
    "ITMY": (0.014, 0.003),
    "ETMY": (0.01, 0.003),
    "SRM": (0.2, -90),
}
SPACES = [
    ("LI.p1", "PRM.p1", 0.2),
    ("PRM.p2", "BS.p1", 53),
    ("BS.p3", "ITMX.p1", 4.5),
    ("ITMX.p2", "ETMX.p1", 3995),
    ("BS.p2", "ITMY.p1", 4.45),
    ("ITMY.p2", "ETMY.p1", 3995),
    ("BS.p4", "SRM.p1", 50.525),
]
LOSS = 37.5e-6


def finesse_model():
    import finesse

    model = finesse.Model()
    lines = ["l LI P=125", "bs BS R=0.5 T=0.5 alpha=45"]
    lines += [f"m {name} T={t} L={LOSS} phi={phi}" for name, (t, phi) in MIRRORS.items()]
    lines += [f"s space{i} {a} {b} L={length}" for i, (a, b, length) in enumerate(SPACES)]
    lines += [f"ad ad{i} {port} f=0" for i, port in enumerate(PORTS)]
    model.parse("\n".join(lines))
    return model


def difo_model():
    from difo.spatial_network import beamsplitter, mirror, space

    links = beamsplitter("BS", r=0.5, t=0.5)
    for name, (t, phi) in MIRRORS.items():
        links += mirror(name, r=1 - t - LOSS, t=t, phase=np.deg2rad(phi))
    for a, b, _ in SPACES:
        links += space(a, b)
    return PortNetwork(links, {"LI.p1.o": np.sqrt(125)})


def compare(points, repeats=0):
    from finesse import __version__
    from finesse.analysis.actions import Xaxis

    tuning = np.linspace(-90, 90, points)
    model = finesse_model()
    action = Xaxis(model.ETMX.phi, "lin", tuning[0], tuning[-1], points - 1, relative=True)

    def reference():
        sol = model.run(action)
        return np.stack([sol[f"ad{i}"] for i in range(len(PORTS))], axis=-1)

    def difo():
        scan = difo_model().prepare_phase_scan("ETMX.p1.i", "ETMX.p1.o", PORTS)
        return scan(np.deg2rad(tuning) * 2)[:, 0, :]

    target, actual = reference(), difo()
    errors = abs(target - actual)
    np.testing.assert_allclose(actual, target, atol=3e-10, rtol=3e-11)
    result = {
        "points": points,
        "frequency_hz": 0,
        "max_complex_field_error": float(errors.max()),
        "ports": dict(zip(PORTS, errors.max(axis=0).tolist())),
        "finesse_version": __version__,
    }
    for key, fn in (("finesse_ms", reference), ("difo_ms", difo)):
        samples = []
        for _ in range(repeats):
            start = perf_counter()
            fn()
            samples.append((perf_counter() - start) * 1e3)
        if repeats:
            result[key] = float(np.median(samples))
            result[key + "_samples"] = samples
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=1001)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(compare(args.points, args.repeats), indent=2))
