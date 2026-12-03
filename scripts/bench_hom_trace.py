"""Compare seeded astigmatic lens-train modes against Finesse's beam trace."""

import argparse
import json
from time import perf_counter

import numpy as np

from difo.spatial import modes
from difo.spatial_network import PortNetwork
from difo.spatial_trace import Drift, ThinLens, trace_path

PORTS = ("LI.p1.o", "A.p1.i", "A.p2.o", "B.p1.i", "B.p2.o", "E.p1.i")
TRAIN = (Drift(0.4), ThinLens(0.7, -1.4), Drift(1.2), ThinLens(1.1), Drift(0.35))
QX, QY = 0.3 + 0.8j, -0.5 + 2.0j


def compare(order, repeats=0):
    import finesse
    from finesse.components import Gauss

    idx = modes(order)
    m = finesse.Model()
    m.parse(f"""
        l LI P=1
        AstigmaticLens A fx=0.7 fy=-1.4
        lens B f=1.1
        m E R=0 T=1
        s d0 LI.p1 A.p1 L=0.4
        s d1 A.p2 B.p1 L=1.2
        s d2 B.p2 E.p1 L=0.35
        modes(maxtem={order})
    """)
    m.add(Gauss("seed", m.LI.p1.o, qx=QX, qy=QY))
    m.phase_config(zero_tem00_gouy=True, zero_k00=False)
    for i, (n, k) in enumerate(idx):
        m.LI.tem(n, k, 1, 7 * i)
        for j, node in enumerate(PORTS):
            m.parse(f"ad d{j}_{i} {node} f=0 n={n} m={k}")

    def reference():
        sol = m.run()
        # The carrier run already traced the beam. Ask for the same plane
        # parameters to be returned explicitly by its public tracing API.
        trace = m.beam_trace()
        q = np.array([tuple(complex(axis) for axis in trace[node]) for node in PORTS])
        fields = np.array([[sol[f"d{j}_{i}"] for i in range(len(idx))] for j in range(len(PORTS))])
        return q, fields

    q_ref, fields_ref = reference()
    seed_angles = np.arctan2([QX.real, QY.real], [QX.imag, QY.imag])
    # Finesse's TEM source phase is specified at the waist; our input
    # amplitudes are specified in the first optical plane.
    source = np.exp(1j * (np.deg2rad(7 * np.arange(len(idx))) + np.asarray(idx) @ seed_angles)) / np.sqrt(len(idx))

    def solve():
        traced = trace_path(TRAIN, q_x=QX, q_y=QY, order=order)
        return traced.beams, traced.propagate(source)

    q, fields = solve()
    np.testing.assert_allclose(q, q_ref, atol=1e-12, rtol=0)
    np.testing.assert_allclose(fields, fields_ref, atol=1e-12, rtol=0)
    traced = trace_path(TRAIN, q_x=QX, q_y=QY, order=order)
    network = PortNetwork(traced.links(PORTS), {PORTS[0]: source})
    np.testing.assert_allclose(network.solve(PORTS).T, fields_ref, atol=1e-12, rtol=0)
    result = {
        "modes": len(idx),
        "planes": len(PORTS),
        "finesse_version": finesse.__version__,
        "max_abs_complex_q_error_m": float(np.max(np.abs(q_ref - q))),
        "max_abs_complex_field_error": float(np.max(np.abs(fields_ref - fields))),
    }
    for key, fn in (("finesse_ms", reference), ("difo_ms", solve)):
        samples = []
        for _ in range(repeats):
            start = perf_counter()
            fn()
            samples.append((perf_counter() - start) * 1e3)
        if samples:
            result[key] = float(np.median(samples))
            result[key + "_samples"] = samples
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(compare(args.order, args.repeats), indent=2))
