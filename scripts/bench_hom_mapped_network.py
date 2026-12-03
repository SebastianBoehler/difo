"""Cross-check a scalar cavity with a curved, astigmatic ETM height map."""

import argparse
import json
from time import perf_counter

import numpy as np

from difo import spatial, spatial_maps
from difo.spatial_cavity import FabryPerot
from difo.spatial_network import PortNetwork, mirror, paraxial_space, space


def compare(order, points, repeats=0):
    import finesse
    from finesse.knm import Map

    modes = spatial.modes(order)
    selected = [k for k, (n, m) in enumerate(modes) if n % 2 == 0 and m % 2 == 0]
    c = FabryPerot.prepare(1, 2.5, 2.5, r_in=0.98, t_in=0.02, r_end=0.97, t_end=0.03)
    x = np.linspace(-0.006, 0.006, 201)
    y = np.linspace(-0.005, 0.005, 203)
    xx, yy = np.meshgrid(x, y)
    height = 0.01 * xx**2 + 0.005 * yy**2
    model = finesse.Model()
    model.parse(f"""
        l L P=1
        m I R=0.98 T=0.02 Rc=-2.5
        m E R=0.97 T=0.03 Rc=2.5
        s input L.p1 I.p1 L=0
        s arm I.p2 E.p1 L=1
        cav fp I.p2.o
        modes(maxtem={order})
    """)
    model.phase_config(zero_tem00_gouy=True, zero_k00=False)
    model.E.surface_map = Map(x, y, opd=height)
    for k in selected:
        n, m = modes[k]
        model.parse(f"ad d{k} I.p2.o f=0 n={n} m={m}")
    tuning = np.deg2rad(2 * np.linspace(-90, 90, points))
    reflected = ("E.p1.i", "E.p1.o")
    output = "I.p2.o"

    def reference():
        sol = model.run(f"xaxis(E.phi, lin, -90, 90, {points - 1})")
        return np.stack([sol[f"d{k}"] for k in selected], axis=-1)

    def accelerated():
        # On this matched curved reflector, project the residual height in a
        # plane-phase basis of the same spot size, before applying space Gouy.
        beam = c.q_x + c.length
        spot_basis = 1j * abs(beam) ** 2 / beam.imag
        screen = spatial_maps.screen_from_opd(height, phase_factor=-2)
        scatter = spatial_maps.project_screen(x, y, screen, spot_basis, order=order)
        links = (
            space("L.p1", "I.p1")
            + mirror("I", r=0.98, t=0.02)
            + paraxial_space("I.p2", "E.p1", 1, q_x=c.q_x, order=order)
            + mirror("E", r=0.97, t=0.03)
        )
        links = [(a, b, gain * scatter if (a, b) == reflected else gain) for a, b, gain in links]
        laser = np.zeros(len(modes))
        laser[0] = 1
        network = PortNetwork(links, {"L.p1.o": laser})
        return network.prepare_phase_scan(*reflected, [output])(tuning)[:, selected, 0]

    expected, actual = reference(), accelerated()
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=3e-10)
    outputs = {
        "order": order,
        "points": points,
        "modes": len(modes),
        "readout_modes": [modes[k] for k in selected],
        "max_complex_field_error": float(np.max(np.abs(actual - expected))),
        "finesse_version": finesse.__version__,
    }
    for key, fn in (("finesse_ms", reference), ("difo_ms", accelerated)):
        samples = []
        for _ in range(repeats):
            start = perf_counter()
            fn()
            samples.append((perf_counter() - start) * 1e3)
        if repeats:
            outputs[key] = float(np.median(samples))
            outputs[key + "_samples"] = samples
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--points", type=int, default=1001)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(compare(args.order, args.points, args.repeats), indent=2))
