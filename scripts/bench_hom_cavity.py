"""Full matched cavity scan vs Finesse. Requires Finesse; no runtime dependency."""

import argparse
import json
import platform
from statistics import median
from time import perf_counter

import numpy as np

from difo.spatial_cavity import FabryPerot


def timed(fn, count):
    fn()
    samples = []
    for _ in range(7):
        start = perf_counter()
        for _ in range(count):
            fn()
        samples.append((perf_counter() - start) * 1000 / count)
    return median(samples)


def compare(order, points, radii=(2.5, 2.5), benchmark=True):
    import finesse

    r1, r2 = radii
    rc1 = f"Rc={-r1!r}" if np.isfinite(r1) else ""
    rc2 = f"Rc={r2!r}" if np.isfinite(r2) else ""
    spec = f"""
    l laser P=1
    s input laser.p1 itm.p1
    m itm R=0.99 T=0.01 {rc1}
    s arm itm.p2 etm.p1 L=1
    m etm R=0.99 T=0.01 {rc2}
    cav fp itm.p2.o
    pd trans etm.p2.o
    pd circ itm.p2.o
    """
    m = finesse.Model()
    m.parse(spec + f"\n    modes(maxtem={order})\n")
    m.phase_config(zero_tem00_gouy=True, zero_k00=False)
    mismatch = m.create_mismatch(m.itm.p1.i, w0_mm=10, z_mm=-8)
    q = complex(mismatch.qx)

    def prepare():
        return FabryPerot.prepare(1, r1, r2, r_in=0.99, t_in=0.01, r_end=0.99, t_end=0.01, order=order, q_source=q)

    script = f"xaxis(etm.phi, lin, -90, 90, {points - 1})"

    def finesse_run():
        return m.run(script)

    ref = finesse_run()
    phi = np.deg2rad(2 * ref.x1)
    c = prepare()

    # Both tasks return transmitted AND circulating power on the same scan.
    def outputs(cav, per_mode=False):
        result = cav.circulating(phi, per_mode=per_mode)
        if per_mode:
            result = result.sum(axis=-1)
        return result * cav.t_end, result

    transmission, circulating = outputs(c)
    errors = {
        "max_abs_transmission_error": float(np.max(np.abs(transmission - ref["trans"]))),
        "max_abs_circulating_error": float(np.max(np.abs(circulating - ref["circ"]))),
    }
    if max(errors.values()) > 3e-10:
        raise AssertionError(errors)
    result = dict(
        order=order, modes=len(c.modal_power), active_phase_groups=len(c.scan_power), points=len(phi), **errors
    )
    if benchmark:
        result.update(
            finesse_scan_ms=timed(finesse_run, 1),
            difo_setup_plus_scan_ms=timed(lambda: outputs(prepare()), 100),
            difo_prepared_scan_ms=timed(lambda: outputs(c), 100),
            difo_uncompressed_prepared_scan_ms=timed(lambda: outputs(c, per_mode=True), 20),
        )
    return result


if __name__ == "__main__":
    import finesse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=1001)
    parser.add_argument("--orders", nargs="+", type=int, default=[0, 4, 8])
    args = parser.parse_args()
    print(
        json.dumps(
            dict(
                system=platform.platform(),
                python=platform.python_version(),
                numpy=np.__version__,
                finesse=finesse.__version__,
                rows=[compare(o, args.points) for o in args.orders],
            ),
            indent=2,
        )
    )
