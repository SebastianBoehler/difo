"""Representative difo workloads for Tier 1 hill-climbing benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

import difo
from difo import losses, open_system, setups, spatial, spatial_maps
from difo.fock_density import FockSpace

__all__ = ["Workload", "catalog"]


@dataclass(frozen=True)
class Workload:
    name: str
    make_ring: Callable[[int], tuple[Callable[[Any], Any], list[Any]]]
    inner_reps: int = 1
    threads: int | str = "auto"


def _interferometer_setup(case: str, points: int = 100):
    factory = setups.aligo if case == "aligo" else setups.voyager
    setup, pairs = factory()
    freqs = np.geomspace(20.0, 5000.0, points)
    arrays, ports, *_ = difo.run_build_step(setup, [("f", "frequency")], freqs, pairs)
    x0 = np.asarray(difo.initial_parameters(arrays)).real
    arrays.pop("optimized_parameters")
    loss = losses.MeanLogSensitivity(np.asarray(ports).ravel(), noise_detector=-1)
    return arrays, x0, loss


def _ring_1d(x0: np.ndarray, count: int, seed: int = 42, scale: float = 1e-4) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [x0 * (1.0 + scale * rng.normal(size=x0.shape)) for _ in range(count)]


def _ring_batch(x0: np.ndarray, batch: int, count: int, seed: int = 99) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    rings = []
    for _ in range(count):
        deltas = 1.0 + 1e-4 * rng.normal(size=(batch, x0.shape[0]))
        rings.append(x0[None, :] * deltas)
    return rings


def _sim_workload(name: str, case: str, threads: int | str, inner_reps: int = 5) -> Workload:
    def make_ring(n: int):
        arrays, x0, _ = _interferometer_setup(case, 100)

        def fn(p):
            return difo.simulate(p, **arrays)

        return fn, _ring_1d(x0, n + 4)

    return Workload(name, make_ring, inner_reps=inner_reps, threads=threads)


def _vg_workload(name: str, case: str, batch: int, threads: int | str, inner_reps: int = 1) -> Workload:
    def make_ring(n: int):
        arrays, x0, loss = _interferometer_setup(case, 100)

        def fn(p):
            return difo.value_and_grad(loss, p, arrays)

        ring = _ring_1d(x0, n + 4) if batch == 1 else _ring_batch(x0, batch, n + 4)
        return fn, ring

    return Workload(name, make_ring, inner_reps=inner_reps, threads=threads)


def _batch_workload(name: str, case: str, batch: int, threads: int | str) -> Workload:
    def make_ring(n: int):
        arrays, x0, _ = _interferometer_setup(case, 100)

        def fn(p):
            return difo.simulate_batch(p, arrays)

        return fn, _ring_batch(x0, batch, n + 4)

    return Workload(name, make_ring, inner_reps=1, threads=threads)


def _spatial_coupling(order: int, inner_reps: int) -> Workload:
    def make_ring(n: int):
        rng = np.random.default_rng(100 + order)
        ring = [
            (complex(0.4 + 0.1 * rng.normal(), 1.2 + 0.05 * rng.normal()), complex(-0.2 + 0.1 * rng.normal(), 1.8))
            for _ in range(n + 4)
        ]
        return (lambda qs: spatial.coupling_matrix(qs[0], qs[1], order=order)), ring

    return Workload(f"spatial_coupling_p{order}", make_ring, inner_reps=inner_reps)


def _spatial_maps_opd() -> Workload:
    def make_ring(n: int):
        x = np.linspace(-0.08, 0.08, 401)
        y = np.linspace(-0.08, 0.08, 403)
        xx, yy = np.meshgrid(x, y)
        base_opd = 1e-7 * (xx**2 - yy**2)
        ring = [(1.0 + 1e-3 * k) * base_opd for k in range(n + 4)]
        return (lambda opd: spatial_maps.screen_from_opd(opd)), ring

    return Workload("spatial_screen_from_opd", make_ring, inner_reps=2)


def _spatial_project_screen() -> Workload:
    def make_ring(n: int):
        x = np.linspace(-0.08, 0.08, 401)
        y = np.linspace(-0.08, 0.08, 403)
        xx, yy = np.meshgrid(x, y)
        screens = [
            np.exp((-2j * np.pi / 1.064e-6) * 1e-7 * (1.0 + 1e-3 * k) * (xx**2 + 0.5 * yy**2)) for k in range(n + 4)
        ]
        q_in = complex(1.5, 2.0)
        return (lambda scr: spatial_maps.project_screen(x, y, scr, q_in, order=8)), screens

    return Workload("spatial_project_screen_p8", make_ring, inner_reps=2)


def _fock_squeezing_matrix() -> Workload:
    def make_ring(n: int):
        space = FockSpace(4, cutoff=5)
        plan = space.prepare_squeezing(0, 1)
        rng = np.random.default_rng(7)
        ring = [(0.3 + 0.05 * rng.normal(), 0.5 + 0.1 * rng.normal()) for _ in range(n + 4)]
        return (lambda rp: plan.matrix(rp[0], rp[1])), ring

    return Workload("fock_squeezing_matrix", make_ring, inner_reps=5)


def _fock_squeeze() -> Workload:
    def make_ring(n: int):
        space = FockSpace(4, cutoff=5)
        d = len(space.occupations)
        ket = np.zeros(d, dtype=complex)
        ket[0] = 1.0
        rho = space.density(ket)
        rng = np.random.default_rng(11)
        ring = [(0.25 + 0.03 * rng.normal(), 0.4 + 0.1 * rng.normal()) for _ in range(n + 4)]
        return (
            (lambda rp: space.squeeze(rho, 0, rp[0], rp[1], other_mode=1)),
            ring,
        )

    return Workload("fock_squeeze", make_ring, inner_reps=2)


def _fock_passive() -> Workload:
    def make_ring(n: int):
        space = FockSpace(4, cutoff=5)
        d = len(space.occupations)
        ket = np.zeros(d, dtype=complex)
        ket[space.occupations.index((1, 1, 0, 0))] = 1.0
        rho = space.density(ket)
        rng = np.random.default_rng(13)
        ring = []
        for _ in range(n + 4):
            a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
            q, _ = np.linalg.qr(a)
            ring.append(q)
        return (lambda u: space.passive(rho, u)), ring

    return Workload("fock_passive", make_ring, inner_reps=2)


def _lindblad_prepare() -> Workload:
    def make_ring(n: int):
        d = 24
        diag = np.arange(d, dtype=float)
        collapse_base = np.diag(np.sqrt(np.arange(1, d, dtype=float)), 1) * 0.1
        ring = [(np.diag(diag * (1.0 + 1e-3 * k)), [collapse_base]) for k in range(n + 4)]
        return (
            (lambda hc: open_system.Lindblad.prepare(hc[0], hc[1])),
            ring,
        )

    return Workload("open_system_lindblad_d24_prepare", make_ring, inner_reps=1)


def _lindblad_propagate() -> Workload:
    def make_ring(n: int):
        d = 24
        h = np.diag(np.arange(d, dtype=float))
        c = [np.diag(np.sqrt(np.arange(1, d, dtype=float)), 1) * 0.1]
        lb = open_system.Lindblad.prepare(h, c)
        rho = np.zeros((d, d), dtype=complex)
        rho[-1, -1] = 1.0
        ring = [0.8 + 0.02 * k for k in range(n + 4)]
        return (lambda t: lb.propagate(rho, t)), ring

    return Workload("open_system_lindblad_d24_propagate", make_ring, inner_reps=1)


def catalog() -> list[Workload]:
    return [
        _sim_workload("aligo_sim_default", "aligo", "auto", inner_reps=5),
        _sim_workload("aligo_sim_1t", "aligo", 1, inner_reps=2),
        _sim_workload("voyager_sim_default", "voyager", "auto", inner_reps=5),
        _sim_workload("voyager_sim_1t", "voyager", 1, inner_reps=2),
        _vg_workload("aligo_vg_1", "aligo", 1, "auto", inner_reps=2),
        _vg_workload("aligo_vg_b128_10t", "aligo", 128, 10, inner_reps=1),
        _vg_workload("aligo_vg_b128_14t", "aligo", 128, 14, inner_reps=1),
        _vg_workload("voyager_vg_1", "voyager", 1, "auto", inner_reps=2),
        _vg_workload("voyager_vg_b128_10t", "voyager", 128, 10, inner_reps=1),
        _vg_workload("voyager_vg_b128_14t", "voyager", 128, 14, inner_reps=1),
        _batch_workload("aligo_batch128_10t", "aligo", 128, 10),
        _batch_workload("aligo_batch128_14t", "aligo", 128, 14),
        _batch_workload("voyager_batch128_10t", "voyager", 128, 10),
        _batch_workload("voyager_batch128_14t", "voyager", 128, 14),
        _spatial_coupling(4, inner_reps=10),
        _spatial_coupling(8, inner_reps=5),
        _spatial_coupling(16, inner_reps=2),
        _spatial_maps_opd(),
        _spatial_project_screen(),
        _fock_squeezing_matrix(),
        _fock_squeeze(),
        _fock_passive(),
        _lindblad_prepare(),
        _lindblad_propagate(),
    ]
