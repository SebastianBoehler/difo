import numpy as np
import pytest


def test_prepared_scan_matches_direct_solve_for_multiple_modes_and_sample_shapes():
    from difo.spatial_network import PortNetwork

    links = [
        ("laser", "a", [0.8, 0.6j]),
        ("a", "b", [0.9, 0.7]),
        ("b", "a", [0.92, 0.5j]),
        ("b", "readout", [0.4j, 0.2j]),
    ]
    n = PortNetwork(links, {"laser": [1, 0.1]})
    phase = np.linspace(-1, 1, 21).reshape(3, 7)
    sweep = n.prepare_phase_scan("b", "a", ports=["a", "readout"])
    got = sweep(phase)
    assert got.shape == (3, 7, 2, 2)
    for idx in np.ndindex(phase.shape):
        p = np.exp(1j * phase[idx])
        modified = links.copy()
        modified[2] = ("b", "a", np.array(links[2][2]) * p)
        expected = PortNetwork(modified, {"laser": [1, 0.1]}).solve(["a", "readout"])
        np.testing.assert_allclose(got[idx], expected, atol=1e-13)
    np.testing.assert_allclose(sweep(0), n.solve(["a", "readout"]), atol=1e-13)
    with pytest.raises(ValueError, match="edge"):
        n.prepare_phase_scan("laser", "b")


def test_singular_scan_point_is_reported():
    from difo.spatial_network import PortNetwork

    n = PortNetwork([("a", "a", -1)], {"a": 1})
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        n.prepare_phase_scan("a", "a")(np.pi)


def test_optional_finesse_dual_recycled_michelson_port_fields():
    pytest.importorskip("finesse")
    from scripts.bench_hom_network import compare

    result = compare(241)
    assert len(result["ports"]) == 6
    assert result["max_complex_field_error"] < 3e-10


def test_optional_finesse_traced_cavity_with_injected_even_modes():
    finesse = pytest.importorskip("finesse")
    from difo.spatial import modes
    from difo.spatial_cavity import FabryPerot
    from difo.spatial_network import PortNetwork, mirror, paraxial_space, space

    idx = modes(2)
    excited = [(0, 0), (2, 0), (0, 2)]
    coeffs = np.array([0.75, 0.20, 0.05])
    shifts = np.array([0.0, 27.0, -13.0])
    c = FabryPerot.prepare(1, 2.5, 2.5, r_in=0.98, t_in=0.02, r_end=0.97, t_end=0.03)
    source = np.zeros(len(idx), dtype=complex)
    model = finesse.Model()
    model.parse("""
        l L P=1
        m I R=0.98 T=0.02 Rc=-2.5
        m E R=0.97 T=0.03 Rc=2.5
        s input L.p1 I.p1 L=0
        s arm I.p2 E.p1 L=1
        cav fp I.p2.o
        modes(maxtem=2)
    """)
    model.phase_config(zero_tem00_gouy=True, zero_k00=False)
    for k, ((n, m), power, shift) in enumerate(zip(excited, coeffs, shifts)):
        model.L.tem(n, m, power, shift)
        # Finesse tem() coefficients are defined at the waist, then referred to the input plane.
        modal_phase = (n + m) * np.arctan2(c.q_x.real, c.q_x.imag)
        source[idx.index((n, m))] = np.sqrt(power) * np.exp(1j * (np.deg2rad(shift) + modal_phase))
        model.parse(
            f"ad src{k} L.p1.o f=0 n={n} m={m}\nad circ{k} I.p2.o f=0 n={n} m={m}\nad trans{k} E.p2.o f=0 n={n} m={m}"
        )

    links = (
        space("L.p1", "I.p1")
        + mirror("I", r=0.98, t=0.02)
        + paraxial_space("I.p2", "E.p1", 1, q_x=c.q_x, q_y=c.q_y, order=2)
        + mirror("E", r=0.97, t=0.03)
    )
    network = PortNetwork(links, {"L.p1.o": source})
    solve = network.prepare_phase_scan("E.p1.i", "E.p1.o", ["I.p2.o", "E.p2.o"])
    ref = model.run("xaxis(E.phi, lin, -90, 90, 90)")
    out = solve(np.deg2rad(2 * ref.x1))
    for k, mode in enumerate(excited):
        np.testing.assert_allclose(ref[f"src{k}"], source[idx.index(mode)], atol=1e-12)
        np.testing.assert_allclose(out[:, idx.index(mode), 0], ref[f"circ{k}"], atol=1e-10)
        np.testing.assert_allclose(out[:, idx.index(mode), 1], ref[f"trans{k}"], atol=1e-10)


def test_mode_coupling_and_prepared_scan_agree_with_full_block_equations():
    from difo.spatial_network import PortNetwork

    coupling = np.array([[0.7, 0.1j], [0.2j, 0.6]])
    feedback = np.array([[0.2, 0.13j], [0.05j, 0.35]])
    launch = np.array([1.0, 0.03j])
    network = PortNetwork([("a", "b", coupling), ("b", "a", feedback)], {"a": launch})
    phase = np.linspace(-np.pi, np.pi, 523).reshape(1, -1)
    got = network.prepare_phase_scan("b", "a")(phase)
    a = np.linalg.solve(
        np.eye(2) - np.exp(1j * phase[..., None, None]) * feedback @ coupling,
        np.broadcast_to(launch[:, None], (*phase.shape, 2, 1)),
    )[..., 0]
    b = a @ coupling.T
    np.testing.assert_allclose(got, np.stack((a, b), axis=-1), atol=1e-14)
    np.testing.assert_allclose(network.solve(), network.prepare_phase_scan("b", "a")(0), atol=1e-14)


def test_optional_finesse_curved_reflection_map_mixes_modes_in_network():
    pytest.importorskip("finesse")
    from scripts.bench_hom_mapped_network import compare

    result = compare(4, 121)
    assert result["modes"] == 15
    assert len(result["readout_modes"]) == 6
    assert result["max_complex_field_error"] < 3e-10


def test_modal_feedback_is_differentiable_through_misalignment():
    jax = pytest.importorskip("jax")
    from difo.spatial import misaligned_coupling_matrix
    from difo.spatial_network import PortNetwork

    def power(tilt):
        c = misaligned_coupling_matrix(2j, 2j, order=2, tilt_x=tilt)
        network = PortNetwork([("a", "b", c), ("b", "c", 0.6), ("c", "a", 0.8)], {"a": np.eye(6)[0]})
        field = network.solve(["b"])[0, 0]
        return (field * field.conj()).real

    tilt, h = 1e-5, 1e-10
    fd = (power(tilt + h) - power(tilt - h)) / (2 * h)
    np.testing.assert_allclose(jax.jit(jax.grad(power))(tilt), fd, rtol=1e-6)
