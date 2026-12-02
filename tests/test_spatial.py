import numpy as np
import pytest

from difo import spatial


def test_matched_bases_and_centred_selection_rule():
    assert spatial.modes(2) == ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
    basis = spatial.coupling_matrix(1 + 3j, 1 + 3j, order=6)
    np.testing.assert_allclose(basis, np.eye(len(basis)), atol=3e-15)
    forward = spatial.coupling_matrix(1 + 3j, 2 + 4j, order=6)
    backward = spatial.coupling_matrix(2 + 4j, 1 + 3j, order=6)
    np.testing.assert_allclose(forward, backward.conj().T, atol=3e-15)
    m = np.array(spatial.modes(6))
    reject = (m[:, None] % 2 != m[None, :] % 2).any(axis=-1)
    assert np.count_nonzero(forward[reject]) == 0


def test_hg_orthonormality_and_propagation():
    q = 1 + 3j
    t = np.linspace(-0.02, 0.02, 6001)
    u = spatial.hg_1d(t, q, order=5)
    products = u[..., :, None].conj() * u[..., None, :]
    np.testing.assert_allclose(np.trapezoid(products, t, axis=0), np.eye(6), atol=1e-12)
    z = 2.5
    start, end = spatial.hg_1d(0, q, order=2), spatial.hg_1d(0, q + z, order=2)
    phase = np.angle(end[2] / end[0] / (start[2] / start[0]))
    expected = 2 * (np.angle(1j / (q + z)) - np.angle(1j / q))
    np.testing.assert_allclose(phase, expected, atol=1e-14)
    s = np.array([0, 3e-4])
    a = (2 + 1j) * np.array([0, 1, 0])
    reference = spatial.hg_1d(s, q, order=1)[:, 1] * spatial.hg_1d(s, 4j)[:, 0] * a[1]
    np.testing.assert_allclose(spatial.hg_field(s, s, q, a, order=1, q_y=4j), reference)


def test_complex_overlap_matches_independent_quadrature():
    x = np.linspace(-0.02, 0.02, 10001)
    q1, q2, qy1, qy2 = 1 + 3j, 2 + 4j, 0.3 + 2.3j, -1.1 + 3.7j

    def numerical_overlap(a, b):
        source = spatial.hg_1d(x, a, order=4)
        target = spatial.hg_1d(x, b, order=4)
        return np.trapezoid(target.conj()[:, :, None] * source[:, None, :], x, axis=0)

    hx, hy = (numerical_overlap(*pair) for pair in [(q1, q2), (qy1, qy2)])
    nx, ny = map(np.array, zip(*spatial.modes(4)))
    expected = hx[nx[:, None], nx] * hy[ny[:, None], ny]
    actual = spatial.coupling_matrix(q1, q2, order=4, q_y_in=qy1, q_y_out=qy2)
    np.testing.assert_allclose(actual, expected, atol=3e-14)
    np.testing.assert_allclose(
        spatial.coupling_matrix([q1, q2], q2, order=4)[0],
        spatial.coupling_matrix(q1, q2, order=4),
    )


def test_truncation_not_power_loss():
    small = spatial.coupling_matrix(1j, 2j, order=0)
    big = spatial.coupling_matrix(1j, 2j, order=12)

    def p(a):
        return np.sum(np.abs(a[:, 0]) ** 2)

    assert p(small) < p(big) < 1
    assert 1 - p(big) < 1e-6


def test_input_validation():
    with pytest.raises(ValueError, match="wavelength"):
        spatial.hg_1d(0, 1j, 0)
    with pytest.raises(ValueError, match="q must be"):
        spatial.coupling_matrix(1 + 0j, 2j)
    with pytest.raises(ValueError, match="order"):
        spatial.modes(-1)
    with pytest.raises(ValueError, match="amplitude"):
        spatial.hg_field(0, 0, 2j, [0, 1], order=1)


def test_jax_jit_vmap_and_gradient():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    def objective(z):
        k = spatial.coupling_matrix(z + 3j, 2 + 4j, order=4)
        return jnp.abs(k[0, 0]) ** 2

    z = 0.2
    delta = 1e-5
    numerical = (objective(z + delta) - objective(z - delta)) / (2 * delta)
    np.testing.assert_allclose(jax.jit(jax.grad(objective))(z), numerical, rtol=2e-8)
    np.testing.assert_allclose(jax.jit(jax.vmap(objective))(jnp.array([z, 1.0])), [objective(z), objective(1.0)])
    phased = jax.jit(lambda x: spatial.hg_field(x, 0.0, 1 + 3j, [1, 0, 0], order=1))
    np.testing.assert_allclose(phased(z / 100), spatial.hg_field(z / 100, 0, 1 + 3j, [1, 0, 0], order=1))


def test_optional_finesse_crosscheck():
    bh = pytest.importorskip("finesse.knm.bayerhelms")
    for order in (0, 4, 8):
        qx1, qx2, qy1, qy2 = 1 + 3j, 2 + 4j, 0.3 + 2.3j, -1.1 + 3.7j
        ref = bh.make_bayerhelms_matrix(qx1, qx2, qy1, qy2, 0, 0, maxtem=order, parallel=False)
        np.testing.assert_array_equal(spatial.modes(order), ref.modes)
        value = spatial.coupling_matrix(qx1, qx2, q_y_in=qy1, q_y_out=qy2, order=order)
        np.testing.assert_allclose(value, np.asarray(ref.data), atol=3e-13)


def test_misalignment_matches_independent_quadrature_and_centered_limit():
    x = np.linspace(-0.02, 0.02, 10001)
    q1, q2 = 1 + 3j, 2 + 4j
    offset, tilt, wavelength = 0.0007, 45e-6, 1064e-9
    a = spatial.hg_1d(x - offset, q1, wavelength, order=4)
    b = spatial.hg_1d(x, q2, wavelength, order=4)
    ramp = np.exp(2j * np.pi / wavelength * np.sin(tilt) * x)
    numerical = np.trapezoid(b.conj()[:, :, None] * a[:, None, :] * ramp[:, None, None], x, axis=0)
    # Modes with y order zero; a matched y-axis gives unit overlap.
    indices = [i for i, (_, y) in enumerate(spatial.modes(4)) if y == 0]
    k = spatial.misaligned_coupling_matrix(
        q1, q2, order=4, q_y_in=q2, offset_x=offset, tilt_x=tilt, wavelength=wavelength
    )
    np.testing.assert_allclose(k[np.ix_(indices, indices)], numerical, atol=2e-14)
    np.testing.assert_allclose(
        spatial.misaligned_coupling_matrix(q1, q2, order=4),
        spatial.coupling_matrix(q1, q2, order=4),
        atol=2e-14,
    )


def test_finesse_small_angle_sign_convention():
    bh = pytest.importorskip("finesse.knm.bayerhelms")
    source, target, tilt = 1 + 3j, 2 + 4j, 25e-6
    k = spatial.misaligned_coupling_matrix(source, target, order=6, tilt_x=tilt)
    ref = bh.make_bayerhelms_matrix(source, target, source, target, -tilt, 0, maxtem=6, parallel=False)
    np.testing.assert_allclose(k, np.asarray(ref.data), rtol=0, atol=1e-10)
