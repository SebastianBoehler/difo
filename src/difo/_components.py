"""The cold profile's incidence projection and the three components that use it."""

from __future__ import annotations

import functools

from . import components as upstream
from ._lazy import jax, jnp, lax


@functools.cache
def _cos_asin_rule():
    # Built on first use, so that importing this module does not import JAX.
    @jax.custom_jvp
    def cos_asin(sine):
        projection = jnp.sqrt((1 - sine) * (1 + sine))
        if jnp.iscomplexobj(sine):
            # JAX's complex asin approaches its positive-real cut from below.
            on_cut = (sine.real > 1) & (sine.imag == 0)
            projection = jnp.where(on_cut, jnp.conj(projection), projection)
        return projection

    @cos_asin.defjvp
    def cos_asin_jvp(primals, tangents):
        (sine,), (tangent,) = primals, tangents
        # Match the JVP of JAX's asin, including the derivative it selects on the cut.
        return cos_asin(sine), -sine * (tangent * lax.rsqrt(1 - lax.square(sine)))

    return cos_asin


def _cos_asin(sine):
    return _cos_asin_rule()(sine)


def incidence_angle_right(alpha, refractive_index_left, refractive_index_right):
    sine = refractive_index_left / refractive_index_right * jnp.sin(jnp.radians(alpha))
    return _cos_asin(sine)


def _reflectivity_right(reflectivity, tuning, frequency, n_left, n_right, alpha):
    return -jnp.sqrt(reflectivity) * jnp.exp(
        -1j * upstream.phase_shift(tuning, frequency, n_right) * incidence_angle_right(alpha, n_left, n_right)
    )


def _surface(parameters):
    loss, reflectivity, tuning, frequency, n_left, n_right, alpha = parameters[:7]
    reflection = (1 - loss) * reflectivity
    transmission = (1 - loss) * (1 - reflectivity)
    left = upstream.reflectivity_left(reflection, tuning, frequency, n_left, alpha)
    left_phase = upstream.phase_shift(tuning, frequency, n_left) * upstream.incidence_angle_left(alpha)
    right_phase = upstream.phase_shift(tuning, frequency, n_right) * incidence_angle_right(alpha, n_left, n_right)
    # exp(i (pi/2 + d)) written as i exp(i d): the quadrature phase is exact (a rounded pi/2
    # leaves a real part of 6e-17 of the amplitude on every untuned transmission)
    through = -1j * jnp.sqrt(transmission) * jnp.exp(1j * (0.5 * (left_phase - right_phase)))
    right = _reflectivity_right(reflection, tuning, frequency, n_left, n_right, alpha)
    return upstream.standardize_output([left, through, right])


def _force_calculation_right(parameters):
    projection = incidence_angle_right(*parameters[:3])
    return upstream.standardize_output([projection / (upstream.C_LIGHT * upstream.X_SCALE)])


def _corrected_optomechanical_phase_right(parameters):
    frequency, tuning, reflectivity, loss, n_left, n_right, alpha = parameters[:7]
    reflection = (1 - loss) * reflectivity
    phase = 1j * upstream.X_SCALE * 2 * jnp.pi / upstream.LAMBDA * incidence_angle_right(alpha, n_left, n_right)
    factor = (
        jnp.conj(upstream.tuning_correction(parameters))
        * -1
        * phase
        * _reflectivity_right(reflection, tuning, frequency, n_left, n_right, alpha)
    )
    return -upstream.standardize_output([factor])


_COLD_COMPONENTS = {
    upstream.surface: _surface,
    upstream.force_calculation_right: _force_calculation_right,
    upstream.corrected_optomechanical_phase_right: _corrected_optomechanical_phase_right,
}
COLD_FUNCTIONS = tuple(_COLD_COMPONENTS.get(fn, fn) for fn in upstream.FUNCTIONS)
