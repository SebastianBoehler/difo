"""Keep the optical solve, compensated readout and pullback in one JAX program."""

import numpy as np

from ._compensated_jax import Pattern
from ._lazy import jax, jnp


def sensitivity(solve, ports, detector):
    # One compensated dot product per point. Negate the residual of a zero RHS.
    count = len(ports)
    pattern = Pattern([0] * (2 * count), np.arange(2 * count), 1)
    signs = jnp.asarray([1.0, -1.0][:count])[:, None]
    indices = np.asarray(ports)

    def function(x):
        (carrier, signal, noise), pullback = jax.vjp(solve, x)
        n, points = carrier.shape[0], signal.shape[1]
        fields = carrier[indices]
        upper, lower = signal[indices], signal[n + indices]
        coeff = jnp.concatenate((signs * fields.conj(), signs * fields))
        terms = jnp.concatenate((upper, lower))
        zeros = jnp.zeros((1, points), dtype=carrier.dtype)
        transfer = (
            -pattern.residual(coeff[:, 0], zeros, terms)[0]
            if carrier.shape[1] == 1
            else -jax.vmap(lambda a, b: pattern.residual(a, zeros[:, 0], b)[0], in_axes=1)(coeff, terms)
        )
        spectrum = noise.reshape(-1, points)
        selected = spectrum[detector]
        mag = jnp.abs(transfer)
        value = jnp.log(selected / mag).mean()
        # Differentiate the mathematical dot product, not the rounding corrections.
        bar = -signs * (transfer / mag).conj() / mag / points
        dc = (bar * upper).conj() + bar * lower
        if carrier.shape[1] == 1:
            dc = dc.sum(axis=1, keepdims=True)
        cbar = jnp.zeros_like(carrier).at[indices].add(dc)
        sbar = jnp.zeros_like(signal).at[indices].add(bar * fields.conj())
        sbar = sbar.at[n + indices].add(bar * fields)
        nbar = jnp.zeros_like(spectrum).at[detector].set(1 / points / selected)
        return value, pullback((cbar, sbar, nbar.reshape(noise.shape)))[0]

    return function
