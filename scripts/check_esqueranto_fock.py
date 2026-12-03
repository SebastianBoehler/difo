"""Cross-check passive Fock probabilities against an external esQueranto install.

The reference pins a different JAX version. Use its own environment and
PYTHONPATH=src to load Difo's NumPy implementation without installing its extras.
"""

import json

import numpy as np

from difo.fock import FockPlan, group_counts, vacuum_loss

REF_COMMIT = "f1020c5ba6f30bf7a47a87ea5169da759633add0"


def compare():
    from jax import config

    config.update("jax_enable_x64", True)
    import esQueranto as eq

    plan = FockPlan.prepare([(1, 1)])
    real_loss = FockPlan.prepare([(2,)], output_modes=2)
    s = eq.space(2, cutoff=2)
    single = eq.space(1, cutoff=2)
    error = 0.0
    count = 0
    for theta in np.linspace(0, np.pi / 2, 13):
        for phi in (0.0, 0.3, -1.7):
            t, r = np.cos(theta), np.exp(1j * phi) * np.sin(theta)
            splitter = np.array([[t, -r.conjugate()], [r, t]])
            fixed = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
            transfer = fixed @ np.diag([np.exp(0.7j), 1]) @ splitter
            actual = group_counts(plan.occupations, plan.evolve(transfer), ((0,),))
            circuit = eq.circuit(eq.bs(0, 1, theta, phi), eq.ps(0, 0.7), eq.bs(0, 1, np.pi / 4))
            state = eq.simulate(eq.state(s, (1, 1)), circuit)
            target = {key: float(eq.pnr(state, measured_modes=(0,), outcome=key)[1]) for key in actual}
            error = max(error, *(abs(actual[key] - target[key]) for key in actual))
            count += 1
    loss_error = 0.0
    for eta in np.linspace(0, 1, 9):
        actual = group_counts(real_loss.occupations, real_loss.evolve(vacuum_loss([[1]], [eta])), ((0,),))
        state = eq.simulate(eq.state(single, (2,)), eq.circuit(eq.lossy_channel(0, eta)))
        target = np.asarray(eq.pnr(state))
        loss_error = max(loss_error, *(abs(actual[(k,)] - target[k]) for k in range(3)))
    np.testing.assert_array_less([error, loss_error], 2e-13)
    return {
        "reference_commit": REF_COMMIT,
        "reference_version": eq.__version__,
        "mach_zehnder_cases": count,
        "two_photon_pnr_max_abs_error": error,
        "loss_cases": 9,
        "loss_pnr_max_abs_error": loss_error,
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
