"""Cross-check finite-cutoff Fock squeezing and heralding against esQueranto."""

import json

import numpy as np

from difo.fock_density import FockSpace

REF_COMMIT = "f1020c5ba6f30bf7a47a87ea5169da759633add0"


def compare():
    from jax import config

    config.update("jax_enable_x64", True)
    import esQueranto as eq
    from esQueranto.theory.fock import basis_occupations

    cutoff = 8
    errors = []
    for modes in (1, 2):
        space = FockSpace(modes, cutoff=cutoff)
        ref_space = eq.space(modes, cutoff=cutoff, truncation="global")
        ref_basis = {tuple(p): i for i, p in enumerate(basis_occupations(modes, cutoff, "global"))}
        ket = np.zeros(len(space.occupations))
        for initial in ((0,), (1,), (2,)) if modes == 1 else ((0, 0), (1, 0), (1, 1)):
            ket[:] = 0
            ket[space.occupations.index(initial)] = 1
            for r, phi in ((0.15, 0), (0.41, 0.62), (0.63, -1.2)):
                element = eq.sms(0, r, phi) if modes == 1 else eq.tms(0, 1, r, phi)
                eq_out = eq.simulate(eq.state(ref_space, initial), eq.circuit(element))
                expected = np.asarray(eq_out.data)[[ref_basis[p] for p in space.occupations]]
                gate = space.prepare_squeezing(0, None if modes == 1 else 1)
                actual = gate.matrix(r, phi) @ ket
                errors.append(float(np.max(abs(actual - expected))))

    space = FockSpace(2, cutoff=cutoff)
    ref_space = eq.space(2, cutoff=cutoff, truncation="global")
    ket = np.zeros(len(space.occupations))
    ket[space.occupations.index((1, 0))] = 1
    r, phi, theta = 0.41, 0.62, 0.37
    c, s = np.cos(theta), np.sin(theta)
    u = np.array([[c, -s], [s, c]])
    actual = space.passive(space.squeeze(space.density(ket), 0, r, phi, other_mode=1), u)
    conditional, prob = space.project(actual, {1: 1})
    reference = eq.simulate(eq.state(ref_space, (1, 0)), eq.circuit(eq.tms(0, 1, r, phi), eq.bs(0, 1, theta)))
    out, ref_prob = eq.pnr(reference, measured_modes=(1,), outcome=(1,))
    pnr = np.array([space.pnr(conditional, {0: n}) for n in range(cutoff)])
    expected_pnr = np.asarray(eq.pnr(out))
    pnr_error = float(np.max(abs(expected_pnr - pnr)))
    prob_error = float(abs(ref_prob - prob))
    np.testing.assert_array_less([max(errors), prob_error, pnr_error], 5e-13)
    return {
        "reference_commit": REF_COMMIT,
        "reference_version": eq.__version__,
        "global_photon_cutoff": cutoff,
        "num_squeezing_cases": len(errors),
        "max_complex_amplitude_error": max(errors),
        "heralded_circuit_probability": prob,
        "heralded_probability_error": prob_error,
        "conditional_pnr_max_error": pnr_error,
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
