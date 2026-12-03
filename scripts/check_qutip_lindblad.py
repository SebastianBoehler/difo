"""Cross-check Difo's small Lindblad solver against a separate QuTiP installation."""

import json

import numpy as np

from difo.open_system import Lindblad


def compare():
    import qutip

    rng = np.random.default_rng(20261203)
    errors, trace_errors = [], []
    for n in (2, 3, 5):
        h = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        h = 0.4 * (h + h.conj().T)
        jumps = [0.15 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) for _ in range(2)]
        x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        rho = x @ x.conj().T
        rho /= rho.trace().real
        plan = Lindblad.prepare(h, jumps)
        times = np.linspace(0, 3.2, 17)
        reference = qutip.mesolve(
            qutip.Qobj(h),
            qutip.Qobj(rho),
            times,
            [qutip.Qobj(v) for v in jumps],
            options={"method": "dop853", "atol": 1e-13, "rtol": 1e-13, "normalize_output": False},
        )
        for t, q in zip(times, reference.states):
            actual = plan.propagate(rho, t)
            errors.append(float(np.max(abs(actual - q.full()))))
            trace_errors.append(float(abs(np.trace(actual) - 1)))
            assert np.min(np.linalg.eigvalsh(actual)) > -1e-12
    np.testing.assert_array_less([max(errors), max(trace_errors)], [5e-12, 1e-13])
    return {
        "qutip_version": qutip.__version__,
        "dimensions": [2, 3, 5],
        "density_matrices_compared": len(errors),
        "max_density_element_error": max(errors),
        "max_trace_error": max(trace_errors),
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
