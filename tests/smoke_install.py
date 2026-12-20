"""Verify an installed artifact in an isolated Python environment."""

import argparse
import platform
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np

import difo
from difo import _native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("native", "numpy", "jax"))
    args = parser.parse_args()

    assert "jax" not in sys.modules, "importing difo must not import JAX"
    assert difo.info()["last_call"] is None
    assert "jax" not in sys.modules, "difo.info() must not import JAX"
    setup, parameters = difo.setups.aligo()
    pairs = [("f", "frequency")]
    frequencies = np.geomspace(20, 1000, 5)

    if args.engine == "jax":
        import jax

        arrays, *_ = difo.run_build_step(setup, pairs, frequencies, parameters)
        x = difo.initial_parameters(arrays).real
        arrays.pop("optimized_parameters")
        outputs = jax.jit(lambda p: difo.simulate(p, **arrays))(x)
        assert all(isinstance(output, jax.Array) for output in outputs)
        print("JAX", jax.__version__)
    else:
        assert find_spec("jax") is None, "the core install must not install JAX"
        assert _native.available() == (args.engine == "native")
        outputs = difo.run(setup, pairs, frequencies, parameters)[:3]
        assert difo.info()["last_call"]["engine"] == args.engine
        assert "jax" not in sys.modules

        arrays, *_ = difo.run_build_step(setup, pairs, frequencies, parameters)
        x = difo.initial_parameters(arrays).real
        arrays.pop("optimized_parameters")
        loss, grad = difo.value_and_grad(difo.losses.mean_log_noise, x, arrays)
        assert np.isfinite(loss) and np.all(np.isfinite(grad))
        if args.engine == "native":
            if (
                sys.platform == "darwin"
                and platform.machine() == "arm64"
                and int(platform.mac_ver()[0].split(".")[0]) >= 15
            ):
                # Hosted runners can check the ABI and shader without a GPU or JAX.
                metal = Path(difo.__file__).parent / "metal"
                assert (metal / "solve.metal").is_file()
                from difo.metal.bridge import library

                lib = library()
                assert lib.precise_create and lib.screen_create
            bout = difo.simulate_batch(np.stack([x, x * (1.0 - 1e-6)]), arrays)
            np.testing.assert_allclose(bout[2][0], outputs[2], rtol=1e-12, atol=0)

    assert all(np.isfinite(output).all() for output in outputs)
    assert np.all(outputs[2] > 0)
    print(f"difo {difo.__version__} with NumPy {np.__version__}: {args.engine} smoke passed")


if __name__ == "__main__":
    main()
