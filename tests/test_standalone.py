"""The package without the differometor package: every import of it is refused."""

from test_cold_profile import _fresh

_BLOCK = """
import importlib.abc, sys

class _Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('differometor', 'dfbench', 'plotly'):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)

sys.meta_path.insert(0, _Refuse())
"""


def test_simulator_runs_without_differometor():
    _fresh(
        _BLOCK
        + """
import numpy as np
import differometor_fast as dff
from differometor_fast.setups import Setup, voyager, aligo, uifo
from differometor_fast.simulate import run, run_build_step, run_simulation_step, run_setups, simulate
from differometor_fast.components import power_detector, signal_detector, FUNCTIONS, F0
from differometor_fast.build import build, LINKING_FUNCTIONS, PORT_DICTS
from differometor_fast.utils import sigmoid_bounding, inverse_sigmoid_bounding, set_value, calculate_powers
assert Setup is dff.Setup and simulate is dff.simulate and run_build_step is dff.run_build_step
assert 'jax' not in sys.modules
dff.configure(eager='host')

# a setup written by hand, the stock ones, and a random UIFO
S = Setup()
S.add('laser', 'l0', power=2)
S.add('mirror', 'm1', transmissivity=0.01)
S.add('mirror', 'm2', transmissivity=0.001)
S.add('free_mass', 'm2sus', mass=1, target='m2')
S.space('l0', 'm1', length=1)
S.space('m1', 'm2', length=3000)
S.add('frequency', 'f', frequency=10)
S.add('signal', 'sig', target='m1_m2')
S.add('qnoised', 'noise', target='m2', port='right', direction='out')
S.add('detector', 'det', target='m2', port='right', direction='out')
frequencies = np.geomspace(5, 5000, 9)
carrier, signal, noise, detectors, *_ = run(S, [('f', 'frequency')], frequencies)
assert carrier.shape[1] == 1 and signal.shape[1] == 9 and noise.shape == (9,) and np.all(noise > 0)
assert np.all(np.isfinite(power_detector(carrier)))
for make in (voyager, aligo, lambda: uifo(size=2, random=True, random_seed=3)):
    setup, pairs = make()[:2]
    arrays, *_ = run_build_step(setup, [('f', 'frequency')], frequencies, pairs)
    outputs = simulate(**arrays)
    assert all(np.all(np.isfinite(v)) for v in outputs)
assert 'jax' not in sys.modules

# the same through JAX: jit, grad, vmap
import jax, jax.numpy as jnp
x = jnp.asarray(dff.initial_parameters(arrays)).real
static = {k: v for k, v in arrays.items() if k != 'optimized_parameters'}
loss = lambda x: jnp.sum(jnp.log(dff.simulate(x, **static)[2]))
value, gradient = jax.jit(jax.value_and_grad(loss))(x)
assert np.isfinite(value) and np.all(np.isfinite(gradient)) and np.any(gradient != 0)
batch = jax.jit(jax.vmap(loss))(jnp.stack([x, x * (1 + 1e-6)]))
assert abs(float(batch[0]) - float(value)) < 1e-9 * abs(float(value))
assert abs(float(jnp.sum(jnp.log(outputs[2]))) - float(value)) < 1e-9 * abs(float(value))
bounded = sigmoid_bounding(jnp.zeros(3), jnp.asarray([[0., 0., 0.], [1., 2., 4.]]))
assert np.allclose(bounded, [0.5, 1.0, 2.0])

# what does need the other packages says so
for call, word in ((dff.patch_differometor, 'differometor'), (lambda: dff.visualize_setup(S), 'Plotly')):
    try:
        call()
    except ImportError as error:
        assert word in str(error), error
    else:
        raise AssertionError(f'{word} was not needed')
assert not any(name.split('.')[0] in ('differometor', 'dfbench', 'plotly') for name in sys.modules)
""",
        timeout=600,
    )
