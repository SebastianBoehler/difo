# Migrating from differometor

difo keeps Differometor's API and includes its setups, components and builder, so existing
code moves by changing the import. It does not need the differometor package.

| differometor | difo |
|---|---|
| `import differometor as df` | `import difo as df` |
| `from differometor.setups import Setup, voyager, aligo, uifo` | `from difo.setups import ...` |
| `from differometor.simulate import run, run_build_step, simulate` | `from difo.simulate import ...` |
| `from differometor.components import power_detector, signal_detector` | `from difo.components import ...` |
| `from differometor.utils import sigmoid_bounding, calculate_sensitivities` | `from difo.utils import ...` |
| `from differometor.build import build, LINKING_FUNCTIONS` | `from difo.build import ...` |

`Setup`, `setups`, `run`, `run_setups`, `run_build_step`, `run_simulation_step` and `simulate`
take the same arguments and return the same shapes. `visualize_setup` needs Plotly
(`pip install "difo[plot]"`).

## What changes

* **Results.** The model is Finesse 3's, which differs from differometor 0.0.5's in four places
  ([accuracy.md](accuracy.md)): strain transfer functions and quantum noise of the stock setups
  move by less than 1e-9, laser-noise couplings by up to 8 %, and a setup with an open port of
  a directional beamsplitter or a `nothing` gains its vacuum noise. The solves are refined, so
  results are also closer to the exact solution of the model ([numerics.md](numerics.md)).
* **Array types.** In a process that has not imported JAX, the build and plain `simulate` calls
  return NumPy arrays; once JAX is imported they return JAX arrays.
* **`jit`.** Install `difo[jax]`. Close over the build arrays and pass only `optimized_parameters` through `jit`,
  `grad` or `vmap`: the engines plan their sparse solves from the concrete index arrays.
  `run_simulation_step(arrays, jit_simulation=True)` does that for you. A call whose index
  arrays are traced (`jax.jit(df.simulate)(**arrays)`) still works: it falls back to the dense
  solver and warns.

```python
arrays, *_ = df.run_build_step(setup, [("f", "frequency")], frequencies, pairs)
x0 = df.initial_parameters(arrays)       # the build leaves optimized_parameters=None here
arrays.pop("optimized_parameters")
loss = jax.jit(jax.value_and_grad(lambda x: jnp.sum(jnp.log(df.simulate(x, **arrays)[2]))))
```

## Code that must keep importing differometor

A library you do not control can be routed through difo; this is the only feature that needs
the differometor package installed:

```python
import difo
difo.patch_differometor()                # differometor.simulate / run / run_build_step / run_simulation_step
with difo.patch_differometor():          # or only inside a block
    differometor.run(setup, [("f", "frequency")], frequencies)
difo.unpatch_differometor()
```

Names bound before patching (`from differometor import simulate`) keep the original. Setups
made by either package build in both.
