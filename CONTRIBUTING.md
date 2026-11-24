# Contributing to difo

Bug reports, measurements on other hardware, new setups and code are all welcome. This page
says how to set up a checkout, what a change has to show before it is merged, and where
things live.

## Set up

difo needs Python 3.11–3.13 and, for the native kernel, a C++17 compiler (Clang or GCC).

```bash
git clone https://github.com/SebastianBoehler/difo
cd difo
python -m venv .venv && source .venv/bin/activate
pip install -e ".[jax,dev]"        # JAX, pytest, ruff, dfbench and the differometor regression oracle
python scripts/build_native.py     # an editable install does not build the C++ kernel by itself
python -c "from difo import _native; print('native kernel:', _native.available())"
```

`pip install -e ".[jax,test]"` is enough for everything except the dfbench integration; those
tests skip when dfbench is missing. Without the kernel the package still works (NumPy host
engine and JAX engine), and the kernel-only tests skip.

## Check your change

```bash
ruff check . && ruff format --check .
pytest -m "not slow"     # about 7 minutes on an Apple M4 Max; run this before every push
pytest                   # everything, about 20 minutes: parity, objective swap, health screen
```

CI runs the first two on Linux and macOS for every supported Python.

A change to the solver has to keep the numbers:

* **Parity.** `tests/test_parity.py`, `tests/test_dropin.py`, `tests/test_host.py` and
  `tests/test_fused.py` compare every engine with a refined reference. If you add an engine
  path, add it to these comparisons instead of writing a looser test.
* **Physics.** The model is checked entry by entry against Finesse 3. A change to
  `build`, `components` or `physics` needs `python scripts/finesse_suite.py` to pass with
  Finesse installed (`pip install finesse`; it is not a dependency), and the recorded values in
  `tests/data/finesse_reference.json` to be updated if the model moved on purpose. See
  [docs/accuracy.md](docs/accuracy.md).
* **Speed.** Claims need a measurement: `python scripts/bench_matrix.py` (setup × workload,
  one fresh process per cell) before and after, with the machine named. Put the table in the
  pull request. [docs/benchmarks.md](docs/benchmarks.md) describes the method.

## Where things are

| path | what |
|---|---|
| `src/difo/setups.py`, `components.py`, `build.py` | setups, optical components, the NumPy builder |
| `src/difo/physics.py` | the model corrections that make the build agree with Finesse 3 |
| `src/difo/dropin.py`, `_profile.py` | `simulate`, `run`, engine selection, `configure` |
| `src/difo/_native*.py`, `_native_src/` | the C++ kernel and its ctypes binding |
| `src/difo/_fused.py`, `_host.py` | the NumPy host engine and the JAX-free API |
| `src/difo/_engine.py`, `_sparselu.py`, `_schur.py` | the JAX engine |
| `src/difo/uifo.py`, `grids.py` | the dfbench integration |
| `scripts/` | benchmarks, parity and Finesse suites, figure generators |
| `docs/` | method, accuracy, benchmarks, GPU notes |

The figures in `docs/assets/` are generated: `uv run scripts/make_banner.py --png`,
`python scripts/make_architecture.py` and `python scripts/make_benchmark_chart.py`. Edit the
script, not the SVG.

## Pull requests

* One topic per pull request; small ones are reviewed faster.
* Say what changed, how you checked it and on which machine you measured.
* Add a line to `CHANGELOG.md` for anything a user can observe.
* New files need no license header. By contributing you agree that your work is released under
  the [MIT License](LICENSE). Code adapted from another project needs that project's license to
  allow it and an entry in `NOTICE`.

## Reporting bugs

Open an issue with the smallest script that shows the problem, the output of
`python -c "import difo, sys, platform; print(difo.__version__, sys.version, platform.platform())"`,
your JAX version and whether the native kernel loaded. For a wrong number, say what you compared
it with (Finesse, an analytic result, another engine) and how far off it is.

Security problems: see [SECURITY.md](SECURITY.md). Conduct: see [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
