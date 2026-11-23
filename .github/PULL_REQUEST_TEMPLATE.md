## What this changes

<!-- One or two sentences. Link the issue if there is one. -->

## How it was checked

<!-- Tests you ran; for solver changes the parity result, for speed claims the before/after
     table from scripts/bench_matrix.py and the machine it ran on. -->

## Checklist

- [ ] `ruff check . && ruff format --check .`
- [ ] `pytest -m "not slow"` passes
- [ ] Solver or model change: the parity tests pass (`pytest tests/test_parity.py tests/test_dropin.py tests/test_host.py`); a model change also passes `scripts/finesse_suite.py`
- [ ] User-visible change: a line in `CHANGELOG.md` and the docs are updated
