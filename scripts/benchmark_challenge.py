"""Run the official START Hack benchmark with the package's public drop-in API.

Usage: python scripts/benchmark_challenge.py /path/to/challenge [benchmark.py options]
"""

import sys
from pathlib import Path


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    repo = Path(sys.argv.pop(1)).resolve()
    benchmark = repo / "benchmark.py"
    source = benchmark.read_text()
    # Keep the official timers and validator. Close over the setup arrays so the
    # sparse engine can inspect the index arrays at trace time.
    edits = (
        (
            "import differometor as df",
            "import differometor as upstream\n"
            "import differometor_fast as df\n"
            "import warnings\n"
            'warnings.filterwarnings("error", message="differometor_fast.simulate got traced index arrays")',
            1,
        ),
        ("Path(df.__file__)", "Path(upstream.__file__)", 1),
        (
            'compile_phase("forward", "Forward", forward_with_pullback, parameters, arrays)',
            'compile_phase("forward", "Forward", lambda p: forward_with_pullback(p, arrays), parameters)',
            1,
        ),
        ("forward(parameters, arrays)", "forward(parameters)", 2),
        ("jax.jit(loss_only)", "jax.jit(lambda p, ports, target: loss_only(p, arrays, ports, target))", 1),
        ("add(check_step), arrays, ports, expected)", "add(check_step), ports, expected)", 1),
        ("add(-check_step), arrays, ports, expected)", "add(-check_step), ports, expected)", 1),
    )
    for original, replacement, count in edits:
        if source.count(original) != count:
            raise ValueError(f"Unexpected benchmark.py source near {original!r}")
        source = source.replace(original, replacement)

    sys.path.insert(0, str(repo))
    sys.argv[0] = str(benchmark)
    exec(compile(source, str(benchmark), "exec"), {"__name__": "__main__", "__file__": str(benchmark)})


if __name__ == "__main__":
    main()
