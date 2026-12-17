"""Allow ``python -m tools.harness`` execution."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
