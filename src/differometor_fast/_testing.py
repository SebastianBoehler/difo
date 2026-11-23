"""Private hooks for this package's own tests. Not part of the API."""

from __future__ import annotations

import contextlib

from . import _profile


@contextlib.contextmanager
def legacy_model():
    """Within the block ``run_build_step`` builds differometor 0.0.5's model: the arrays of
    differometor's own builder, without the corrections of ``differometor_fast.physics``.
    The regression tests compare engines on these arrays with the differometor package."""
    saved = _profile._legacy_model
    _profile._legacy_model = True
    try:
        yield
    finally:
        _profile._legacy_model = saved
