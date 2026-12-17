"""Fast correctness and gradient gates for Wave 1-4 verification."""

from __future__ import annotations

import ctypes
import hashlib
import math
from pathlib import Path

import numpy as np

import difo
from difo import _autotune, _host, _native, losses, setups


def output_digest(*arrays: np.ndarray) -> str:
    """Stable SHA-256 prefix over all output arrays after checking finiteness."""
    h = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        if not np.all(np.isfinite(a)):
            raise AssertionError("Non-finite value encountered in simulation output")
        h.update(a.dtype.str.encode())
        h.update(repr(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def verify_sources():
    """Reject a kernel left over from a different checkout or source edit."""
    from scripts.build_native import source_digest

    package = Path(difo.__file__).resolve().parent
    library = _native._library()
    try:
        digest = library.difo_source_sha256
    except AttributeError as exc:
        raise RuntimeError("Native source ID missing. Run python scripts/build_native.py") from exc
    digest.argtypes = []
    digest.restype = ctypes.c_char_p
    actual = digest().decode("ascii")
    if actual != source_digest(package):
        raise RuntimeError("Stale native kernel. Run python scripts/build_native.py")
    return actual


def verify_native_abi() -> dict:
    """Verify native kernel availability and ABI version/stats handshake."""
    if not _native.available():
        raise AssertionError("Native C++ kernel is not available")
    source = verify_sources()
    setup, pairs = setups.aligo()
    arrays, *_ = difo.run_build_step(setup, [("f", "frequency")], np.array([[100.0]]), pairs)
    x = np.asarray(difo.initial_parameters(arrays)).real
    arrays.pop("optimized_parameters")
    out = difo.simulate(x, **arrays)
    digest = output_digest(*out)
    ctx = _host.front(arrays).context._native
    if ctx is None:
        raise AssertionError("Expected native context for aLIGO")
    stats = ctx.last_stats()
    if stats["forward_calls"] < 1:
        raise AssertionError(f"Expected forward_calls >= 1 in native stats, got {stats}")
    return {"source_sha256": source, "digest": digest, "stats": stats}


def verify_taylor_halving(loss_fn, x: np.ndarray, arrays: dict, *, seed: int = 0) -> dict:
    """Verify 2nd-order Taylor remainder halving along real & imaginary parameter directions.

    Because optical losses take abs/conj (non-holomorphic), we verify the bilinear/Wirtinger
    pairing Re(sum(grad * delta)) along both purely real and purely imaginary directions:
    |f(x + h d) - f(x) - h * Re(sum(grad * d))| scales as O(h^2), giving ~4x reduction
    when step h is halved.
    """
    rng = np.random.default_rng(seed)
    base_val, base_grad = difo.value_and_grad(loss_fn, x, arrays)
    if not (np.isfinite(base_val) and np.all(np.isfinite(base_grad))):
        raise AssertionError("Non-finite base loss or gradient")
    ratios = {}
    for label, unit in (
        ("real", rng.normal(size=x.shape)),
        ("imag", 1j * rng.normal(size=x.shape)),
    ):
        x_eval = x if label == "real" else x.astype(np.complex128)
        v0, g0 = (float(base_val), base_grad) if label == "real" else difo.value_and_grad(loss_fn, x_eval, arrays)
        # Scale componentwise so parameters spanning 1e-5..4e3 (e.g. cavity detuning or 1-R) stay in smooth domain.
        scale = 5e-7 * np.minimum(np.maximum(np.abs(x_eval), 1e-4), 1.0)
        floor = 1e-12 * max(1.0, abs(v0))
        for multiplier in (1, 4):
            d = multiplier * unit * scale
            dir_deriv = float(np.sum(np.real(g0 * d)))
            errs = []
            for h in (1.0, 0.5):
                vh, gh = difo.value_and_grad(loss_fn, x_eval + h * d, arrays)
                rem = abs(float(vh) - v0 - h * dir_deriv)
                if not math.isfinite(rem) or not np.all(np.isfinite(gh)):
                    raise AssertionError(f"Non-finite Taylor evaluation ({label})")
                errs.append(rem)
            if errs[0] >= floor:
                break
        if max(errs) < floor:
            ratios[label] = None
            continue
        ratio = errs[0] / errs[1] if errs[1] > 0 else float("inf")
        if not 3.8 <= ratio <= 4.2:
            raise AssertionError(
                f"Taylor remainder halving failed ({label}): e(h)={errs[0]:.3e}, e(h/2)={errs[1]:.3e}, ratio={ratio:.3f}"
            )
        ratios[label] = ratio
    return ratios


def run_tier0() -> dict:
    """Run the fast gate across ABI, accuracy, engine identity, and Taylor halving."""
    abi_info = verify_native_abi()
    results = {"abi": abi_info, "cases": {}}
    for idx, (name, factory) in enumerate((("aligo", setups.aligo), ("voyager", setups.voyager))):
        setup, pairs = factory()
        freqs = np.geomspace(20.0, 5000.0, 100)
        arrays, ports, *_ = difo.run_build_step(setup, [("f", "frequency")], freqs, pairs)
        x = np.asarray(difo.initial_parameters(arrays)).real
        arrays.pop("optimized_parameters")
        out = difo.simulate(x, **arrays)
        engine = _autotune._last.get()["engine"]
        if engine != "native":
            raise AssertionError(f"Expected native engine for {name}, got {engine!r}")
        if not np.all(out[2] > 0):
            raise AssertionError(f"Expected strictly positive quantum noise for {name}")
        digest = output_digest(*out)

        bout = difo.simulate_batch(np.stack([x, x * (1.0 + 1e-6)]), arrays)
        for a, b in zip(out, bout):
            np.testing.assert_allclose(a, b[0], rtol=1e-13, atol=1e-14)

        loss = losses.MeanLogSensitivity(np.asarray(ports).ravel(), noise_detector=-1)
        ratios = verify_taylor_halving(loss, x, arrays, seed=idx + 1)
        results["cases"][name] = {"digest": digest, "engine": engine, "taylor_ratios": ratios}
    return results
