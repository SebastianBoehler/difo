import numpy as np
import pytest


def test_astigmatic_train_traces_and_preserves_coherent_mode_power():
    from difo.spatial_trace import Drift, ThinLens, trace_path

    q = np.array([0.3 + 0.8j, -0.5 + 2.0j])
    f = np.array([0.7, -1.4])
    result = trace_path([Drift(0.4), ThinLens(*f), Drift(1.2)], q_x=q[0], q_y=q[1], order=2)
    before = q + 0.4
    after = before / (1 - before / f)
    expected = [q, before, after, after + 1.2]
    np.testing.assert_allclose(result.beams, expected, atol=1e-14)
    np.testing.assert_allclose(result.gouy[1], result.gouy[2], atol=1e-14)
    source = np.arange(6) * (1 + 1j)
    fields = result.propagate(source)
    np.testing.assert_allclose(fields[0], source)
    np.testing.assert_allclose(abs(fields), np.broadcast_to(abs(source), (4, len(source))))
    with pytest.raises(ValueError, match="six modes|6 modes"):
        result.propagate([1, 0])


def test_identity_and_invalid_elements():
    from difo.spatial_trace import Drift, ThinLens, trace_path

    result = trace_path([Drift(0), ThinLens(np.inf)], q_x=2j, order=0)
    np.testing.assert_allclose(result.beams, 2j)
    np.testing.assert_allclose(result.propagate([1j]), 1j)
    with pytest.raises(ValueError, match="positive imaginary"):
        trace_path([], q_x=-1j, order=0)
    with pytest.raises(ValueError, match="focal"):
        trace_path([ThinLens(0)], q_x=1j, order=0)
    with pytest.raises(ValueError, match="length"):
        trace_path([Drift(-0.2)], q_x=1j, order=0)


def test_optional_finesse_astigmatic_train():
    pytest.importorskip("finesse")
    from scripts.bench_hom_trace import compare

    result = compare(4)
    assert result["planes"] == 6 and result["modes"] == 15
    assert result["max_abs_complex_q_error_m"] < 1e-12
    assert result["max_abs_complex_field_error"] < 1e-12
