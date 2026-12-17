import numpy as np
import pytest

import difo
from difo import katscript

pytest.importorskip("finesse")


def test_finesse_static_cavity_round_trip():
    setup = katscript.loads("""
laser L0 P=7 phase=13
mirror M1 R=0.9 T=0.1 phi=4
mirror M2 R=0.8 T=0.2
space inputArm L0.p1 M1.p1 L=2
space cavity M1.p2 M2.p1 L=12
pd D M2.p2.o
fsig(100)
""")
    script = katscript.dumps(setup)
    rebuilt = katscript.loads(script)
    assert rebuilt.nodes["D"]["direction"] == "out"
    assert rebuilt.nodes["D"]["port"] == "right"

    def fields(s):
        arrays, ports, *_ = difo.run_build_step(s)
        return difo.simulate(**arrays)[0][np.asarray(ports).ravel()]

    np.testing.assert_allclose(fields(rebuilt), fields(setup), rtol=1e-13)


def test_unsupported_katscript_fails_explicitly():
    with pytest.raises(ValueError, match="unsupported"):
        katscript.loads("mirror m1 R=0.8 T=0.2 Rc=20")
    with pytest.raises(ValueError, match="unsupported"):
        katscript.loads("xaxis M.phi lin -10 10 100")


def test_round_trip_preserves_loss_and_absolute_reflectivity():
    import finesse

    setup = katscript.loads("laser L0 P=2\nmirror M1 R=0.72 T=0.18 L=0.1\nspace S L0.p1 M1.p1 L=1")
    model = finesse.Model()
    model.parse(katscript.dumps(setup))
    assert float(model.M1.R) == pytest.approx(0.72)
    assert float(model.M1.T) == pytest.approx(0.18)
    assert float(model.M1.L) == pytest.approx(0.1)
