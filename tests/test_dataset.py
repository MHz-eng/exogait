"""Checks against the real dataset. Skipped when the .mat file is absent."""
import pytest

from exogait.data import Dataset, default_data_path, matlab_joint_angles
from exogait.gait import step_asymmetry

pytestmark = [pytest.mark.dataset,
              pytest.mark.skipif(not default_data_path().exists(),
                                 reason="dataset .mat not available")]

# Dissertation Appendix A.
APPENDIX_A = {
    1: dict(FAC=3, POMA=23, TPS=114, Weight=67, lesion="left", step_asym=62.9),
    2: dict(FAC=4, POMA=27, TPS=37, Weight=68, lesion="right", step_asym=11.8),
    3: dict(FAC=2, POMA=14, TPS=104, Weight=65, lesion="right", step_asym=23.0),
    4: dict(FAC=3, POMA=21, TPS=57, Weight=106, lesion="right", step_asym=2.7),
}


@pytest.fixture(scope="module")
def ds():
    with Dataset() as d:
        yield d


def test_fifty_subjects(ds):
    assert len(ds) == 50


@pytest.mark.parametrize("sid", sorted(APPENDIX_A))
def test_reproduces_appendix_a(ds, sid):
    exp = APPENDIX_A[sid]
    s = ds.subject(sid)
    for k in ("FAC", "POMA", "TPS", "Weight"):
        assert s.chars[k] == exp[k]
    assert s.lesion_side == exp["lesion"]
    a = matlab_joint_angles(s)
    asym = step_asymmetry(a["P"]["Hip"], a["N"]["Hip"], s.body.leg_length)
    assert round(asym, 1) == exp["step_asym"]
