import numpy as np
import pytest

from exogait.anthropometrics import BodyModel
from exogait.data import matlab_concat, matlab_resample
from exogait.gait import (gap_reduction, mean_abs_gap, rms_gap,
                          step_asymmetry, step_length_from_hip, symmetry_index)


def test_step_length_pendulum():
    # 30 deg flexion, -30 deg extension -> 2 * L * sin(30) = L
    hip = np.array([30.0, 0.0, -30.0])
    assert step_length_from_hip(hip, 0.9) == pytest.approx(0.9)


def test_symmetry_index():
    assert symmetry_index(1.0, 1.0) == 0
    assert symmetry_index(0.5, 1.5) == pytest.approx(100.0)


def test_step_asymmetry_symmetric_legs():
    hip = 20 * np.sin(np.linspace(0, 2 * np.pi, 1001))
    assert step_asymmetry(hip, hip, 0.85) == pytest.approx(0.0)


def test_gaps():
    a, b = np.array([1.0, -1.0]), np.zeros(2)
    assert mean_abs_gap(a, b) == 1.0
    assert rms_gap(a, b) == 1.0
    assert gap_reduction(10.0, 6.0) == pytest.approx(40.0)


def test_matlab_concat_is_column_major_flatten():
    strides = np.array([[1, 2, 3], [4, 5, 6]])  # HDF5 layout: (n_strides, samples)
    assert matlab_concat(strides).tolist() == [1, 2, 3, 4, 5, 6]


def test_resample_keeps_endpoints_and_fills_nan():
    x = np.array([0.0, np.nan, 2.0, 3.0, 4.0])
    y = matlab_resample(x, 9)
    assert len(y) == 9 and y[0] == pytest.approx(0) and y[-1] == pytest.approx(4)
    assert not np.isnan(y).any()


def test_body_model_matches_matlab_ratios():
    b = BodyModel(height=1.71, mass=67.0, leg_length=0.87)
    assert b.thigh_length == pytest.approx(0.435)
    assert b.foot_length == pytest.approx(0.152 * 1.71)
    assert b.segment_mass("thigh") == pytest.approx(6.7)
