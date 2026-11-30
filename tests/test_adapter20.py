"""Tests for the legacy 20-value action helpers in policy.adapter.

Source of truth: official README "Actions" and Step validation in
rocochallenge/ecm2027_sim_track robofinals/distributed/grpc_policy.py @ 17159e5:
wheels within +-30, decoded base velocity within +-10, arms as in 19-value format.
"""

import numpy as np
import pytest

from policy.adapter import (
    base_vel_to_wheels,
    to_action19,
    to_action20,
    validate_action,
    wheels_to_base_vel,
)

LEFT = [0.5, 0.2, 1.0, 0.0, 0.0, 0.0, 1.0]
RIGHT = [0.5, -0.2, 1.1, 0.0, 0.7071068, 0.0, 0.7071068]
WHEELS = [1.0, 2.0, 3.0, 4.0]


def make20(left=LEFT, right=RIGHT, lg=False, rg=False, wheels=WHEELS):
    return to_action20(left, right, lg, rg, wheels)


# ---- to_action20 -----------------------------------------------------------

def test_action20_shape_and_dtype():
    out = make20()
    assert out.shape == (20,)
    assert out.dtype == np.float32


def test_action20_layout():
    out = make20(lg=True, rg=False)
    np.testing.assert_allclose(out[0:7], LEFT, atol=1e-6)
    np.testing.assert_allclose(out[7:14], RIGHT, atol=1e-6)
    assert (out[14], out[15]) == (-1.0, 1.0)
    np.testing.assert_allclose(out[16:20], WHEELS, atol=1e-6)


def test_action20_first_16_values_equal_action19():
    a19 = to_action19(LEFT, RIGHT, True, False, [0, 0, 0])
    a20 = make20(lg=True, rg=False)
    np.testing.assert_array_equal(a20[:16], a19[:16])


def test_action20_normalises_quaternions():
    out = make20(left=[0, 0, 0, 0, 0, 0, 2.0])
    np.testing.assert_allclose(out[3:7], [0, 0, 0, 1], atol=1e-6)


def test_action20_wheel_limit_is_inclusive():
    # +-30 raw wheels are valid when the decoded base velocity is within +-10.
    out = make20(wheels=[30.0, 30.0, -30.0, -30.0])
    np.testing.assert_allclose(out[16:20], [30, 30, -30, -30])


BAD20 = {
    "wheel_31": dict(wheels=[31.0, 0, 0, 0]),
    "wheel_neg_31": dict(wheels=[0, 0, -31.0, 0]),
    "wheel_just_over": dict(wheels=[0, 30.0001, 0, 0]),
    "wheel_nan": dict(wheels=[0, np.nan, 0, 0]),
    "wheel_inf": dict(wheels=[0, 0, np.inf, 0]),
    "wheels_too_short": dict(wheels=[0, 0, 0]),
    "wheels_too_long": dict(wheels=[0, 0, 0, 0, 0]),
    "decoded_vx_too_big": dict(wheels=[30.0, 30.0, 30.0, 30.0]),  # vx = 30 > 10
    "bad_left_position": dict(left=[10.0001, 0, 0, 0, 0, 0, 1]),
    "bad_right_quaternion": dict(right=[0, 0, 0, 0, 0, 0, 1e-7]),
    "nan_pose": dict(left=[np.nan, 0, 0, 0, 0, 0, 1]),
    "non_bool_gripper": dict(lg=0.7),
}


@pytest.mark.parametrize("kwargs", BAD20.values(), ids=BAD20.keys())
def test_action20_invalid_input_raises_value_error(kwargs):
    with pytest.raises(ValueError):
        make20(**kwargs)


# ---- wheels <-> base velocity ---------------------------------------------

@pytest.mark.parametrize(
    "wheels, expected",
    [
        ([1, 2, 3, 4], (2.5, 0.0, 0.5)),      # vx=10/4, vy=(-1+2+3-4)/4, wz=(-1+2-3+4)/4
        ([-2, 2, 2, -2], (0.0, 2.0, 0.0)),    # pure sideways
        ([-1, 1, -1, 1], (0.0, 0.0, 1.0)),    # pure turn
    ],
)
def test_wheels_to_base_vel_matches_readme_examples(wheels, expected):
    out = wheels_to_base_vel(wheels)
    assert out.shape == (3,)
    np.testing.assert_allclose(out, expected, atol=1e-12)


def test_base_vel_to_wheels_formula():
    # w1=vx-vy-wz, w2=vx+vy+wz, w3=vx+vy-wz, w4=vx-vy+wz
    out = base_vel_to_wheels([1.0, 2.0, 3.0])
    assert out.shape == (4,)
    np.testing.assert_allclose(out, [-4.0, 6.0, 0.0, 2.0], atol=1e-12)


@pytest.mark.parametrize(
    "v",
    [(0, 0, 0), (1, 0, 0), (0, -2, 0), (0, 0, 3.5), (0.3, -0.7, 1.1), (10, -10, 10), (-10, 10, -10)],
)
def test_round_trip_base_vel_to_wheels_to_base_vel(v):
    np.testing.assert_allclose(wheels_to_base_vel(base_vel_to_wheels(v)), v, atol=1e-12)


def test_full_range_base_velocity_fits_within_wheel_limit():
    # |w| <= |vx|+|vy|+|wz| <= 30, so every valid base velocity maps to valid wheels.
    assert np.max(np.abs(base_vel_to_wheels([10, -10, 10]))) <= 30.0


@pytest.mark.parametrize("wheels", [[31, 0, 0, 0], [0, np.nan, 0, 0], [0, 0, np.inf, 0], [0, 0, 0], [0] * 5])
def test_wheels_to_base_vel_rejects_bad_wheels(wheels):
    with pytest.raises(ValueError):
        wheels_to_base_vel(wheels)


@pytest.mark.parametrize("v", [[10.0001, 0, 0], [0, -10.0001, 0], [0, 0, np.nan], [0, 0, np.inf], [0, 0], [0] * 4])
def test_base_vel_to_wheels_rejects_bad_base_vel(v):
    with pytest.raises(ValueError):
        base_vel_to_wheels(v)


# ---- validate_action ------------------------------------------------------

def test_validate_action_accepts_19_and_20_value_actions():
    assert validate_action(to_action19(LEFT, RIGHT, True, False, [0.1, -0.2, 0.3])) is None
    assert validate_action(make20()) is None


def test_validate_action_does_not_modify_input():
    a = make20()
    before = a.copy()
    validate_action(a)
    np.testing.assert_array_equal(a, before)


@pytest.mark.parametrize("shape", [(18,), (21,), (0,), (2, 19), (1, 20), ()])
def test_validate_action_rejects_wrong_shape(shape):
    with pytest.raises(ValueError, match=r"\(19,\) or \(20,\)"):
        validate_action(np.zeros(shape, dtype=np.float32))


def test_validate_action_rejects_20_value_action_with_wheel_at_31():
    a = make20()
    a[18] = 31.0
    with pytest.raises(ValueError, match="wheel"):
        validate_action(a)


@pytest.mark.parametrize("index", [0, 3, 14, 16])
def test_validate_action_rejects_nan(index):
    a = make20()
    a[index] = np.nan
    with pytest.raises(ValueError, match="NaN or inf"):
        validate_action(a)


def test_validate_action_rejects_nan_in_19_value_action():
    a = to_action19(LEFT, RIGHT, False, False, [0, 0, 0])
    a[17] = np.nan
    with pytest.raises(ValueError, match="NaN or inf"):
        validate_action(a)


def test_validate_action_rejects_decoded_base_velocity_over_limit():
    a = make20()
    a[16:20] = 30.0  # wheels in range, but decoded vx = 30 > 10
    with pytest.raises(ValueError, match="base velocity"):
        validate_action(a)


def test_validate_action_rejects_19_value_base_velocity_over_limit():
    a = to_action19(LEFT, RIGHT, False, False, [0, 0, 0])
    a[16] = 10.5
    with pytest.raises(ValueError, match="base velocity"):
        validate_action(a)


def test_validate_action_rejects_arm_position_over_limit():
    a = make20()
    a[7] = 10.5
    with pytest.raises(ValueError, match="position"):
        validate_action(a)


def test_validate_action_rejects_tiny_quaternion():
    a = make20()
    a[3:7] = 0.0
    with pytest.raises(ValueError, match="quaternion"):
        validate_action(a)


def test_validate_action_rejects_non_numeric_input():
    with pytest.raises(ValueError):
        validate_action(np.array(["a"] * 19))


# ---- float32 edge: output must always pass validate_action ------------------

def test_action20_output_passes_validate_action_at_float32_edge():
    # Decoded vx is just under 10 in float64 but just over after the float32
    # rounding the simulator applies; to_action20 must either reject it or
    # return something validate_action (and the simulator) accepts.
    wheels = [10.00000098, 9.99999669, 10.00000441, 9.9999979]
    try:
        out = make20(wheels=wheels)
    except ValueError:
        return
    assert validate_action(out) is None


def test_action20_decoded_base_exactly_at_limit_is_accepted():
    out = make20(wheels=[10.0, 10.0, 10.0, 10.0])  # vx = 10
    assert validate_action(out) is None
