"""Tests for policy.adapter.to_action19 (official 19-value action, README @ 17159e5)."""

import numpy as np
import pytest

from policy.adapter import to_action19

LEFT = [0.5, 0.2, 1.0, 0.0, 0.0, 0.0, 1.0]
RIGHT = [0.5, -0.2, 1.1, 0.0, 0.7071068, 0.0, 0.7071068]
BASE = [0.1, -0.2, 0.3]


def make(left=LEFT, right=RIGHT, lg=False, rg=False, base=BASE):
    return to_action19(left, right, lg, rg, base)


def test_shape_and_dtype():
    out = make()
    assert out.shape == (19,)
    assert out.dtype == np.float32


def test_left_pose_at_0_to_7():
    np.testing.assert_allclose(make()[0:7], LEFT, atol=1e-6)


def test_right_pose_at_7_to_14():
    np.testing.assert_allclose(make()[7:14], RIGHT, atol=1e-6)


def test_base_velocity_at_16_to_19():
    np.testing.assert_allclose(make()[16:19], BASE, atol=1e-6)


@pytest.mark.parametrize(
    "lg, rg, expected",
    [(True, True, (-1.0, -1.0)), (False, False, (1.0, 1.0)),
     (True, False, (-1.0, 1.0)), (False, True, (1.0, -1.0))],
)
def test_gripper_signs(lg, rg, expected):
    out = make(lg=lg, rg=rg)
    assert (out[14], out[15]) == expected


def test_quaternions_are_normalised():
    left = np.array([0.5, 0.2, 1.0, 0.0, 0.0, 0.0, 2.0])
    right = [0.5, -0.2, 1.1, 1.0, 1.0, 1.0, 1.0]
    out = make(left=left, right=right)
    np.testing.assert_allclose(out[3:7], [0, 0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(out[10:14], [0.5, 0.5, 0.5, 0.5], atol=1e-6)
    assert left[6] == 2.0  # input not mutated


def test_integer_inputs_give_float32():
    out = to_action19([0, 0, 1, 0, 0, 0, 1], [0, 0, 1, 0, 0, 0, 1], False, False, [0, 0, 0])
    assert out.dtype == np.float32


def test_limits_are_inclusive():
    out = make(left=[10.0, -10.0, 0, 0, 0, 0, 1], base=[10.0, -10.0, 10.0])
    np.testing.assert_allclose(out[0:2], [10.0, -10.0])
    np.testing.assert_allclose(out[16:19], [10.0, -10.0, 10.0])


BAD = {
    "nan_left_pos": dict(left=[np.nan, 0, 0, 0, 0, 0, 1]),
    "inf_right_quat": dict(right=[0, 0, 0, 0, 0, 0, np.inf]),
    "nan_base": dict(base=[0, np.nan, 0]),
    "inf_base": dict(base=[-np.inf, 0, 0]),
    "zero_quat": dict(left=[0, 0, 0, 0, 0, 0, 0]),
    "tiny_quat": dict(right=[0, 0, 0, 0, 0, 0, 1e-7]),
    "pos_above_limit": dict(left=[10.0001, 0, 0, 0, 0, 0, 1]),
    "pos_below_limit": dict(right=[0, 0, -10.0001, 0, 0, 0, 1]),
    "base_above_limit": dict(base=[0, 0, 10.0001]),
    "base_below_limit": dict(base=[-10.0001, 0, 0]),
    "pose_too_short": dict(left=[0, 0, 0, 0, 0, 1]),
    "pose_too_long": dict(right=[0, 0, 0, 0, 0, 0, 1, 0]),
    "base_wrong_length": dict(base=[0, 0]),
}


@pytest.mark.parametrize("kwargs", BAD.values(), ids=BAD.keys())
def test_invalid_input_raises_value_error(kwargs):
    with pytest.raises(ValueError):
        make(**kwargs)


def test_numpy_bool_grippers_accepted():
    out = make(lg=np.bool_(True), rg=np.bool_(False))
    assert (out[14], out[15]) == (-1.0, 1.0)


@pytest.mark.parametrize("grip", ["False", 0.7, 1, None, np.array([True])],
                         ids=["str", "float", "int", "none", "array"])
def test_non_bool_gripper_raises_value_error(grip):
    with pytest.raises(ValueError):
        make(lg=grip)
    with pytest.raises(ValueError):
        make(rg=grip)


def test_batched_pose_shape_raises_value_error():
    with pytest.raises(ValueError):
        make(left=[LEFT])  # shape (1, 7) must not be flattened silently
