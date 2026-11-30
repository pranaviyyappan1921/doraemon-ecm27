"""Build and validate the official ECM 2027 actions (19-value and legacy 20-value).

Layout (official README, "Participant policy interface" @ 17159e5):
    [0:7]   left arm target pose  [x, y, z, qx, qy, qz, qw], robot root frame (m)
    [7:14]  right arm target pose, same format
    [14]    left gripper   (negative closes, zero or positive opens)
    [15]    right gripper
    [16:19] base velocity [vx, vy, wz], robot body frame (m/s, m/s, rad/s)

Legacy 20-value format: the first 16 values are identical and [16:20] are the
recorded wheel values [w1, w2, w3, w4]. The simulator decodes them as
    vx = (w1+w2+w3+w4)/4, vy = (-w1+w2+w3-w4)/4, wz = (-w1+w2-w3+w4)/4
and, unlike 19-value base commands, does not smooth them. Models trained on the
official demos output 20 values; never cut a 20-value action down to 19.

The simulator rejects invalid actions with INVALID_ARGUMENT (see
robofinals/distributed/grpc_policy.py); we raise ValueError first so bad
actions are caught in our own code. For the legacy format that means BOTH each
raw wheel within +-30 AND each decoded base velocity within +-10.
"""

import numpy as np

POS_LIMIT = 10.0
BASE_VEL_LIMIT = 10.0
WHEEL_LIMIT = 30.0
QUAT_MIN_NORM = 1e-6
GRIPPER_CLOSED = -1.0
GRIPPER_OPEN = 1.0


def _vector(name, value, size):
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or inf: {arr}")
    return arr


def _pose(name, value):
    pose = _vector(name, value, 7)
    if np.any(np.abs(pose[:3]) > POS_LIMIT):
        raise ValueError(f"{name} position outside +-{POS_LIMIT} m: {pose[:3]}")
    norm = np.linalg.norm(pose[3:])
    if norm < QUAT_MIN_NORM:
        raise ValueError(f"{name} quaternion norm {norm} < {QUAT_MIN_NORM}")
    return np.concatenate([pose[:3], pose[3:] / norm])


def _gripper(name, closed):
    # Only real booleans: a float score or the string "False" must not
    # silently become "closed". Threshold model outputs before calling.
    if not isinstance(closed, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {type(closed).__name__}")
    return GRIPPER_CLOSED if closed else GRIPPER_OPEN


def _base_vel(name, value):
    base = _vector(name, value, 3)
    if np.any(np.abs(base) > BASE_VEL_LIMIT):
        raise ValueError(f"{name} base velocity outside +-{BASE_VEL_LIMIT}: {base}")
    return base


def _wheels(name, value):
    wheels = _vector(name, value, 4)
    if np.any(np.abs(wheels) > WHEEL_LIMIT):
        raise ValueError(f"{name} wheel value outside +-{WHEEL_LIMIT}: {wheels}")
    return wheels


def _decode_wheels(w):
    w1, w2, w3, w4 = w
    return np.array([(w1 + w2 + w3 + w4) / 4,
                     (-w1 + w2 + w3 - w4) / 4,
                     (-w1 + w2 - w3 + w4) / 4])


def _check_decoded_base(wheels):
    base = _decode_wheels(wheels)
    if np.any(np.abs(base) > BASE_VEL_LIMIT):
        raise ValueError(
            f"decoded base velocity {base} outside +-{BASE_VEL_LIMIT} "
            f"(simulator rejects it) for wheels {wheels}")


def _arms_and_grippers(left_pose, right_pose, left_grip_closed, right_grip_closed):
    """The first 16 values, shared by the 19- and 20-value formats."""
    left = _pose("left_pose", left_pose)
    right = _pose("right_pose", right_pose)
    grips = [_gripper("left_grip_closed", left_grip_closed),
             _gripper("right_grip_closed", right_grip_closed)]
    return np.concatenate([left, right, grips])


def to_action19(left_pose, right_pose, left_grip_closed: bool,
                right_grip_closed: bool, base_vel) -> np.ndarray:
    """Return the validated 19-value float32 action."""
    head = _arms_and_grippers(left_pose, right_pose, left_grip_closed, right_grip_closed)
    base = _base_vel("base_vel", base_vel)
    return np.concatenate([head, base]).astype(np.float32)


def to_action20(left_pose, right_pose, left_grip_closed: bool,
                right_grip_closed: bool, wheels4) -> np.ndarray:
    """Return the validated legacy 20-value float32 action (wheels at [16:20])."""
    head = _arms_and_grippers(left_pose, right_pose, left_grip_closed, right_grip_closed)
    wheels = _wheels("wheels4", wheels4)
    action = np.concatenate([head, wheels]).astype(np.float32)
    # The simulator decodes the float32 values it receives, so check those,
    # not the float64 inputs (they can differ by ~1e-6 right at the +-10 edge).
    _check_decoded_base(action[16:20].astype(np.float64))
    return action


def wheels_to_base_vel(wheels4) -> np.ndarray:
    """Decode wheel values to base velocity [vx, vy, wz] (float64), as the simulator does."""
    return _decode_wheels(_wheels("wheels4", wheels4))


def base_vel_to_wheels(base_vel3) -> np.ndarray:
    """Inverse of wheels_to_base_vel: wheel values [w1, w2, w3, w4] (float64)."""
    vx, vy, wz = _base_vel("base_vel3", base_vel3)
    return np.array([vx - vy - wz, vx + vy + wz, vx + vy - wz, vx - vy + wz])


def validate_action(a: np.ndarray) -> None:
    """Raise ValueError unless `a` is a 19- or 20-value action the simulator accepts.

    Mirrors the simulator's checks: shape, finite, arm positions within +-10 m,
    quaternion norms >= 1e-6, base velocity within +-10 (19-value) or wheels
    within +-30 and decoded base velocity within +-10 (20-value).
    The simulator receives float32; float32 input matches it exactly, while
    float64 input is checked before rounding (so it can be marginally stricter).
    """
    try:
        arr = np.asarray(a, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"action must be numeric: {exc}") from exc
    if arr.shape not in ((19,), (20,)):
        raise ValueError(f"action must have shape (19,) or (20,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"action contains NaN or inf: {arr}")
    for name, part in (("left", arr[0:7]), ("right", arr[7:14])):
        if np.any(np.abs(part[:3]) > POS_LIMIT):
            raise ValueError(f"{name} arm position outside +-{POS_LIMIT} m: {part[:3]}")
        if np.linalg.norm(part[3:]) < QUAT_MIN_NORM:
            raise ValueError(f"{name} arm quaternion norm < {QUAT_MIN_NORM}: {part[3:]}")
    if arr.shape == (19,):
        _base_vel("action[16:19]", arr[16:19])
    else:
        _check_decoded_base(_wheels("action[16:20]", arr[16:20]))
