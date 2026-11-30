"""Tests for policy/base_pose.py: Galbot root pose from joint_pos + eef_pos + eef_quat.

Needs Pinocchio (pip install -e ".[kin]"). The real-demo test reads the true base pose OFFLINE from
the HDF5 demos (states/articulation/robot/root_pose, see data/SCHEMA.md) and skips if they are absent.
"""
import glob
import math
import os
from pathlib import Path

import numpy as np
import pytest

pin = pytest.importorskip("pinocchio")
from policy import base_pose as bp  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(27)


# ---- helpers (test-only) --------------------------------------------------------------------

def _rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _quat_xyzw(R):
    q = pin.Quaternion(R)  # coeffs() is [x, y, z, w]
    return np.asarray(q.coeffs(), dtype=np.float64)


def _random_rel_joints():
    """Relative joint_pos[77]: random arm/leg offsets that stay inside the joint limits."""
    rel = np.zeros(77)
    lo, hi = bp.joint_limits()
    for i in bp.CHAIN_INDICES:
        a = np.clip(bp.DEFAULT_JOINT_POS[i] + RNG.uniform(-0.4, 0.4), lo[i] + 0.01, hi[i] - 0.01)
        rel[i] = a - bp.DEFAULT_JOINT_POS[i]
    return rel


def _observe(x, y, yaw, rel, z=0.032):
    """What the simulator would report: eef world poses from FK of the true root pose."""
    T_world_root = _T(_rot_z(yaw), [x, y, z])
    pos, quat = np.zeros((2, 3)), np.zeros((2, 4))
    for k, T_root_ee in enumerate(bp.ee_in_root(bp.absolute_joints(rel))):
        T = T_world_root @ T_root_ee
        pos[k], quat[k] = T[:3, 3], _quat_xyzw(T[:3, :3])
    return pos.astype(np.float32), quat.astype(np.float32)


def _yaw_err(a, b):
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


# ---- joints and model -----------------------------------------------------------------------

def test_absolute_joints_adds_the_readme_defaults():
    rel = np.zeros(77, dtype=np.float32)
    rel[50] = 0.1
    a = bp.absolute_joints(rel)
    assert a.shape == (77,) and a.dtype == np.float64
    assert a[50] == pytest.approx(1.134464 + 0.1)
    assert a[0] == pytest.approx(0.93) and a[5] == pytest.approx(2.5) and a[46] == pytest.approx(1.56)
    assert a[51] == pytest.approx(-1.134464) and a[58] == pytest.approx(1.570796)
    assert a[1] == 0.0  # wheel1_joint default is zero


def test_absolute_joints_rejects_a_wrong_length():
    with pytest.raises(ValueError, match="77"):
        bp.absolute_joints(np.zeros(76))


def test_joint_names_follow_the_readme_order():
    names = bp.JOINT_NAMES
    assert len(names) == 77 and len(set(names)) == 77
    assert names[0] == "leg_joint1" and names[5] == "leg_joint2" and names[6] == "wheel_1_passive_0_joint"
    assert names[46] == "leg_joint3" and names[50] == "left_arm_joint1" and names[76] == "right_gripper_r_finger_joint"


def test_model_has_all_77_joints_and_the_official_end_effector_frames():
    model = bp.load_model()
    assert sorted(model.names[1:]) == sorted(bp.JOINT_NAMES)
    assert bp.EE_FRAMES == ("left_arm_link7", "right_arm_link7")  # official DiffIK body_name / FrameTransformer
    for frame in bp.EE_FRAMES:
        assert model.existFrame(frame)
    assert model.frames[1].name == "base_link"  # articulation root = the action "root frame"


def test_each_arm_chain_runs_from_base_link_through_the_legs():
    chains = bp.ee_chains()
    for side in ("left", "right"):
        assert chains[side] == [f"leg_joint{i}" for i in range(1, 6)] + [f"{side}_arm_joint{i}" for i in range(1, 8)]


def test_tcp_offset_is_a_half_turn_about_x():
    np.testing.assert_allclose(bp.TCP_OFFSET, np.diag([1.0, -1.0, -1.0, 1.0]), atol=1e-12)


def test_ee_in_root_returns_rigid_transforms_and_mirrored_arms_at_the_defaults():
    T_left, T_right = bp.ee_in_root(bp.absolute_joints(np.zeros(77)))
    for T in (T_left, T_right):
        assert T.shape == (4, 4)
        np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-9)
        np.testing.assert_allclose(T[3], [0, 0, 0, 1])
    # default stand pose: hands ~0.35 m ahead, ~0.30 m to each side, ~0.98 m up (measured in the demos)
    assert T_left[:3, 3] == pytest.approx([0.346, 0.297, 0.984], abs=0.01)
    assert T_right[:3, 3] == pytest.approx([0.345, -0.299, 0.983], abs=0.01)


# ---- synthetic recovery --------------------------------------------------------------------

def test_synthetic_root_pose_is_recovered_exactly():
    rel = _random_rel_joints()
    x, y, yaw = 0.43, -0.81, math.radians(97.0)
    pos, quat = _observe(x, y, yaw, rel)
    est = bp.estimate_base_pose(rel, pos.astype(np.float64), quat.astype(np.float64))
    assert est.x == pytest.approx(x, abs=1e-5) and est.y == pytest.approx(y, abs=1e-5)
    assert _yaw_err(est.yaw, yaw) < 1e-5
    assert est.arm_disagreement_m < 1e-5 and est.arm_disagreement_rad < 1e-5


@pytest.mark.parametrize("dx", [-0.10, 0.0, 0.10])
@pytest.mark.parametrize("dy", [-0.10, 0.0, 0.10])
@pytest.mark.parametrize("dyaw_deg", [-10.0, 0.0, 10.0])
def test_synthetic_starts_across_the_official_range(dx, dy, dyaw_deg):
    # official start: (0.40, -0.85) m, yaw 90 deg, independent offsets +-0.10 m, +-0.10 m, +-10 deg
    x, y, yaw = 0.40 + dx, -0.85 + dy, math.radians(90.0 + dyaw_deg)
    rel = _random_rel_joints()
    est = bp.estimate_base_pose(rel, *_observe(x, y, yaw, rel))  # float32 inputs, like the service
    assert math.hypot(est.x - x, est.y - y) < 1e-4
    assert _yaw_err(est.yaw, yaw) < math.radians(0.01)


def test_random_starts_inside_the_official_range():
    for _ in range(50):
        x, y = 0.40 + RNG.uniform(-0.1, 0.1), -0.85 + RNG.uniform(-0.1, 0.1)
        yaw = math.radians(90.0 + RNG.uniform(-10, 10))
        rel = _random_rel_joints()
        est = bp.estimate_base_pose(rel, *_observe(x, y, yaw, rel))
        assert math.hypot(est.x - x, est.y - y) < 1e-4 and _yaw_err(est.yaw, yaw) < math.radians(0.01)


def test_quaternions_are_read_as_xyzw_not_wxyz():
    rel = _random_rel_joints()
    x, y, yaw = 0.40, -0.85, math.radians(90.0)
    pos, quat_xyzw = _observe(x, y, yaw, rel)
    good = bp.estimate_base_pose(rel, pos, quat_xyzw)
    assert math.hypot(good.x - x, good.y - y) < 1e-4
    # The same rotations written w-first must NOT give the right answer: if the code took w first,
    # the call above would fail and this one would pass.
    quat_wxyz = np.roll(quat_xyzw, 1, axis=1)
    bad = bp.estimate_base_pose(rel, pos, quat_wxyz)
    assert math.hypot(bad.x - x, bad.y - y) > 0.10 or _yaw_err(bad.yaw, yaw) > math.radians(10)


def test_yaw_averages_correctly_across_plus_minus_pi():
    rel = _random_rel_joints()
    yaw = math.radians(179.99)
    est = bp.estimate_base_pose(rel, *_observe(0.0, 0.0, yaw, rel))
    assert _yaw_err(est.yaw, yaw) < math.radians(0.01)
    assert -math.pi <= est.yaw <= math.pi


def test_circular_mean():
    m = bp.circular_mean([math.radians(179), math.radians(-179)])
    assert abs(abs(m) - math.pi) < 1e-9  # not 0, which a plain mean would give
    assert bp.circular_mean([0.1, 0.3]) == pytest.approx(0.2)


def test_disagreement_reports_an_inconsistent_arm():
    rel = _random_rel_joints()
    pos, quat = _observe(0.40, -0.85, math.radians(90), rel)
    pos = pos.astype(np.float64)
    pos[1, 0] += 0.05  # right hand observed 5 cm off
    est = bp.estimate_base_pose(rel, pos, quat)
    assert est.arm_disagreement_m == pytest.approx(0.05, abs=1e-4)
    assert est.x == pytest.approx(0.40 + 0.025, abs=1e-4)  # mean of the two estimates


@pytest.mark.parametrize("args, msg", [
    ((np.zeros(77), np.zeros((3, 3)), np.tile([0, 0, 0, 1.0], (2, 1))), "eef_pos"),
    ((np.zeros(77), np.zeros((2, 3)), np.zeros((2, 3))), "eef_quat"),
    ((np.zeros(77), np.zeros((2, 3)), np.zeros((2, 4))), "quaternion"),
])
def test_bad_inputs_are_rejected(args, msg):
    with pytest.raises(ValueError, match=msg):
        bp.estimate_base_pose(*args)


# ---- URDF provenance -----------------------------------------------------------------------

def test_committed_urdf_matches_the_official_usd_when_available():
    usd = os.environ.get("DORAEMON_GALBOT_PHYSICS_USDA")
    if not usd or not Path(usd).is_file() or Path(usd).read_text()[:40].startswith("version https://git-lfs"):
        pytest.skip("set DORAEMON_GALBOT_PHYSICS_USDA to the real (non-LFS-pointer) physics.usda")
    import importlib.util
    spec = importlib.util.spec_from_file_location("conv", REPO / "scripts" / "galbot_usd_to_urdf.py")
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    regenerated = conv.to_urdf(conv.parse_joints(Path(usd).read_text(encoding="utf-8")))
    assert regenerated == bp.URDF_PATH.read_text(encoding="utf-8")


# ---- real demos (offline ground truth) ---------------------------------------------------------

def _demo_groups():
    h5py = pytest.importorskip("h5py")
    root = Path(os.environ.get("DORAEMON_DEMO_DIR", REPO / "data_raw"))
    groups = []
    for fn in sorted(glob.glob(str(root / "**" / "*.hdf5"), recursive=True)):
        with h5py.File(fn, "r") as f:
            for name, g in f["data"].items():
                if "obs" in g and "states" in g:
                    groups.append((fn, name))
    return groups


def test_real_demos_error_under_2_cm_and_2_deg():
    groups = _demo_groups()
    if len(groups) < 3:
        pytest.skip(f"need 3 recorded demos with obs+states, found {len(groups)} (set DORAEMON_DEMO_DIR)")
    import h5py
    report = []
    for fn, name in groups:
        with h5py.File(fn, "r") as f:
            g = f["data"][name]
            jp, ep, eq = g["obs/joint_pos"], g["obs/eef_pos"], g["obs/eef_quat"]
            root = g["states/articulation/robot/root_pose"]  # OFFLINE ground truth only
            errs, yerrs, dis_m, dis_deg = [], [], [], []
            # states/ rows are one simulator step AHEAD of obs/: obs[t] matches root_pose[t-1]
            # (measured: 0.00 cm vs t-1, up to 1.9 cm vs t while driving; see data/SCHEMA.md).
            for t in np.linspace(1, len(jp) - 1, 60).astype(int):
                est = bp.estimate_base_pose(jp[t], ep[t], eq[t])
                x, y, qz, qw = (root[t - 1][i] for i in (0, 1, 5, 6))  # root quat [x,y,z,w]
                errs.append(math.hypot(est.x - x, est.y - y))
                yerrs.append(math.degrees(_yaw_err(est.yaw, 2 * math.atan2(qz, qw))))
                dis_m.append(est.arm_disagreement_m)
                dis_deg.append(math.degrees(est.arm_disagreement_rad))
        report.append(f"{Path(fn).parent.name}/{name}: max err {max(errs) * 1000:.3f} mm {max(yerrs):.4f} deg; "
                      f"arm disagreement median {np.median(dis_m) * 1000:.4f} mm max {max(dis_m) * 1000:.4f} mm, "
                      f"median {np.median(dis_deg):.5f} deg max {max(dis_deg):.5f} deg")
        assert max(errs) < 0.02, report[-1]
        assert max(yerrs) < 2.0, report[-1]
    print("\n" + "\n".join(report))


# ---- review follow-ups: action frame, tilted base, converter guards -----------------------------

def _rot_xyz(roll, pitch, yaw):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return _rot_z(yaw) @ Ry @ Rx


def test_full_root_transform_is_recovered_on_a_tilted_base():
    # the demo base tilts up to ~2 deg (|qx|, |qy| <= 0.018); (x, y, yaw) alone would misplace
    # targets by ~2 cm at 0.6 m reach, so the full T_world_root is returned too
    rel = _random_rel_joints()
    T_true = _T(_rot_xyz(math.radians(2.0), math.radians(-1.5), math.radians(95.0)), [0.45, -0.80, 0.039])
    pos, quat = np.zeros((2, 3)), np.zeros((2, 4))
    for k, T_root_ee in enumerate(bp.ee_in_root(bp.absolute_joints(rel))):
        T = T_true @ T_root_ee
        pos[k], quat[k] = T[:3, 3], _quat_xyzw(T[:3, :3])
    est = bp.estimate_base_pose(rel, pos, quat)
    np.testing.assert_allclose(est.T_world_root, T_true, atol=1e-9)
    assert _yaw_err(est.yaw, math.radians(95.0)) < math.radians(0.01)


def test_link7_is_the_action_frame_and_differs_from_the_observed_eef_frame_by_a_half_turn():
    q = bp.absolute_joints(_random_rel_joints())
    for T_link7, T_eef in zip(bp.link7_in_root(q), bp.ee_in_root(q)):
        np.testing.assert_allclose(T_link7 @ bp.TCP_OFFSET, T_eef, atol=1e-12)


def test_demo_arm_targets_are_raw_link7_not_the_observed_eef_frame():
    groups = _demo_groups()
    if not groups:
        pytest.skip("no recorded demos (set DORAEMON_DEMO_DIR)")
    import h5py

    def angle(R1, R2):
        return math.degrees(math.acos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))

    fn, name = groups[-1]
    with h5py.File(fn, "r") as f:
        g = f["data"][name]
        acts, jp = g["actions"], g["obs/joint_pos"]
        to_link7, to_eef = [], []
        for t in np.linspace(10, len(acts) - 20, 40).astype(int):
            q = bp.absolute_joints(jp[t + 5])  # the arm reaches the target a few steps later
            for k, (T_link7, T_eef) in enumerate(zip(bp.link7_in_root(q), bp.ee_in_root(q))):
                R_target = bp.quat_xyzw_to_matrix(acts[t][7 * k + 3:7 * k + 7])  # root frame, [x,y,z,w]
                to_link7.append(angle(R_target, T_link7[:3, :3]))
                to_eef.append(angle(R_target, T_eef[:3, :3]))
    assert np.median(to_link7) < 10.0 and np.median(to_eef) > 170.0, (np.median(to_link7), np.median(to_eef))


def _converter():
    import importlib.util
    spec = importlib.util.spec_from_file_location("conv", REPO / "scripts" / "galbot_usd_to_urdf.py")
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    return conv


_FAKE_JOINT = '''
        def {kind} "j1" (
        )
        {{
            uniform token physics:axis = "Z"
            prepend rel physics:body0 = </r/a>
            prepend rel physics:body1 = </r/b>
            point3f physics:localPos0 = (0, 0, 0)
            point3f physics:localPos1 = ({p1})
            quatf physics:localRot0 = (1, 0, 0, 0)
            quatf physics:localRot1 = (1, 0, 0, 0)
            float physics:lowerLimit = -90
            float physics:upperLimit = 90
        }}
'''


def test_converter_parses_a_simple_joint():
    j, = _converter().parse_joints(_FAKE_JOINT.format(kind="PhysicsRevoluteJoint", p1="0, 0, 0"))
    assert (j["parent"], j["child"]) == ("a", "b") and j["upper"] == pytest.approx(math.pi / 2)


def test_converter_rejects_a_child_frame_offset_it_cannot_express():
    with pytest.raises(ValueError, match="localPos1"):
        _converter().parse_joints(_FAKE_JOINT.format(kind="PhysicsRevoluteJoint", p1="0.1, 0, 0"))


def test_converter_rejects_joint_types_it_does_not_convert():
    with pytest.raises(ValueError, match="PhysicsPrismaticJoint"):
        _converter().parse_joints(_FAKE_JOINT.format(kind="PhysicsPrismaticJoint", p1="0, 0, 0"))
