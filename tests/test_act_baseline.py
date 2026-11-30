"""Tests for policy/act_baseline.py (organisers' ACT baseline).

Skipped cleanly when lerobot/torch are not installed (pip install -e ".[act]") or the
checkpoint is missing (see policy/README_act_baseline.md for the download command).
The real-demo test needs a batch-1-style demo HDF5 (camera images inside); it looks at
$DORAEMON_DEMO_HDF5, then data_raw/Roco/batch*/*/galbot_success.hdf5, else skips.
"""

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("lerobot")

from policy.act_baseline import DEFAULT_CHECKPOINT, ActBaseline  # noqa: E402
from policy.adapter import validate_action  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CKPT = Path(os.environ.get("DORAEMON_ACT_CHECKPOINT", REPO / DEFAULT_CHECKPOINT))
pytestmark = pytest.mark.skipif(not (CKPT / "model.safetensors").is_file(),
                                reason=f"ACT checkpoint not found at {CKPT}")


@pytest.fixture(scope="module")
def policy():
    return ActBaseline().load(CKPT, device="cpu")


def synthetic_obs(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "first_person_camera_rgb": rng.integers(0, 256, (480, 640, 3), dtype=np.uint8),
        "left_hand_camera_rgb": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "right_hand_camera_rgb": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "joint_pos": rng.normal(0, 0.05, 77).astype(np.float32),
        "joint_vel": np.zeros(77, np.float32),
        "eef_pos": np.zeros((2, 3), np.float32),
        "eef_quat": np.tile(np.float32([0, 0, 0, 1]), (2, 1)),
        "gripper_pos": np.zeros(2, np.float32),
        "actions": np.zeros(19, np.float32),
    }


def test_synthetic_observation_gives_valid_20_value_action(policy):
    policy.reset()
    a = policy.predict(synthetic_obs())
    assert a.shape == (20,)
    assert a.dtype == np.float32
    assert np.all(np.isfinite(a))
    assert validate_action(a) is None


def test_reset_clears_the_action_queue(policy):
    policy.reset()
    assert policy.pending_actions == 0
    for seed in range(3):
        policy.predict(synthetic_obs(seed))
    assert policy.pending_actions > 0
    policy.reset()
    assert policy.pending_actions == 0


def test_reset_makes_the_next_prediction_reproducible(policy):
    obs = synthetic_obs(7)
    policy.reset()
    first = policy.predict(obs)
    policy.predict(synthetic_obs(8))  # change the per-episode state
    policy.reset()
    np.testing.assert_allclose(policy.predict(obs), first, rtol=1e-5, atol=1e-5)


def test_missing_field_raises_value_error(policy):
    obs = synthetic_obs()
    del obs["joint_pos"]
    with pytest.raises(ValueError, match="joint_pos"):
        policy.predict(obs)


@pytest.mark.parametrize("field, bad", [
    ("first_person_camera_rgb", np.zeros((480, 640, 4), np.uint8)),
    ("left_hand_camera_rgb", np.zeros((224, 224), np.uint8)),
    ("joint_pos", np.zeros(76, np.float32)),
])
def test_wrong_shapes_raise_value_error(policy, field, bad):
    obs = synthetic_obs()
    obs[field] = bad
    with pytest.raises(ValueError, match=field):
        policy.predict(obs)


# ---- real demo frame -----------------------------------------------------------

def find_demo_with_images():
    candidates = []
    if os.environ.get("DORAEMON_DEMO_HDF5"):
        candidates.append(Path(os.environ["DORAEMON_DEMO_HDF5"]))
    candidates += sorted((REPO / "data_raw" / "Roco").glob("batch*/*/galbot_success.hdf5"))
    import h5py
    for path in candidates:
        if not path.is_file():
            continue
        with h5py.File(path, "r") as f:
            for name, g in f["data"].items():
                if bool(g.attrs.get("success", False)) and "obs/first_person_camera_rgb" in g:
                    return path, f"data/{name}"
    return None


def test_real_demo_frame_action_is_within_recorded_range(policy):
    found = find_demo_with_images()
    if found is None:
        pytest.skip("no demo HDF5 with camera images (set DORAEMON_DEMO_HDF5 or download a batch 1 demo)")
    import h5py
    from safetensors.numpy import load_file

    path, group = found
    with h5py.File(path, "r") as f:
        g = f[group]
        t = min(1000, g["actions"].shape[0] - 1)
        obs = {
            "first_person_camera_rgb": g["obs/first_person_camera_rgb"][t],
            "left_hand_camera_rgb": g["obs/left_hand_camera_rgb"][t],
            "right_hand_camera_rgb": g["obs/right_hand_camera_rgb"][t],
            "joint_pos": g["obs/joint_pos"][t],
        }
        acts = g["actions"]
        lo = np.min([acts[s:s + 2000].min(axis=0) for s in range(0, acts.shape[0], 2000)], axis=0)
        hi = np.max([acts[s:s + 2000].max(axis=0) for s in range(0, acts.shape[0], 2000)], axis=0)

    # Tolerance: half a training std per dimension, because the model regresses continuous
    # values while e.g. recorded grippers are exactly -1/+1.
    std = load_file(str(CKPT / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))["action.std"]
    margin = 0.5 * std
    policy.reset()
    a = policy.predict(obs)
    outside = np.where((a < lo - margin) | (a > hi + margin))[0]
    assert outside.size == 0, (
        f"dims {outside.tolist()} outside demo range: action={a[outside]}, "
        f"lo={lo[outside]}, hi={hi[outside]}, margin={margin[outside]}")


@pytest.mark.parametrize("bad", [
    np.full((224, 224, 3), 0.5, np.float32),     # float image in [0, 1]
    np.full((224, 224, 3), 300, np.int16),       # out-of-range integers
])
def test_non_uint8_images_raise_instead_of_being_corrupted(policy, bad):
    obs = synthetic_obs()
    obs["left_hand_camera_rgb"] = bad
    with pytest.raises(ValueError, match="uint8"):
        policy.predict(obs)


def test_read_only_inputs_are_accepted_without_warnings(policy, recwarn):
    obs = synthetic_obs()
    for v in obs.values():
        v.setflags(write=False)
    policy.reset()
    policy.predict(obs)
    assert not [w for w in recwarn if "not writable" in str(w.message)]


def test_policy_state_stays_usable_outside_predict(policy):
    # The ensemble buffer created by predict() must not be an inference-mode tensor:
    # calling the underlying LeRobot policy afterwards (no reset) must still work.
    import torch

    policy.reset()
    obs = synthetic_obs()
    policy.predict(obs)
    with torch.no_grad():
        policy.policy.select_action(policy._pre(policy._to_model_inputs(obs)))


def test_real_demo_frame_arm_targets_match_recorded_action(policy):
    found = find_demo_with_images()
    if found is None:
        pytest.skip("no demo HDF5 with camera images")
    import h5py

    path, group = found
    with h5py.File(path, "r") as f:
        g = f[group]
        t = min(1000, g["actions"].shape[0] - 1)
        obs = {k: g[f"obs/{k}"][t] for k in ("first_person_camera_rgb", "left_hand_camera_rgb",
                                             "right_hand_camera_rgb", "joint_pos")}
        recorded = g["actions"][t]
    policy.reset()
    a = policy.predict(obs)
    assert np.abs(a[:14] - recorded[:14]).mean() < 0.05  # arm targets (README: 0.016 on demo_3 t=1000)
