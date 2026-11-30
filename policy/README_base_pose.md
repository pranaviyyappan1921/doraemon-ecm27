# Base pose from allowed observations (`policy/base_pose.py`)

The Galbot starts near the demo pose: (0.40, −0.85) m, yaw 90°, with independent offsets of ±0.10 m in x,
±0.10 m in y and ±10° in yaw. Our policy **may not read the base pose from the simulator**. The organisers
approved (23 Nov) estimating it from allowed observations and driving to the demo start pose with normal
velocity commands. Arm targets are in the robot **root frame** (`base_link`), so the root pose in the world is needed.

## Method

The allowed inputs are `joint_pos[77]` (relative to the README defaults), `eef_pos[2,3]` and `eef_quat[2,4]`
in `[x,y,z,w]`, world axes, relative to the env origin. For each arm:

    T_world_root = T_world_ee · inv(T_root_ee(q))

- `T_world_ee` comes from the observation.
- `T_root_ee(q)` comes from Pinocchio forward kinematics at the absolute joint angles (relative + defaults).
- The two estimates are averaged: mean x, y and the circular mean of yaw. The full 4×4 `T_world_root`
  (including z, roll and pitch) is returned as well. Use it, not (x, y, yaw), to turn world targets into
  root-frame targets: the base tilts up to ~2° in the demos, which is ~2 cm at 0.6 m reach.
- Their disagreement is returned (`arm_disagreement_m`, `arm_disagreement_rad`). It catches errors in either arm
  chain, but **not** errors in the shared leg chain or base, which move both estimates together.

```python
from policy.base_pose import estimate_base_pose
est = estimate_base_pose(obs.joint_pos, obs.eef_pos, obs.eef_quat)   # est.x, est.y, est.yaw (rad)
```

Install: `pip install -e ".[kin]"` (the Pinocchio `pin` wheel).

## Kinematic model

The official repo has **no Galbot URDF**. `galbot_one_golf_description` is USD only, and all of it is Git LFS.
`robofinals/utils/pinocchio_loader.py` only fixes `sys.path`; no official code builds a Galbot Pinocchio model.

- `scripts/galbot_usd_to_urdf.py` converts the 77 USD physics joints
  (`payloads/Physics/physics.usda`, LFS sha256 `a8eba5a7…25ea1`) into `policy/assets/galbot_kinematics.urdf`.
  This is kinematics only, with no meshes.
- At q = 0 the URDF matches every authored USD link pose exactly.
- It is loaded with `pinocchio.buildModelFromUrdf`, as the official `pink_action.py` loads kinematics-only models.
  We use the same `sys.path` guard as `pinocchio_loader.py`.
- To regenerate it, download the real `physics.usda` (anonymous LFS is not served via git here; this URL works):
  `https://media.githubusercontent.com/media/rocochallenge/ecm2027_sim_track/17159e5cc231867aa8468d6cd2e7d9d052fb3274/robofinals/data/assets/galbot_one_golf_description/usd/payloads/Physics/physics.usda`.
  Then run the script, and the test with `DORAEMON_GALBOT_PHYSICS_USDA=<path>`.

**End-effector frames** (both on `*_arm_link7`, chain from the root `base_link`: `leg_joint1..5`, then
`{left,right}_arm_joint1..7`). There are **two different frames**:

| Use | Frame | Function | Evidence |
|---|---|---|---|
| **Observation** `eef_pos` / `eef_quat` | `link7 · Rx(180°)` (`TCP_OFFSET = diag(1, −1, −1, 1)`) | `ee_in_root(q)` | base pose recovered to < 0.01 mm on all 4 recorded attempts; consistent with the official `_GALBOT_X180_XYZW = (1,0,0,0)` "xyzw: 180deg about X" (`galbot.py` line 53) |
| **Arm action target** (DiffIK, offset `_GALBOT_TCP_OFFSET_ROT_XYZW` = identity, lines 47–50, 287–303) | raw `link7` | `link7_in_root(q)` | demo targets match raw link7 (median ~1°), ~179° off the observed frame (tested) |

**Never send an observed `eef_quat` straight back as a target orientation**: it is 180° off. To turn an observed
end-effector pose `T_root_eef` into a target, use `T_root_eef @ inv(TCP_OFFSET)`.

## Accuracy

| Test | Result |
|---|---|
| Synthetic: 27 starts on the corners, edges and centre of the official range, plus 50 random starts, random arm/leg joints, float32 inputs | < 0.1 mm, < 0.01° |
| Quaternion order | `[x,y,z,w]` is exact; the same data read as `[w,x,y,z]` is metres off. The test fails if w is taken first. |
| Real demos, all 4 recorded attempts (B1 demo_3; B2 demo_3, demo_6, demo_7), 60 frames each | max error **0.001 mm, 0.0016°** |
| Arm disagreement, real demos | median ≈ 0.001 mm, max **0.0025 mm**; ≤ 0.0001° |

The ground truth (`states/articulation/robot/root_pose`) is read **offline only**. Its rows are **one simulator step
ahead** of `obs/`: `obs[t]` matches `root_pose[t-1]`. Compared with the same index, the "error" reaches 1.9 cm
while the base drives, and that is recording skew, not estimator error (see data/SCHEMA.md).

## Limits

- `yaw` is the heading of the root x axis projected on the floor. The base tilts up to ~2° in the demos (|qx|, |qy| ≤
  0.018) and z varies by ~7 mm; this does not affect yaw measurably (≤ 0.0016° error), but use `T_world_root`
  for root-frame targets.
- The estimate is exact only as far as the simulator's link7 frames follow the USD joints. The ~0.0025 mm
  agreement between the arms says they do.
- Checked on 4 recorded attempts. Re-check once the data lead uploads more demos to `doraemon-ecm27/ecm27-demos`
  (`DORAEMON_DEMO_DIR=<dir> pytest -q tests/test_base_pose.py -s -k real_demos`).
