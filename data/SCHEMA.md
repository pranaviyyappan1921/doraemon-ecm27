# Demo HDF5 schema: `galbot_success.hdf5`

Measured on 2026-11-25 with `data/inspect_hdf5.py` plus targeted checks, from two real demos of
`rocochallenge2025/ecm2027_sim_data` (the Hub now redirects this name to `sgeaichallenge/ecm2027_sim_data`):

| Label used below | Demo folder | File size |
|---|---|---|
| **B1** | `Roco/batch1/ChamberServiceTask_1793172869923601` | 2,942,744,058 B (2.94 GB) |
| **B2** | `Roco/batch2/ChamberServiceTask_1792554403175855` | 31,178,711 B (0.031 GB) + `galbot.zip` 86,309,659 B |

**UNKNOWN** marks anything not established from these two files. Akash: when you inspect more demos
(see `RUN_ON_LINUX.md`), add a column or note wherever a demo differs, and replace UNKNOWNs you can settle.

## Demo sizes (Hugging Face listing, no downloads)

| Batch | Demos | < 500 MB | 500 MB – 2 GB | > 2 GB | HDF5 range (median) | HDF5 total | `galbot.zip` |
|---|---:|---:|---:|---:|---|---:|---|
| batch1 | 173 | 0 | 38 | 135 | 1.30 – 19.27 GB (2.45 GB) | 491.6 GB | none |
| batch2 | 227 | 227 | 0 | 0 | 0.010 – 0.094 GB (0.02 GB) | 4.8 GB | every demo; 12.9 GB total (0.025 – 0.263 GB each) |

(HDF5 sizes from the 2026-11-25 listing; archive sizes for all four batches are in `DEMO_INDEX.md`.) Batch 1 is small only in count: it is ~0.5 TB. Batch 2 HDF5 files are small because they hold **no camera images** (see below).

## Dataset refresh (2026-11-29): what changed

Re-checked on 2026-11-29 after the organisers fixed the dataset (Hub commit `6578f07`). Four new samples, one
successful attempt each (inspected with `data/inspect_hdf5.py` plus h5py metadata reads):

| Label | Archive (`Roco_ChamberTask/...`) | `galbot_success.hdf5` | Steps | Cameras in HDF5 |
|---|---|---:|---:|---|
| B1n | `batch1/ChamberServiceTask_1793356414657977.tar.gz` (1.30 GB) | 1,302,954,276 B | 2,896 | head (2896, 480, 640, 3), wrists (2896, 224, 224, 3) |
| B2 | `batch2/ChamberServiceTask_1792554403175855.tar.gz` (0.12 GB) | 31,178,711 B | 7,566 | **none** (MP4 in `galbot.zip`) |
| B2b | `batch2/ChamberServiceTask_1793077412860260.tar.gz` (0.03 GB) | 10,409,194 B | 3,958 | **none** (MP4 in `galbot.zip`) |
| B3 | `batch3/ChamberServiceTask_1793761533049661.tar.gz` (1.41 GB) | 1,411,878,002 B | 3,388 | head (3388, 480, 640, 3), wrists (3388, 224, 224, 3) |

- **Hub layout:** one `<name>.tar.gz` per demo under `Roco_ChamberTask/<batch>/` (was `Roco/<batch>/<name>/`); four
  batches (173 / 227 / 200 / 300). See `DEMO_INDEX.md`. `data/download_demos.py` extracts to the old local layout.
- **One attempt per file now:** every sampled file holds a single `data/demo_0` with `success=True`; the empty and
  failed attempt groups are gone. B2's new `demo_0` is **byte-for-byte the old `demo_7`** (actions, `obs/joint_pos`,
  `obs/eef_pos`, `states/.../root_pose` identical), so pre-refresh B2 data is still valid if you use only `demo_7`.
- **`data.attrs["total"]` is stale in batch 2:** it still counts the removed attempts (B2 12,581 vs 7,566 kept; B2b
  4,037 vs 3,958). Batch 1/3 samples: `total` = steps. Use `demo_0/num_samples` or the dataset length, not `total`.
- **Images, 50 Hz vs 30 fps:** in B1n and B3 every camera has exactly one frame per action step (frames/actions = 1.0),
  i.e. **50 Hz, one image per 0.02 s control step** (`sim_args` dt 0.005 × decimation 4 in all four samples). Not 0.6×.
- **Batch 2 unchanged where it matters:** still no images in the HDF5. B2's `galbot.zip` is **byte-identical** to the
  pre-refresh file (same SHA-256), still covers **all** attempts (12,572 rows vs 7,566 kept steps; B2b 4,028 vs 3,958),
  still labelled 30 fps with ~1 row per 0.02 s step, and `observation.state` is still **completely frozen** (B2 0 of
  12,571 row changes; B2b 0 of 4,027). With the failed attempts gone from the HDF5, the successful attempt is most likely
  the **last** rows of the zip (true for B2: old `demo_7` started at row 5,007 of 12,572); for other batch 2 demos this
  is **UNKNOWN**.
- **HDF5 robot state is clean:** 0 frozen consecutive `obs/joint_pos` rows in all four samples; all start at base
  (0.40, −0.849).
- Not re-checked: whether the B1 demo used below (`1793172869923601`) changed (its archive is 2.93 GB; not downloaded).

## File layout

```
/                         attrs: format_version = 1
data/                     attrs: env_args (JSON string, see below), total (int)
data/demo_0 ... demo_N/   one group per recording ATTEMPT; attrs: num_samples, success
    initial_state/        always present (1 frame)
    actions, obs/, states/, joint_targets/, processed_actions   only if num_samples > 0
```

- **(Before 2026-11-29; now one successful attempt per file, see the refresh section.) One file held several attempts.** B1 has `demo_0..demo_3`; only `demo_3` has data (7,032 frames, `success=True`).
  B2 has `demo_0..demo_7`; `demo_3` (2,788 frames) and `demo_6` (2,227) are **failed** attempts (`success=False`),
  `demo_7` (7,566 frames) is the success; the rest are empty (`num_samples=0`).
  `data.attrs["total"]` = sum of `num_samples` over all attempts (B1 7,032; B2 12,581).
- **Training rule:** use only attempt groups with `success == True` (or label failed attempts explicitly). Whether the
  successful attempt is always the last group: **UNKNOWN** (true in B1 and B2).
- `data.attrs["env_args"]` keys include `env_name` (`Robocasa-ChamberServiceTask-Galbot-Mobile-v0`), `robot_name`
  (`Galbot-Mobile`), `init_robot_base_pos` `[0.4, -0.85, 0.0]`, `init_robot_base_ori` `[0, 0, π/2]` (same in B1 and B2),
  `action_space_definition`, `camera_cfg`, `success_stages`, `sim_args` (`dt` 0.005, `decimation` 4), `seed`, `object_cfgs`.

## Field table (paths relative to the successful `data/demo_K/`; T = frames)

| Path | Shape | dtype | Meaning (evidence) |
|---|---|---|---|
| `actions` | (T, 20) | float32 | Commanded action at step t, **legacy 20-value format**: `[0:7]` left arm target pose `[x,y,z,qx,qy,qz,qw]`, `[7:14]` right arm, `[14]`/`[15]` grippers (values only −1/+1; the **left gripper `[14]` is always +1 = open** in both B1 and B2, only the right gripper closes; whether any demo uses the left gripper: **UNKNOWN**), `[16:20]` wheels `[w1..w4]` (|max| 2.09 B1, 1.66 B2). Arm quaternions have norm 1.0000. Matches `action_space_definition`: 2× `DifferentialInverseKinematicsAction` (root `base_link`), 2× `BinaryJointPositionAction`, 1× `JointVelocityAction` on wheel1–4. |
| `obs/actions` | (T, 20) | float32 | **Previous** action: `obs/actions[t] == actions[t-1]`, zeros at t=0 (verified on all frames, B1 and B2). |
| `processed_actions` | (T, 20) | float32 | `[0:14]` equal to `actions`; grippers mapped to joint targets: action **−1 (close) → 1.703**, **+1 (open) → 0.0** (verified on every frame; while −1, `gripper_pos` averages 1.16–1.32 rad, while +1 0.04–0.05 rad); wheels = `actions` × 0.0100. |
| `obs/joint_pos` | (T, 77) | float32 | Joint positions **relative to defaults** (all 0 at t=0); ≈ `states/.../robot/joint_position` − README defaults, **Measured 27 Nov: the robot `states/` rows are one simulator step ahead of `obs/`**: `obs/joint_pos[t]` + defaults equals `states/.../robot/joint_position[t-1]` exactly (all 4 attempts), and the base pose estimated from `obs[t]` equals `root_pose[t-1]` to < 0.01 mm (up to 1.9 cm off `root_pose[t]` while driving). This explains the 0.010 rad t=0 deviation noted earlier. Align `states/` with t-1 when labelling (object `states/` not checked). Joint order per README. |
| `obs/joint_vel` | (T, 77) | float32 | Joint velocities; same min/max as `states/.../robot/joint_velocity` (element-wise equality not checked). |
| `obs/eef_pos` | (T, 2, 3) | float32 | Left, right end-effector position. At t=0 left x=0.101, right x=0.699 around base x=0.40 while the robot faces +y: consistent with **world axes relative to env origin** (README), not the robot frame. |
| `obs/eef_quat` | (T, 2, 4) | float32 | Left, right end-effector orientation; README says `[x,y,z,w]` world. **Verified 27 Nov** (policy/base_pose.py): `[x,y,z,w]` recovers the base pose to < 0.01 mm on all 4 recorded attempts, `[w,x,y,z]` is ~2 m off. The frame is `*_arm_link7` rotated 180° about x; arm action targets use raw `*_arm_link7` (see policy/README_base_pose.md). |
| `obs/gripper_pos` | (T, 2) | float32 | Driven gripper joint positions (rad); range −0.002 … 1.70; **larger = more closed** (see `processed_actions`). |
| `obs/first_person_camera_rgb` | (T, 480, 640, 3) | uint8 | Head RGB. **Batches 1 and 3** (B1, B1n, B3; absent in batch 2). gzip level 2, chunks (220, 30, 40, 1). |
| `obs/left_hand_camera_rgb`, `obs/right_hand_camera_rgb` | (T, 224, 224, 3) | uint8 | Wrist RGB. **Batches 1 and 3** (absent in batch 2). gzip level 2, chunks (440, 14, 28, 1). |
| `obs/raw_action/*` | (T+1, …) | float32 | Teleop (VR) controller commands: `left/right_arm_abs` (7), `*_delta` (6), `lpose/rpose_abs` and `_delta` (4×4), `prev_*`, grippers, `lbase/rbase` (2), buttons, `base_mode`, `started`, `reset`. One frame longer than T. Teleop internals, **not** policy inputs. Exact semantics **UNKNOWN**. |
| `obs/raw_input/*` | (T, …) | float32 | VR headset/controller inputs (`abs_/rel_left/right_wrist_mat` 4×4, `head_mat` 4×4 frozen, controller buttons/thumbsticks, `internal_state/*` flags). Teleop internals, **not** policy inputs. |
| `joint_targets/joint_pos_target`, `joint_vel_target`, `joint_effort_target` | (T, 308) | float32 | Simulator joint targets; 308 = 4 × 77 (meaning of the 4 blocks **UNKNOWN**). `joint_effort_target` is all zeros. |
| `states/articulation/robot/joint_position`, `joint_velocity` | (T, 77) | float32 | Absolute joint positions (≈ README defaults at t=0) and velocities. Offline only. |
| `states/articulation/robot/root_pose` | (T, 7) | float32 | **Robot base pose** `[x,y,z,qx,qy,qz,qw]` (xyzw: t=0 is `[0.40, −0.849, 0.032, 0, 0, 0.707, 0.708]` = yaw 90°, matching `init_robot_base_ori`). Offline labelling only. |
| `states/articulation/robot/root_velocity` | (T, 6) | float32 | Base linear + angular velocity (order **UNKNOWN**). Offline only. |
| `states/articulation/Chamber001_01/joint_position`, `joint_velocity` | (T, 5) | float32 | The chamber's 5 articulated joints (range −1.571 … 1.852). Which joint is the lid hinge: **UNKNOWN**. `root_pose` frozen (fixed chamber). |
| `states/rigid_object/<name>/root_pose`, `root_velocity` | (T, 7), (T, 6) | float32 | **Object poses**, 7 values: position + quaternion; quaternion order for objects **UNKNOWN** (`[x,y,z,qx,qy,qz,qw]` like the robot `root_pose` is likely but not verified). Objects: `spongebody` (sponge), `Table291` (table, ~static), `Chamber002`, `Chamber002_01` (both move: `Chamber002` is the old part that is extracted, `Chamber002_01` the replacement; measured from B1/B2 poses). Offline labelling only. |
| `initial_state/...` | (1, …) | float32 | Same groups as `states/` for the first frame (articulation + rigid objects). |

## Camera images

- **B1 (batch 1): stored in the HDF5** as raw uint8 arrays (above). Frames change every step: 0 repeated frames among
  frames 1000–1300 for all three cameras, although `camera_cfg` sets sensor update periods of 1/30 s (head) and 0.05 s (wrists).
  Why recorded frames differ every 0.02 s step: **UNKNOWN**.
- **B2 (batch 2): not in the HDF5.** Images exist only as MP4 videos inside `galbot.zip` (next section).

## `galbot.zip` (batch 2) and how it relates to `galbot_success.hdf5`

Contents (8 entries, 88.1 MB uncompressed; listed with Python `zipfile`, same as `unzip -l`):

```
galbot/meta/info.json, meta/stats.json, meta/tasks.parquet, meta/episodes/chunk-000/file-000.parquet
galbot/data/chunk-000/file-000.parquet                                            (1.6 MB)
galbot/videos/observation.images.first_person_camera_rgb/chunk-000/file-000.mp4   (65.9 MB, h264 640x480)
galbot/videos/observation.images.left_hand_camera_rgb/chunk-000/file-000.mp4      (9.2 MB, h264 224x224)
galbot/videos/observation.images.right_hand_camera_rgb/chunk-000/file-000.mp4     (11.3 MB, h264 224x224)
```

It is the **LeRobot v3 copy of the same recording** (`info.json`: fps 30, 1 episode, 12,572 frames):

- It **concatenates all non-empty attempts, including the failed ones**: HDF5 `demo_6` starts at zip row 2,780 and
  `demo_7` at row 5,007 (5,007 − 2,780 = 2,227 = `demo_6` length). 12,572 rows vs 12,581 HDF5 frames: 9 frames missing
  (8 in the `demo_3` part, 1 in `demo_7`).
- Zip rows map **1:1 to 0.02 s control steps**, but timestamps step 1/30 s (last 419.03 s), so the zip's time axis is
  1.67× too slow. Each MP4 has exactly 12,572 frames (one per row).
- `observation.state` (77) is **completely frozen**: all 12,572 rows identical. This is the known batch 2 LeRobot bug.
  `action` (20) changes normally.
- **Use:** the HDF5 for states/actions; the zip **only** if batch 2 camera images are needed, aligned by row index and
  cut per attempt as above. Whether every batch 2 zip has the same structure: **UNKNOWN**.

## Frame rate per stream

| Stream | Rate | Evidence |
|---|---|---|
| All per-step streams (`actions`, `obs/*`, `states/*`, `joint_targets/*`, B1 images) | 50 Hz (0.02 s) | `sim_args`: dt 0.005 × decimation 4 = 0.02 s = README control step; no timestamp dataset in the file |
| `obs/raw_action/*` | T + 1 frames | teleop stream; alignment of the extra frame **UNKNOWN** |
| Camera sensors (config) | head 1/30 s, wrists 0.05 s | `camera_cfg.update_period`; recorded frames still change every step (see above) |
| `galbot.zip` | rows per 0.02 s step, timestamps labelled 30 fps | see zip section |

## Demo length

| Demo | Successful attempt | Frames | Seconds (× 0.02) | Failed attempts in the file |
|---|---|---:|---:|---|
| B1 | `demo_3` | 7,032 | 140.6 s | none with data |
| B2 | `demo_7` | 7,566 | 151.3 s | `demo_3` (2,788), `demo_6` (2,227) |

| B1n | `demo_0` | 2,896 | 57.9 s | removed (refresh) |
| B2b | `demo_0` | 3,958 | 79.2 s | removed (refresh) |
| B3 | `demo_0` | 3,388 | 67.8 s | none |

All within the 900 s simulation limit. Length distribution over all 900 demos: **UNKNOWN**.

## Oddities

- Several attempts per file, with failed attempts inside files named `galbot_success.hdf5` (see layout).
- **Base sway (measured):** base tilt from upright, B1 median 0.02°, max 0.21°; B2 median 0.03°, 99th pct 2.12°,
  max 2.38°, base height peaking at 0.040 m (normally 0.032 m; back to 0.032 m at the end). Matches the organisers' note that some batch 2 demos sway.
  Sway in other demos: **UNKNOWN**; check each with the same measure before training.
- **No gaps or stalls:** `obs/joint_pos` has 0 consecutive identical frames in both successful attempts.
- **Frozen flags that are not bugs:** the inspector marks controller buttons, mode flags, `head_mat`,
  `joint_effort_target` (all zero) and the fixed chamber `root_pose` as FROZEN; these are constant by nature.
  The robot state streams are **not** frozen in the HDF5 (unlike the LeRobot copy).
- `obs/joint_pos` deviates from `states − README defaults` by up to 0.010 rad at t=0 (cause **UNKNOWN**).
- The dataset repo now redirects from `rocochallenge2025/` to `sgeaichallenge/ecm2027_sim_data`.

## HDF5 field → evaluator observation field

Evaluator fields from `../ecm2027_sim_track` README, "Participant policy interface".

| Evaluator observation | Shape | HDF5 field | Notes |
|---|---|---|---|
| `first_person_camera_rgb` | [480,640,3] uint8 | `obs/first_person_camera_rgb` (batch 1); zip MP4 (batch 2) | batch 2 needs video decoding and row alignment |
| `left_hand_camera_rgb` | [224,224,3] uint8 | `obs/left_hand_camera_rgb` (batch 1); zip MP4 (batch 2) | |
| `right_hand_camera_rgb` | [224,224,3] uint8 | `obs/right_hand_camera_rgb` (batch 1); zip MP4 (batch 2) | |
| `actions` | [19] float32 | `obs/actions` (20) | Previous action in legacy 20-value form; convert `[16:20]` with `policy.adapter.wheels_to_base_vel` to get the evaluator's 19-value view. Evaluator value is before base-velocity smoothing. |
| `joint_pos` | [77] float32 | `obs/joint_pos` | relative to defaults in both |
| `joint_vel` | [77] float32 | `obs/joint_vel` | |
| `eef_pos` | [2,3] float32 | `obs/eef_pos` | world axes, relative to env origin |
| `eef_quat` | [2,4] float32 | `obs/eef_quat` | `[x,y,z,w]` |
| `gripper_pos` | [2] float32 | `obs/gripper_pos` | |
| none | | `states/*`, `initial_state/*` | **offline only** (labelling, stage splitting, evaluation); never a policy input |
| none | | `obs/raw_action/*`, `obs/raw_input/*`, `joint_targets/*`, `processed_actions` | teleop / simulator internals |
| (training target) | | `actions` (T, 20) | what the policy must output (20 values; never cut to 19) |

## Still UNKNOWN (to settle with more demos or on Discord)

1. Which `Chamber001_01` joint is the lid hinge. (Settled 27 Nov from B1/B2 poses: `Chamber002` is the old part,
   which starts about 1 cm from the chamber body and ends on the table; `Chamber002_01` is the replacement part.)
2. Whether any demo uses the left gripper (always open in B1 and B2); quaternion order of object `root_pose`.
3. Meaning of the 4 × 77 blocks in `joint_targets/*`, and the `root_velocity` component order.
4. Why recorded camera frames change every 0.02 s step despite 1/30 s and 0.05 s sensor periods.
5. Cause of the ≤ 0.010 rad offset between `obs/joint_pos` and `states − defaults`.
6. Whether every file has exactly one successful attempt, and whether it is always the last group.
7. Whether all batch 2 zips match the structure above; demo length and sway across all 400 demos.
