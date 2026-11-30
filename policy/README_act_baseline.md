# ACT baseline (`policy/act_baseline.py`)

The organisers' ACT policy wrapped for our code: evaluator observation in, validated legacy
20-value action out. This is our reference point to beat, not our final policy.

## Setup

```bash
pip install -e ".[act]"
```

```bash
hf download rocochallenge2025/ecm27_sim_track --include "checkpoint-40000/pretrained_model/*" --local-dir checkpoints/act_baseline
```

This downloads 207 MB into `checkpoints/act_baseline/checkpoint-40000/pretrained_model/`. `checkpoints/` is gitignored:
**never commit weights**. The Hub now redirects the repo to `sgeaichallenge/ecm27_sim_track`; both names work.

```python
from policy.act_baseline import ActBaseline
policy = ActBaseline().load()             # device="auto": CUDA if available, else CPU
policy.reset()                            # at every episode start (and after the env resets)
action = policy.predict(observation)      # dict of evaluator fields -> np.ndarray (20,) float32
```

`predict()` calls `policy.adapter.validate_action()` on every output, so an action the simulator
would reject raises `ValueError` here first. Send **all 20 values**: never cut the output to 19.
Images must be **uint8**, as the evaluator sends them. Float or wider integer images raise
`ValueError` instead of being silently truncated. Use `predict()` as the only entry point.

On a CPU-only machine, LeRobot logs "Device 'cuda' is not available. Switching to 'cpu'" while
reading the config. This is harmless: `load()` then sets the device explicitly.

## What the checkpoint expects (from `config.json`, LeRobot 0.6.1, PyTorch 2.11)

| Model input | Shape | Evaluator field | Conversion in `predict()` |
|---|---|---|---|
| `observation.images.first_person_camera_rgb` | 3×224×224 | `first_person_camera_rgb` 480×640×3 uint8 | resize to 224×224 (see below), HWC→CHW, /255 |
| `observation.images.left_hand_camera_rgb` | 3×224×224 | `left_hand_camera_rgb` 224×224×3 | HWC→CHW, /255 |
| `observation.images.right_hand_camera_rgb` | 3×224×224 | `right_hand_camera_rgb` 224×224×3 | HWC→CHW, /255 |
| `observation.state` | 77 | `joint_pos` 77 (relative to defaults) | as is |

The model does not use `joint_vel`, `eef_pos`, `eef_quat`, `gripper_pos` or `actions`.
Output: `action` (20): `[0:14]` arm target poses, `[14:16]` grippers, `[16:20]` wheels (legacy format).

- **Normalisation:** MEAN_STD for images, state and action, via the checkpoint's own
  `policy_preprocessor.json` and `policy_postprocessor.json` and their `.safetensors` statistics, loaded with
  `make_pre_post_processors`. Image statistics are ImageNet's (`use_imagenet_stats: true`), so
  images go in as floats in [0, 1].
- **Chunking:** `chunk_size` 100, `n_action_steps` 1, `temporal_ensemble_coeff` 0.01. That means
  **temporal ensembling**: every step runs the model, predicts 100 actions, and blends them with
  the overlapping earlier predictions (exponential weights). `reset()` clears this buffer
  (`ActBaseline.pending_actions` shows its length). Kept as trained, so behaviour matches the
  organisers' baseline.
- **Device:** the checkpoint was saved with `device: cuda`. `load()` overrides it with the
  requested device, so the same files run on CPU.

## Training state: relative joint positions (verified)

The model was trained on `observation.state` = joint positions **relative to the default
positions**, the same as the evaluator's `joint_pos` and the demos' `obs/joint_pos`. No conversion is needed.

- **Normaliser statistics:** state mean at the leg joints 0/5/46 is −0.0009/−0.0009/0.0004
  (std 0.001–0.002), while the absolute defaults there are 0.93/2.5/1.56.
- **Real demo frame** (batch 1 `ChamberServiceTask_1793172869923601`, attempt `demo_3`, frame 1000):

  | State fed to the model | Mean abs. error vs recorded action: arms `[0:14]` | grippers `[14:16]` | wheels `[16:20]` |
  |---|---:|---:|---:|
  | `obs/joint_pos` (relative) | **0.016** | **0.039** | 0.41 |
  | absolute joint positions | 0.084 | 0.386 | 0.57 |

  Relative state is 5× closer for the arms and 10× closer for the grippers. The wheel commands
  are the weakest part of the baseline: here it predicted about ±0.2 where ±0.615 was recorded.

## Training data and open points

- **Training data:** `haichaol/galbot_chamber_success_h5`. It is private, not on the Hub, and was built from the demo
  HDF5 files (successful attempts, batch-1 style with images). 50,000 steps, batch 16; this
  checkpoint is step 40,000. Image augmentation was off.
- **Head-camera resize: unconfirmed.** How the 480×640 head image was reduced to 224×224 for
  training is not recorded. We **squash the full frame with OpenCV `INTER_AREA`** (PIL bilinear
  if OpenCV is missing) to match the official export helper
  (`robofinals/utils/viewport_capture._resize_rgb_hwc`). If the trainers centre-cropped instead,
  the head image would look different to the model; confirm with the organisers if results disappoint.
- **Time base:** the training statistics label frames at 30 fps (frame_index max 9,538 over a
  timestamp max of 317.9 s), while the evaluator steps at 50 Hz. The official LeRobot copies we
  inspected (`data/SCHEMA.md`, PR #6) keep one row per 0.02 s control step and only label the timestamps 30 fps.
  If the training data was built the same way, ensembling (which counts steps, not seconds)
  matches the evaluator. Whether the training frames were resampled is **unconfirmed**.

## Speed budget

The evaluator allows 300 min wall-clock per episode for up to 45,000 control steps
(900 s / 0.02 s): about **400 ms per step for policy + simulator together**. Our rule: if CPU
**p95 > 150 ms** per `predict()`, the Docker image must request a GPU.

```bash
python scripts/bench_act.py
```

It times `predict()` from a fresh episode, on CPU and on CUDA if present.

| Machine | Device | Calls | Mean | p95 | Max | Verdict |
|---|---|---:|---:|---:|---:|---|
| Cloud dev container, 4 CPU threads, torch 2.11 | CPU | 50 | 97.2 ms | 130.7 ms | 239.9 ms | under 150 ms |
| same | CPU | 200 | 82.6 ms | 107.5 ms | 172.7 ms | under 150 ms |
| Antony's laptop (RTX 4050) | CUDA | | to run | | | |

The CPU p95 is under the limit but with little margin (131 ms over 50 calls), and single calls reach
170–240 ms. Requesting a GPU is the safer choice if the evaluator's CPU is slower or shared.

## Tests

`tests/test_act_baseline.py` checks:
- a synthetic observation gives a `(20,)` float32, finite action that passes `validate_action`;
- `reset()` clears the ensemble buffer and makes predictions reproducible;
- wrong or missing fields and non-uint8 images raise `ValueError`;
- read-only inputs work, and the policy state stays usable outside `predict()`;
- on a real demo frame, every dimension is within that demo's recorded min..max ± half a training std;
- on that frame, the mean arm-target error against the recorded action is below 0.05.

The tests skip cleanly without `.[act]`, without the checkpoint (path `$DORAEMON_ACT_CHECKPOINT` or the default), or without a demo with images
(`$DORAEMON_DEMO_HDF5`, else `data_raw/Roco/batch*/*/galbot_success.hdf5`). The team repo
`doraemon-ecm27/ecm27-demos` is still empty, so CI skips the demo test.
