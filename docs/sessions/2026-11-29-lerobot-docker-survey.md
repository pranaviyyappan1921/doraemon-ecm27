# LeRobot v30, Docker image and batch 4 survey (2026-11-29, branch data/lerobot-docker-survey)

Follow-up to the dataset refresh (`2026-11-29-dataset-refresh.md`, PR #13; this branch is on top of it).

## Done
- Listed `Roco_ChamberTask_LeRobot_v30/` and `docker/` (sizes only); read `meta/info.json`, `meta/episodes` and
  `meta/tasks` for 6 demos (3 × batch 1, 3 × batch 3) and `data/*.parquet` for 2 of them.
- Read the Docker folder's README, `.sha256` and `.verification.json`; compared its source commit with the official repo.
- Downloaded the smallest batch 4 archive (1.26 GB) and one batch 3 archive (1.41 GB), 2.7 GB in total, into a temp
  folder; inspected them, then deleted them.
- `data/DEMO_INDEX.md`: new section "LeRobot v30 copies, Docker image and training data plan".

## Findings
- LeRobot v30 exists for batches 1 (6.41 GB) and 3 (6.88 GB) only. One episode per demo = the successful HDF5 attempt,
  steps 8 … N−2 (first 8 and last 1 dropped); state/action byte-identical to the HDF5 (B3, all 3,379 rows). State not
  frozen. fps label 30, but one row per 0.02 s step. Head video 640×480, wrists 224×224, h264.
- Matches our ACT baseline's state [77] and action [20]; the head image needs a resize to 224×224. The checkpoint was
  trained on a private LeRobot set from successful HDF5s (same schema; same files/resize unproven).
- Docker: official evaluation simulator image (`robofinals:ecm2027-chamber-service-1fd0e3ea9`, 16.1 GB, ~52.7 GB
  loaded), built from commit `1fd0e3e` (2026-11-19), which is older than our pin `17159e5` and has no gRPC participant
  interface. No change needed in `eval/` or `docker/Dockerfile.baseline`.
- Official `main` moved to `9759226`: adds a background scene and `scripts/run_rerender.sh` (regenerate images from a
  recorded HDF5); `robofinals/distributed/` unchanged.
- Batch 4 sample `…4480106458132`: one `demo_0`, `success=True`, 2,953 steps, all three cameras in the HDF5 with one
  frame per step (50 Hz), 0 frozen `joint_pos` rows. No LeRobot copy.

## Decisions (recommendation, for the team lead)
- Train from LeRobot v30 (batches 1 and 3) plus batch 4 converted to the same format; skip batch 2 for image policies.
- Pod volume: about 21 GB of data, so a 50 GB volume.

## Next steps
- Write `data/hdf5_to_lerobot.py` for batch 4 (steps `[8:-1]`, state = `obs/joint_pos`, action = `actions`, 3 h264
  videos, fps label 30) with tests; run it on a CPU machine; upload to `doraemon-ecm27/ecm27-demos`.
- Ask the organisers: the head-camera resize for the checkpoint, and whether the 30-fps label is intended.
- Consider bumping the official pin from `17159e5` to `9759226` (README-only change for us) when convenient.
