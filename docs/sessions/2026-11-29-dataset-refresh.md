# Dataset refresh (2026-11-29, branch data/dataset-refresh)

## Done
- Re-listed the official dataset (names and sizes only) and sampled 4 demos (2 × batch 2, 1 × batch 1, 1 × batch 3) in
  a temp folder outside the repo; inspected each with `data/inspect_hdf5.py` plus h5py metadata reads; deleted the
  downloads afterwards. No data committed.
- `data/DEMO_INDEX.md`: new repo id, new layout, 4-batch table with archive sizes, batch 3 (200) and batch 4 (300) names.
- `data/SCHEMA.md`: "Dataset refresh (2026-11-29)" section; outdated statements marked.
- `data/download_demos.py`: new default repo, downloads `Roco_ChamberTask/<batch>/<name>.tar.gz`, rejects unsafe
  archive members, extracts only the wanted files to `data_raw/Roco/<batch>/<name>/`, deletes the archive.
  `tests/test_demo_transfer.py` rewritten for this (tests written first, seen failing).

## Findings
- Repo is now `sgeaichallenge/ecm2027_sim_data`; `rocochallenge2025/ecm2027_sim_data` redirects (same commit `6578f07`).
- Layout: `Roco/` is gone. `Roco_ChamberTask/batch1..4/<name>.tar.gz` (173 / 227 / 200 / 300 = 900 demos, 1.63 TB),
  `Roco_ChamberTask_LeRobot_v30/` (batch 1 and 3 only), `docker/chamber_service/`.
- Every sampled HDF5 now has one successful attempt (`demo_0`); failed/empty attempts removed. B2's `demo_0` is
  byte-identical to the old `demo_7`.
- Batches 1 and 3: head 480×640 and both wrists 224×224 stored in the HDF5, one frame per action step (50 Hz).
- Batch 2: still no images in the HDF5; `galbot.zip` unchanged (byte-identical), still all attempts, still frozen
  `observation.state`. `data.attrs["total"]` still counts removed attempts.

## Next steps
- Re-download any demos used for training (old `data_raw/` copies are stale; B2 data is still valid as old `demo_7`).
- Decide whether batch 2 is usable for image policies (images only via the zip, aligned by row, success = zip tail?).
- Data lead: check batch 4 (not sampled here) and the `docker/chamber_service` folder.
