# DORAEMON ECM 2027 Team Setup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (native) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give team DORAEMON a tested repo skeleton, private HF repos, a validated 19-value action adapter and team tracking files, delivered as three reviewable PRs.

**Architecture:** Plain Python package (`policy/`, `data/`, `eval/`, `skills/`, `wipe/`) with pytest + GitHub Actions CI. The adapter is a pure NumPy function with no simulator dependency. HF repos are created empty; the demo index comes from metadata only, with no downloads.

**Tech Stack:** Python 3.12, NumPy, h5py, pytest, GitHub Actions, `hf` CLI / HF MCP, GitHub MCP.

**Spec:** Antony's session prompt (Steps 2-6) plus official README "Participant policy interface" (`../ecm2027_sim_track` @ `17159e5`).

## Global Constraints

- Official repo is read-only: `../ecm2027_sim_track`, never commit to it.
- Action = 19 float32: `[0:7]` left pose `[x,y,z,qx,qy,qz,qw]`, `[7:14]` right pose, `[14]` left grip, `[15]` right grip (closed -1.0, open +1.0), `[16:19]` base `[vx,vy,wz]`.
- Limits: |position| <= 10 m, |base vel| <= 10, quaternion norm >= 1e-6, all finite.
- requires-python >=3.12; deps numpy, h5py, pytest only.
- Never commit data, weights, tokens. Never merge PRs.
- HF org = `ACM-SINGAPORE`; GitHub repo = `antonyjasfer/doraemon-ecm27`.

## Verified against the official repo (no contradictions)

- README actions table and limits match the facts above. The README also accepts a 20-value legacy format; we only emit 19.
- `POINT_NAMES` in `robofinals_tasks/chamber_service_task.py` match the 13 CSV columns exactly; stage slices give 2/1/1/6/2/1 = 13.
- `ROBOT_RESET_ANCHOR_POS = (0.40, -0.85)`, +-0.10 m, +-10 deg, at HEAD `17159e5`.

## Review Focus

1. Pose passed with the wrong length (6 or 8 values) → `ValueError`, not silent reshape.
2. Value exactly at the limit (10.0, -10.0) → accepted; 10.0001 → rejected.
3. Non-unit but valid quaternion (e.g. `[0,0,0,2]`) → normalised to `[0,0,0,1]`, input array not mutated.
4. Integer / list inputs → still float32 output.
5. NaN in the base velocity (not just poses) → `ValueError`.

---

### Task 1: Scaffold (branch `claude/laughing-hawking-wna0mc` → PR into `main`)

**Files:** `pyproject.toml`, `.gitignore`, `README.md`, `.github/workflows/tests.yml`, `{data,eval,policy,skills,wipe}/__init__.py`, `docker/.gitkeep`, `tests/test_smoke.py`, `SESSION.md`, this plan.

- [ ] Bootstrap `main`: push one commit to `main` holding only `.gitignore`, so PRs have a base (the remote repo exists but is empty).
- [ ] Write the files with the exact contents from the prompt. Check the Actions syntax (`actions/checkout`, `actions/setup-python` current major) with Context7.
- [ ] `tests/test_smoke.py::test_packages_import`: imports all five packages. `pip install -e . && pytest -q` passes.
- [ ] Commit, push, open PR "Scaffold: package layout, CI, README".
- [ ] Branch protection on `main`: 1 approval plus the required check `tests`. The GitHub MCP has no protection endpoint, and GitHub Free cannot protect private repos, so expect to report exact click-steps (Settings → Branches/Rules).

### Task 2: Hugging Face (no git branch; output goes into Task 4's `data/DEMO_INDEX.md`)

- [ ] `hf auth whoami`: confirm login and membership of `ACM-SINGAPORE`. If the container has no token or huggingface.co is blocked, fall back to the HF MCP (`hf_whoami`, `hf_fs`) and tell you which one was used.
- [ ] Create if missing: `ACM-SINGAPORE/ecm27-demos` (dataset, private) and `ACM-SINGAPORE/ecm27-policies` (model, private). If creation cannot run here, give you the two `hf repos create` commands.
- [ ] List folder names only under `Roco/batch1` and `Roco/batch2` of `rocochallenge2025/ecm2027_sim_data`. Read `meta/info.json` (fps, robot_type, feature names/shapes).
- [ ] Write `data/DEMO_INDEX.md`: counts and names per batch, a metadata summary, the batch 2 LeRobot frozen-state warning (team uses HDF5), and one line on granting `rocochallenge@gmail.com` read access (org Settings → Members invite as read-only, or per-repo access; to be confirmed on Discord).

### Task 3: Action adapter (branch `feat/adapter` off Task 1 → PR base = scaffold branch)

**Interfaces — Produces:** `policy.adapter.to_action19(left_pose, right_pose, left_grip_closed: bool, right_grip_closed: bool, base_vel) -> np.ndarray` (shape `(19,)`, float32). Also constants `POS_LIMIT = 10.0`, `BASE_VEL_LIMIT = 10.0`, `QUAT_MIN_NORM = 1e-6`.

- [ ] Write `tests/test_adapter.py` first:
  - `test_shape_and_dtype`: `(19,)`, `float32`.
  - `test_slices`: `out[0:3]`/`out[7:10]` == positions, `out[3:7]`/`out[10:14]` == unit quats, `out[16:19]` == base_vel.
  - `test_gripper_signs`: closed → `-1.0`, open → `+1.0`, both arms independently.
  - `test_quaternion_normalised`: `[0,0,0,2]` → `[0,0,0,1]`; norm of each output quat ≈ 1; input not mutated.
  - `test_limits_inclusive`: 10.0 and -10.0 accepted.
  - Parametrised `test_raises_value_error`: NaN pose, inf pose, NaN base, quat norm 1e-7, position 10.0001, position -10.0001, base 10.0001, wrong pose length (6, 8), wrong base length (2).
- [ ] `pytest tests/test_adapter.py -q`: show the failure (`ModuleNotFoundError: policy.adapter`).
- [ ] Implement in `policy/adapter.py`: validate the raw float64 inputs (shape → finite → quat norm → position bounds → base bounds), then normalise, assemble, cast to float32.
- [ ] `pytest -q` all green; commit, push, open PR "Action adapter: to_action19 with validation".

### Task 4: Tracking files (branch `setup/tracking` off Task 1 → PR base = scaffold branch)

- [ ] `eval/results_template.csv`: header row only, the 21 columns from the prompt in that order (the 13 point names already verified).
- [ ] `tests/test_results_template.py::test_columns_match_point_names`: the 13 point columns equal the official `POINT_NAMES` (hard-coded copy, with a comment citing file and commit).
- [ ] `docs/DISCORD_QUESTIONS.md`: the 7 questions with channel and thread exactly as given.
- [ ] `data/DEMO_INDEX.md` from Task 2.
- [ ] `pytest -q` green; commit, push, open PR "Team tracking: results template, Discord questions, demo index".

### Task 5: Finish

- [ ] verification-before-completion: fresh `pytest -q` on each branch, showing the real output.
- [ ] requesting-code-review: one reviewer pass over all three branches; fix findings.
- [ ] finishing-a-development-branch: branches pushed, PRs open, nothing merged.
- [ ] Update `SESSION.md`; report repo URL, PR URLs, HF URLs, test output, and anything blocked.
