# doraemon-ecm27

Team DORAEMON's code for the Singapore Embodied AI Challenge for Manufacturing (ECM 2027), simulation track. We are building a policy that performs the six chamber-service stages (open lid, extract part, pack part, wipe the chamber, place the replacement, close lid) as separate skills that check their own results and retry, scored on the official 13-point, stage-gated scale. At run time the policy only uses camera images and robot joint data, and it sends the official 19-value action. The official simulator and policy interface live in [rocochallenge/ecm2027_sim_track](https://github.com/rocochallenge/ecm2027_sim_track); clone it next to this repo and never commit to it.

## Team roles

| Role | Owns |
|---|---|
| Team lead | Planning, integration, submissions |
| Simulator lead | Simulator setup, evaluation runs, Docker image |
| Data and evaluation | Demo pipeline (`data/`), results tracking (`eval/`) |
| Skills A (stages 1-3) | Open lid, extract part, pack part (`skills/`) |
| Wiping (stage 4) | Sponge pick-up and five-face wipe (`wipe/`) |
| Skills B (stages 5-6) | Place replacement, close lid (`skills/`) |

## Layout

`data/` demo index and loaders · `eval/` result tracking · `policy/` action adapter and policy client · `skills/` per-stage skills · `wipe/` wiping skill · `docker/` policy image · `tests/` pytest suite.

## Run tests

```bash
pip install -e .
pytest -q
```

## Team rules

1. Work on a branch (`feat/...`, `fix/...`, `setup/...`), never directly on `main`.
2. Open a pull request into `main` for every change.
3. Never merge your own pull request.
4. One teammate must approve before merging.
5. The `tests` check must pass before merging.
6. Never commit data, model weights or secrets (see `.gitignore`).
7. Session notes: each PR adds its own file `docs/sessions/YYYY-MM-DD-<topic>.md` (template in `docs/sessions/README.md`). Do not edit `SESSION.md` in feature PRs; it is a short index (current status + links) that only the team lead's docs PRs edit.

### Enforcing the rules on GitHub (if we upgrade)

GitHub Free cannot enforce branch protection on a private repo owned by a personal account; it needs GitHub Pro/Team, or a public repo. After upgrading, the repo owner does this:

1. Open the repo on GitHub → **Settings** → **Rules** → **Rulesets** → **New ruleset** → **New branch ruleset**.
2. **Ruleset name:** `protect-main`. **Enforcement status:** `Active`.
3. **Target branches** → **Add target** → **Include default branch**.
4. Tick **Restrict deletions** and **Block force pushes**.
5. Tick **Require a pull request before merging** → set **Required approvals** to `1`.
6. Tick **Require status checks to pass** → **Add checks** → type `tests` and select it (it appears after the workflow has run once on a PR).
7. Click **Create**.

(Classic alternative: **Settings** → **Branches** → **Add branch protection rule** → pattern `main` → tick **Require a pull request before merging** with 1 approval and **Require status checks to pass before merging** with `tests` → **Create**.)

## Robot frames

The Galbot has **two different end-effector frames**, both on `left_arm_link7` / `right_arm_link7`
(details and evidence: `policy/README_base_pose.md`):

- **Arm action targets** (the 19/20-value actions, robot root frame `base_link`) use **raw link7**:
  `policy.base_pose.link7_in_root(q)`.
- **Observed `eef_pos` / `eef_quat`** use the **eef frame = link7 turned 180° about x**:
  `policy.base_pose.ee_in_root(q)`.
- **Never send an observed eef pose back as a target**: its orientation is 180° off. Convert first:
  `T_target = T_eef @ inv(TCP_OFFSET)`.
