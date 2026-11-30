# Demo data on Linux: download, inspect, document, upload

For Akash. Goal: download 5 demos (3 from batch 1, 2 from batch 2), inspect each, update
`data/SCHEMA.md`, and upload the 5 demos to our private dataset `doraemon-ecm27/ecm27-demos`.
Run everything from the repo root. Nothing in `data_raw/` is ever committed (it is in `.gitignore`).

**You need:** Python 3.12, git, about **10 GB free disk**, and a Hugging Face account in the `doraemon-ecm27` org.
RAM is not a problem: inspecting a 2.9 GB demo peaked at ~210 MB and took ~25 s.

## 1. Set up

The scripts reach `main` when the `feat/data-schema` PR is merged; until then, use
`git switch feat/data-schema && git pull` instead of the first command below.

```bash
git switch main && git pull
git switch -c data/schema-5-demos
```

```bash
python3.12 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -e ".[data]"
```

```bash
pytest -q
```

All tests should pass.

## 2. Log in to Hugging Face

Create a token at huggingface.co → Settings → Access Tokens. A **Write** token works, or a fine-grained
token with write access to `doraemon-ecm27/ecm27-demos`. Paste it **only** into the prompt below, never into a
file, chat or commit.

```bash
hf auth login
```

```bash
hf auth whoami
```

`whoami` must list the org `doraemon-ecm27`.

## 3. Download 5 demos

The two commands below fetch about 8 GB in total.

| Batch | Demo | HDF5 size |
|---|---|---|
| batch1 | `ChamberServiceTask_1793172869923601` | 2.94 GB (already described in SCHEMA.md as B1) |
| batch1 | `ChamberServiceTask_1793177582078187` | 2.49 GB |
| batch1 | `ChamberServiceTask_1793352206530820` | 2.52 GB |
| batch2 | `ChamberServiceTask_1792554403175855` | 0.03 GB + zip 0.09 GB (B2 in SCHEMA.md) |
| batch2 | `ChamberServiceTask_1793156157902558` | 0.03 GB + zip |

```bash
python data/download_demos.py --out data_raw --names ChamberServiceTask_1793172869923601 ChamberServiceTask_1793177582078187 ChamberServiceTask_1793352206530820
```

Batch 2 keeps its camera images only in `galbot.zip`, so fetch the zip too:

```bash
python data/download_demos.py --out data_raw --include-zip --names ChamberServiceTask_1792554403175855 ChamberServiceTask_1793156157902558
```

Re-running is safe: files already present are skipped. If a download sits at 0 bytes for minutes, the Xet
client may be blocked on your network; stop it (Ctrl+C) and re-run the same command with `--no-xet` added.

## 4. Inspect each demo

This writes one report per demo into `data_raw/` (not committed). Expect about 25 s per 2.5–3 GB batch 1
file (longer for the rare 19 GB ones); batch 2 files take seconds.

```bash
for f in data_raw/Roco/batch*/*/galbot_success.hdf5; do d=$(basename "$(dirname "$f")"); echo "== $d"; python data/inspect_hdf5.py "$f" > "data_raw/inspect_$d.txt"; tail -1 "data_raw/inspect_$d.txt"; done
```

Quick views of a report (replace the name):

```bash
grep -E '^\[group\] data/demo_[0-9]+ ' data_raw/inspect_ChamberServiceTask_1793177582078187.txt
```

That lists the attempts with `num_samples` and `success`.

```bash
grep -E '^\[data\]' data_raw/inspect_ChamberServiceTask_1793177582078187.txt | grep -v -E 'initial_state|raw_input|raw_action' | cut -c1-200
```

That lists the main streams with shapes, ranges and FROZEN flags.

Batch 2 zip contents, without extracting (works even where `unzip` is not installed):

```bash
python -m zipfile -l data_raw/Roco/batch2/ChamberServiceTask_1793156157902558/galbot.zip
```

## 5. Update `data/SCHEMA.md`

For each new demo, compare its report with the B1/B2 description and record what differs:

- **Attempts:** how many `demo_N` groups there are, which have `success: True`, and their `num_samples`. Frames × 0.02 s gives the length in seconds.
- **Fields:** any path, shape or dtype not in the field table. Are batch 1 images present? Are batch 2 images absent?
- **Frozen streams:** any robot or object stream marked FROZEN. Buttons and flags are expected to be frozen; `obs/joint_pos` is not.
- **Size:** the file size from the `Size:` line.
- **UNKNOWN list:** settle any of the numbered UNKNOWNs you can, and keep the evidence next to the answer.

Then commit only the document and open a PR to `main`. Never merge your own PR.

```bash
git add data/SCHEMA.md
```

```bash
git commit -m "docs(data): SCHEMA.md from 5 inspected demos"
```

```bash
git push -u origin data/schema-5-demos
```

## 6. Upload the 5 demos

The repo `doraemon-ecm27/ecm27-demos` must already exist and be **private**. The script refuses otherwise and never
creates it. Check first with a dry run, which needs no network:

```bash
python data/upload_demos.py --src data_raw --dry-run --names ChamberServiceTask_1793172869923601 ChamberServiceTask_1793177582078187 ChamberServiceTask_1793352206530820 ChamberServiceTask_1792554403175855 ChamberServiceTask_1793156157902558
```

Upload the batch 1 demos (HDF5 + JSON):

```bash
python data/upload_demos.py --src data_raw --names ChamberServiceTask_1793172869923601 ChamberServiceTask_1793177582078187 ChamberServiceTask_1793352206530820
```

Upload the batch 2 demos with their zips:

```bash
python data/upload_demos.py --src data_raw --include-zip --names ChamberServiceTask_1792554403175855 ChamberServiceTask_1793156157902558
```

Each demo lands at `Roco/<batch>/<demo>/` in the repo, the same path as in the official dataset. Check what arrived:

```bash
python -c "from huggingface_hub import HfApi; print('\n'.join(sorted(HfApi().list_repo_files('doraemon-ecm27/ecm27-demos', repo_type='dataset'))))"
```

## 7. Free the disk

Only after the upload check above lists all 5 folders:

```bash
rm -rf data_raw/Roco
```

On Windows the same Python commands work in PowerShell. Create the venv with `py -3.12 -m venv .venv`, activate
with `.venv\Scripts\activate`, run the step-4 inspect command once per file instead of the bash loop, and delete
`data_raw\Roco` in Explorer instead of `rm -rf`.
