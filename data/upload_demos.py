"""Upload named local demo folders to the team's private Hugging Face dataset.

Usage (after `hf auth login` with a write token for the doraemon-ecm27 org):
    python data/upload_demos.py --names ChamberServiceTask_1793172869923601 --src data_raw
    python data/upload_demos.py --names ... --dry-run      # show what would be uploaded

Each demo is read from <src>/Roco/<batch>/<name>/ (the layout download_demos.py
writes) and uploaded to the same Roco/<batch>/<name>/ path in the repo. Only
galbot_success.hdf5 and running_args.json are uploaded unless --include-zip.

Safety: the script never creates the repo (create it on huggingface.co as
private), and it refuses to upload to a public repo, because the competition
data licence allows competition and academic use only.
Runs on Windows and Linux (pathlib only).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_REPO = "doraemon-ecm27/ecm27-demos"
FILES = ["galbot_success.hdf5", "running_args.json"]
ZIP = "galbot.zip"


def find_local(src, name: str) -> tuple[str, Path]:
    """Return (batch, folder) for a demo under <src>/Roco/<batch>/<name>."""
    src = Path(src)
    parts = name.replace("\\", "/").strip("/").split("/")
    demo = parts[-1]
    batch_hint = parts[-2] if len(parts) >= 2 and parts[-2].startswith("batch") else "*"
    hits = sorted(p for p in (src / "Roco").glob(f"{batch_hint}/{demo}") if p.is_dir())
    if not hits:
        raise FileNotFoundError(f"demo '{name}' not found under {src / 'Roco'}")
    if len(hits) > 1:
        raise ValueError(f"demo '{name}' found in several batches: {hits}")
    return hits[0].parent.name, hits[0]


def upload(names, src, repo: str = DEFAULT_REPO, include_zip: bool = False,
           dry_run: bool = False, allow_public: bool = False) -> None:
    demos = [find_local(src, n) for n in names]  # fail before uploading anything
    for _, folder in demos:
        if not (folder / FILES[0]).is_file():
            raise FileNotFoundError(f"{folder} has no {FILES[0]}; refusing to upload an incomplete demo")
    patterns = FILES + ([ZIP] if include_zip else [])
    for batch, folder in demos:
        files = [folder / f for f in patterns if (folder / f).is_file()]
        size = sum(f.stat().st_size for f in files) / 1e9
        print(f"{'[dry-run] ' if dry_run else ''}{folder} -> {repo}:Roco/{batch}/{folder.name} "
              f"({len(files)} files, {size:.3f} GB)")
    if dry_run:
        return

    from huggingface_hub import HfApi  # imported late: dry runs and tests need no hub
    api = HfApi()
    try:
        info = api.repo_info(repo, repo_type="dataset")
    except Exception as exc:  # missing repo, no login, no access
        raise RuntimeError(f"cannot access dataset repo {repo}: {exc}. If it does not exist, "
                           "create it on huggingface.co (private), then run `hf auth login`.") from exc
    if not getattr(info, "private", False) and not allow_public:
        raise RuntimeError(f"{repo} is public; refusing to upload competition data "
                           "(licence: competition and academic use only).")
    for batch, folder in demos:
        api.upload_folder(folder_path=str(folder), path_in_repo=f"Roco/{batch}/{folder.name}",
                          repo_id=repo, repo_type="dataset", allow_patterns=patterns,
                          commit_message=f"Add demo {batch}/{folder.name}")
        print(f"uploaded {batch}/{folder.name}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Upload demo folders to the team HF dataset.")
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--src", type=Path, default=Path("data_raw"))
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--include-zip", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        upload(args.names, args.src, args.repo, args.include_zip, args.dry_run)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
