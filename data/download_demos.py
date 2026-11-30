"""Download named demos from the official ECM 2027 dataset.

Usage:
    python data/download_demos.py --names ChamberServiceTask_1793172869923601 \
        batch2/ChamberServiceTask_1792554403175855 --out data_raw

Hub layout (since 2026-11-29, repo sgeaichallenge/ecm2027_sim_data; the old name
rocochallenge2025/ecm2027_sim_data redirects): one archive per demo,
Roco_ChamberTask/<batch>/<name>.tar.gz, holding <name>/galbot_success.hdf5,
<name>/running_args.json and, in batch 2 only, <name>/galbot.zip.

Each name is looked up in data/DEMO_INDEX.md to find its batch (or give it as
"batchN/<name>"). The archive is downloaded, checked (no absolute or ".." paths),
extracted to <out>/Roco/<batch>/<name>/ (the layout upload_demos.py and the inspect
commands use) and then deleted. Only galbot_success.hdf5 and running_args.json are
kept by default; --include-zip also keeps galbot.zip. Demos whose two files are
already present are skipped.

Demos are large (batch 1: 1.3-19 GB each). The LeRobot copies are NOT used.
Runs on Windows and Linux (pathlib only). Public dataset: no login needed.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tarfile
from pathlib import Path

DEFAULT_REPO = "sgeaichallenge/ecm2027_sim_data"
HUB_ROOT = "Roco_ChamberTask"
INDEX = Path(__file__).resolve().with_name("DEMO_INDEX.md")
FILES = ("galbot_success.hdf5", "running_args.json")
ZIP = "galbot.zip"

_BATCH_HEADING = re.compile(r"^##\s+Batch\s+(\d+)\b", re.IGNORECASE)
_DEMO_LINE = re.compile(r"^-\s+(ChamberServiceTask_\d+)\s*$")
_PREFIXED = re.compile(r"^(?:Roco/|Roco_ChamberTask/)?(batch\d+)/(ChamberServiceTask_\d+)(?:\.tar\.gz)?/?$")


def load_index(path: Path = INDEX) -> dict[str, str]:
    """Map demo name -> batch ("batch1" ... "batch4") from DEMO_INDEX.md."""
    index, batch = {}, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if m := _BATCH_HEADING.match(line):
            batch = f"batch{m.group(1)}"
        elif batch and (m := _DEMO_LINE.match(line.strip())):
            index[m.group(1)] = batch
    return index


def resolve(names, index: dict[str, str]) -> list[tuple[str, str]]:
    """Turn user-given names into (batch, name) pairs."""
    pairs = []
    for raw in names:
        name = raw.replace("\\", "/").strip()
        if m := _PREFIXED.match(name):
            pairs.append((m.group(1), m.group(2)))
        elif name in index:
            pairs.append((index[name], name))
        else:
            raise ValueError(f"unknown demo '{raw}': not in DEMO_INDEX.md; "
                             "give it as batchN/<name> if it is new")
    return pairs


def local_paths(batch: str, name: str, include_zip: bool = False) -> list[str]:
    """Files wanted locally for one demo, relative to <out>."""
    files = FILES + ((ZIP,) if include_zip else ())
    return [f"Roco/{batch}/{name}/{f}" for f in files]


def archive_path(batch: str, name: str) -> str:
    return f"{HUB_ROOT}/{batch}/{name}.tar.gz"


def _extract(archive: Path, name: str, dest: Path, keep: tuple[str, ...]) -> None:
    """Extract <name>/<file> members listed in `keep` into dest/<name>/, refusing unsafe paths."""
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            parts = Path(m.name).parts
            if m.name.startswith(("/", "\\")) or ".." in parts or m.issym() or m.islnk():
                raise ValueError(f"unsafe archive member {m.name!r} in {archive.name}")
        for m in members:
            parts = Path(m.name).parts
            if m.isfile() and len(parts) == 2 and parts[0] == name and parts[1] in keep:
                target = dest / name / parts[1]
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(m) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out, length=16 << 20)


def download(names, out, repo: str = DEFAULT_REPO, include_zip: bool = False,
             index: dict[str, str] | None = None) -> list[str]:
    """Download and extract the named demos that are not complete locally.

    Returns the wanted local paths (relative to out) that are still absent afterwards:
    the demo is not on the Hub, or its archive lacks the file (e.g. galbot.zip for a
    batch 1 demo). An empty list means everything is present.
    """
    out = Path(out)
    pairs = list(dict.fromkeys(resolve(names, load_index() if index is None else index)))
    todo = []
    for b, n in pairs:
        if all((out / p).is_file() for p in local_paths(b, n)):
            print(f"skip (already present): {out / 'Roco' / b / n}")
        else:
            todo.append((b, n))
    if todo:
        from huggingface_hub import hf_hub_download  # imported late: tests use a fake
        from huggingface_hub import errors
        not_found_errors = tuple(getattr(errors, e) for e in ("EntryNotFoundError", "RemoteEntryNotFoundError")
                                 if hasattr(errors, e))
        keep = FILES + ((ZIP,) if include_zip else ())
        for b, n in todo:
            print(f"downloading {archive_path(b, n)} from {repo} ...")
            try:
                archive = Path(hf_hub_download(repo_id=repo, filename=archive_path(b, n),
                                               repo_type="dataset", local_dir=str(out / ".download")))
            except not_found_errors:
                print(f"not on the Hub (skipped): {archive_path(b, n)}")
                continue
            try:
                _extract(archive, n, out / "Roco" / b, keep)
            finally:
                archive.unlink(missing_ok=True)
        shutil.rmtree(out / ".download", ignore_errors=True)
    else:
        print("nothing to download")
    missing = [p for b, n in pairs for p in local_paths(b, n, include_zip) if not (out / p).is_file()]
    for p in missing:
        print(f"missing after download: {p}")
    return missing


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Download ECM 2027 demos (HDF5) from per-demo tar.gz archives.")
    parser.add_argument("--names", nargs="+", required=True,
                        help="demo folder names, e.g. ChamberServiceTask_1793172869923601")
    parser.add_argument("--out", type=Path, default=Path("data_raw"))
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--include-zip", action="store_true", help="also fetch galbot.zip")
    parser.add_argument("--no-xet", action="store_true",
                        help="plain HTTPS download (use behind proxies where Xet hangs)")
    args = parser.parse_args(argv)
    if args.no_xet:
        os.environ["HF_HUB_DISABLE_XET"] = "1"
    try:
        not_found = download(args.names, args.out, args.repo, args.include_zip)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    required = [p for p in not_found if not p.endswith(ZIP)]  # galbot.zip is optional
    if required:
        print(f"error: {len(required)} required file(s) not on the Hub", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
