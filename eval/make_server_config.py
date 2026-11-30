"""Write an evaluator server config from the official example config.

Usage:
    python eval/make_server_config.py --sim-dir /workspace/ecm2027_sim_track --device cpu \
        --out /workspace/configs/chamber_server_cpu.json

Copies configs/evaluation/chamber_server.example.json from the official repo and changes only
"layout" (absolute path of the scene inside --sim-dir) and "device" (official default "cpu";
"cuda:0" for the GPU check). Refuses a missing scene or a Git LFS pointer (run `git lfs pull`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

EXAMPLE_REL = Path("configs/evaluation/chamber_server.example.json")
DEFAULT_SCENE_REL = "robofinals/data/assets/Scene/scene04_1.usd"
_DEVICE = re.compile(r"^(cpu|cuda(:\d+)?)$")
_LFS_POINTER = b"version https://git-lfs.github.com/spec/"


def _scene_rel(example_layout: str) -> str:
    """Scene path relative to the repo, taken from the example's absolute layout."""
    layout = example_layout.replace("\\", "/")
    i = layout.find("robofinals/")
    return layout[i:] if i >= 0 else DEFAULT_SCENE_REL


def build_config(sim_dir, device: str = "cpu", example: Path | None = None) -> dict:
    if not _DEVICE.match(device or ""):
        raise ValueError(f"device must be 'cpu' or 'cuda[:N]', got {device!r}")
    sim_dir = Path(sim_dir).resolve()
    example = Path(example) if example else sim_dir / EXAMPLE_REL
    cfg = json.loads(example.read_text(encoding="utf-8"))
    scene = (sim_dir / _scene_rel(cfg.get("layout", ""))).resolve()
    if not scene.is_file():
        raise FileNotFoundError(f"scene file not found: {scene}")
    with scene.open("rb") as f:
        if f.read(len(_LFS_POINTER)) == _LFS_POINTER:
            raise ValueError(f"{scene} is a Git LFS pointer; run `git lfs pull` in {sim_dir}")
    cfg["layout"] = str(scene)
    cfg["device"] = device
    return cfg


def write_config(cfg: dict, out) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Write the evaluator server config.")
    parser.add_argument("--sim-dir", type=Path, required=True, help="official repo checkout")
    parser.add_argument("--device", default="cpu", help="cpu (official default) or cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--example", type=Path, default=None, help="default: <sim-dir>/" + str(EXAMPLE_REL))
    args = parser.parse_args(argv)
    try:
        out = write_config(build_config(args.sim_dir, args.device, args.example), args.out)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
