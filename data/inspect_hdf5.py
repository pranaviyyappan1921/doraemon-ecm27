"""Inspect an HDF5 demo file without loading it into memory.

Usage:
    python data/inspect_hdf5.py data_raw/Roco/batch1/<demo>/galbot_success.hdf5

For every group and dataset it prints the path, shape, dtype and attributes. For
every numeric dataset with a frame axis (axis 0) it also prints the frame count,
first and last frame, min/max, and whether the stream is FROZEN (its first 100
frames are identical). Everything is read in bounded slices, so a multi-GB file
works on an 8 GB laptop; min/max of very large datasets is computed on a sample
of frames and marked "sampled".

Runs on Windows and Linux (pathlib only, no shell commands).
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import h5py
import numpy as np

FROZEN_FRAMES = 100
MAX_SLICE_BYTES = 64 * 2**20     # largest single read
FULL_SCAN_BYTES = 512 * 2**20    # above this, min/max uses a sample of frames
TIME_HINTS = ("time", "stamp")
PRINT_VALUES = 12                # values shown for first/last frames


def _row_bytes(ds) -> int:
    return max(1, int(np.prod(ds.shape[1:], dtype=np.int64)) * ds.dtype.itemsize)


def _rows_per_slice(ds, max_slice_bytes: int) -> int:
    return max(1, max_slice_bytes // _row_bytes(ds))


def _ranges(stop: int, step: int):
    for start in range(0, stop, step):
        yield start, min(stop, start + step)


def _same_as(block: np.ndarray, ref: np.ndarray) -> bool:
    """True if every frame in block equals ref (NaN counts as equal to NaN)."""
    eq = block == ref
    if block.dtype.kind == "f":
        eq |= np.isnan(block) & np.isnan(ref)
    return bool(np.all(eq))


def _small(value):
    """Make an attribute or scalar value printable and comparable."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.size > 20:
            return f"<array shape={value.shape} dtype={value.dtype}>"
        return [_small(v) for v in value.tolist()] if value.dtype.kind in "OSU" else value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _attrs(obj) -> dict:
    return {k: _small(v) for k, v in obj.attrs.items()}


def minmax_selections(shape, chunks, itemsize, max_slice_bytes, full_scan_bytes):
    """Plan the reads for min/max so each compressed chunk is decompressed at most once.

    Blocks along the frame axis start on chunk boundaries. If one chunk row (chunks[0]
    frames x a whole frame) is bigger than max_slice_bytes, it is read chunk by chunk.
    Datasets larger than full_scan_bytes are sampled by taking every k-th block (whole
    chunk rows), so sampling really reads less. Returns (selections, sampled).
    """
    n = shape[0]
    row = max(1, int(np.prod(shape[1:], dtype=np.int64))) * itemsize
    stride = max(1, math.ceil(n * row / full_scan_bytes))
    tiles = None
    if chunks is None:  # contiguous: a slice reads only its bytes, so small blocks sample well
        step = max(1, max_slice_bytes // row)
        if stride > 1:  # ~8 sampled blocks spread over the whole dataset
            step = max(1, min(step, math.ceil(n / (stride * 8))))
    elif chunks[0] * row <= max_slice_bytes:  # several whole chunk rows per read
        step = max(chunks[0], (max_slice_bytes // row) // chunks[0] * chunks[0])
    else:                                     # one chunk row at a time, chunk by chunk
        step, tiles = chunks[0], chunks[1:]
    blocks = list(_ranges(n, step))
    picked = blocks[::stride]
    sels = []
    for s, e in picked:
        if tiles is None:
            sels.append((slice(s, e),))
            continue
        grids = [range(0, dim, c) for dim, c in zip(shape[1:], tiles)]
        for idx in itertools.product(*grids):
            sels.append((slice(s, e),) + tuple(slice(i, min(d, i + c))
                                               for i, d, c in zip(idx, shape[1:], tiles)))
    return sels, len(picked) < len(blocks)


def _numeric_stats(ds, frozen_frames, max_slice_bytes, full_scan_bytes) -> dict:
    n = ds.shape[0]
    rows = _rows_per_slice(ds, max_slice_bytes)
    first, last = ds[0], ds[n - 1]
    out = {"first": first, "last": last}
    out["first_equals_last"] = _same_as(np.asarray(last)[None], np.asarray(first))

    checked = min(frozen_frames, n)
    frozen = True
    for s, e in _ranges(checked, rows):
        if not _same_as(ds[s:e], first):
            frozen = False
            break
    out["frozen"] = frozen if n > 1 else None
    out["frozen_checked"] = checked

    # min/max: chunk-aligned reads; very large datasets are sampled by whole chunk rows.
    sels, sampled = minmax_selections(ds.shape, ds.chunks, ds.dtype.itemsize,
                                      max_slice_bytes, full_scan_bytes)
    lo, hi = None, None
    for sel in sels:
        block = np.asarray(ds[sel])
        if block.dtype.kind == "f":
            block = block[~np.isnan(block)]
        if block.size:
            bmin, bmax = block.min(), block.max()
            lo = bmin if lo is None else min(lo, bmin)
            hi = bmax if hi is None else max(hi, bmax)
    out["min"] = float("nan") if lo is None else _small(lo)
    out["max"] = float("nan") if hi is None else _small(hi)
    out["minmax_sampled"] = sampled

    name = ds.name.rsplit("/", 1)[-1].lower()
    if ds.ndim == 1 and n > 1 and any(h in name for h in TIME_HINTS):
        t = np.asarray(ds[0:min(n, rows)], dtype=np.float64)
        out["median_dt"] = float(np.median(np.diff(t)))
    return out


def describe(path, frozen_frames: int = FROZEN_FRAMES, max_slice_bytes: int = MAX_SLICE_BYTES,
             full_scan_bytes: int = FULL_SCAN_BYTES) -> list[dict]:
    """Return one report dict per group/dataset ("" is the root group)."""
    reports = []
    with h5py.File(Path(path), "r") as f:
        reports.append({"path": "", "kind": "group", "attrs": _attrs(f)})

        def visit(name, obj):
            if isinstance(obj, h5py.Group):
                reports.append({"path": name, "kind": "group", "attrs": _attrs(obj)})
                return
            if not isinstance(obj, h5py.Dataset):
                return
            r = {"path": name, "kind": "dataset",
                 "shape": None if obj.shape is None else tuple(obj.shape),
                 "dtype": str(obj.dtype), "attrs": _attrs(obj), "frames": None,
                 "frozen": None, "value": None}
            if obj.shape is None:  # null dataspace (h5py.Empty): nothing to read
                r["value"] = "<empty>"
            elif obj.ndim == 0:
                r["value"] = _small(obj[()])
            elif obj.shape[0] == 0:
                r["frames"] = 0
            elif obj.dtype.kind in "biuf":
                r["frames"] = obj.shape[0]
                r.update(_numeric_stats(obj, frozen_frames, max_slice_bytes, full_scan_bytes))
            else:
                r["frames"] = obj.shape[0]
                r["value"] = _small(obj[0])  # first entry of a string/compound array
            reports.append(r)

        f.visititems(visit)
    return reports


def _fmt_values(a) -> str:
    flat = np.asarray(a).ravel()
    vals = np.array2string(flat[:PRINT_VALUES], precision=4, separator=", ", max_line_width=10**6)
    more = f" ... ({flat.size} values)" if flat.size > PRINT_VALUES else ""
    return vals + more


def format_report(path, reports: list[dict]) -> str:
    p = Path(path)
    size = p.stat().st_size
    lines = [f"File: {p}", f"Size: {size:,} bytes ({size / 1e9:.3f} GB)", ""]
    for r in reports:
        name = r["path"] or "/"
        attrs = f"  attrs={r['attrs']}" if r["attrs"] else ""
        if r["kind"] == "group":
            lines.append(f"[group] {name}{attrs}")
            continue
        head = f"[data]  {name}  shape={r['shape']}  dtype={r['dtype']}"
        if r["frames"] is None:
            lines.append(f"{head}  value={r['value']!r}{attrs}")
            continue
        if "min" not in r:
            lines.append(f"{head}  frames={r['frames']}  first={r['value']!r}{attrs}")
            continue
        state = (f"FROZEN (first {r['frozen_checked']} frames identical)" if r["frozen"]
                 else "changing" if r["frozen"] is False else "single frame")
        sampled = " (sampled)" if r["minmax_sampled"] else ""
        dt = f"  median_dt={r['median_dt']:.6g}" if "median_dt" in r else ""
        lines.append(f"{head}  frames={r['frames']}  min={r['min']}  max={r['max']}{sampled}"
                     f"  {state}  first==last={r['first_equals_last']}{dt}{attrs}")
        lines.append(f"        first: {_fmt_values(r['first'])}")
        lines.append(f"        last:  {_fmt_values(r['last'])}")
    frozen = [r["path"] for r in reports if r.get("frozen")]
    lines += ["", f"Frozen streams ({len(frozen)}): " + (", ".join(frozen) if frozen else "none")]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("file", type=Path, help="HDF5 file to inspect")
    parser.add_argument("--frozen-frames", type=int, default=FROZEN_FRAMES)
    parser.add_argument("--max-slice-mb", type=float, default=MAX_SLICE_BYTES / 2**20)
    parser.add_argument("--full-scan-mb", type=float, default=FULL_SCAN_BYTES / 2**20)
    args = parser.parse_args(argv)
    if not args.file.is_file():
        print(f"error: file not found: {args.file}", file=sys.stderr)
        return 2
    reports = describe(args.file, args.frozen_frames, int(args.max_slice_mb * 2**20),
                       int(args.full_scan_mb * 2**20))
    print(format_report(args.file, reports))
    return 0


if __name__ == "__main__":
    sys.exit(main())
