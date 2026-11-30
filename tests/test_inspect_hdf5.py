"""Tests for data/inspect_hdf5.py on a tiny synthetic HDF5 file."""

import h5py
import numpy as np
import pytest

from data.inspect_hdf5 import describe, main

N = 150  # frames


@pytest.fixture
def h5file(tmp_path):
    path = tmp_path / "demo.hdf5"
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f.attrs["fps"] = 30
        obs = f.create_group("obs")
        obs.create_dataset("joint_pos", data=np.arange(N * 77, dtype=np.float32).reshape(N, 77))
        obs.create_dataset("frozen_state", data=np.full((N, 77), 0.5, dtype=np.float32))
        obs.create_dataset("frozen_then_moving", data=np.r_[np.zeros((100, 2)), np.ones((N - 100, 2))])
        img = rng.integers(0, 255, size=(N, 8, 8, 3), dtype=np.uint8)
        obs.create_dataset("images/head", data=img)
        f.create_dataset("action", data=rng.normal(size=(N, 20)))
        f.create_dataset("time", data=np.arange(N) * 0.02)
        f.create_dataset("short", data=np.ones((5, 3)))
        f.create_dataset("nan_stream", data=np.full((120, 2), np.nan))
        f.create_dataset("scalar", data=7)
        f.create_dataset("name", data="ChamberServiceTask")
        f["action"].attrs["unit"] = "m"
    return path


def by_path(reports):
    return {r["path"]: r for r in reports}


def test_reports_every_dataset_path_with_shape_and_dtype(h5file):
    r = by_path(describe(h5file))
    datasets = {p for p, v in r.items() if v["kind"] == "dataset"}
    assert datasets == {
        "obs/joint_pos", "obs/frozen_state", "obs/frozen_then_moving", "obs/images/head",
        "action", "time", "short", "nan_stream", "scalar", "name",
    }
    assert r["obs/joint_pos"]["shape"] == (N, 77)
    assert r["obs/joint_pos"]["dtype"] == "float32"
    assert r["obs/images/head"]["shape"] == (N, 8, 8, 3)
    assert r["obs/images/head"]["dtype"] == "uint8"
    assert r["obs"]["kind"] == "group"


def test_frozen_stream_is_detected(h5file):
    r = by_path(describe(h5file))["obs/frozen_state"]
    assert r["frozen"] is True
    assert r["frozen_checked"] == 100


def test_changing_streams_are_not_frozen(h5file):
    r = by_path(describe(h5file))
    assert r["obs/joint_pos"]["frozen"] is False
    assert r["obs/images/head"]["frozen"] is False
    assert r["action"]["frozen"] is False


def test_frozen_check_only_looks_at_first_100_frames(h5file):
    # Identical for exactly the first 100 frames, then moves: still "frozen" by the
    # definition, but the first/last values make the later movement visible.
    r = by_path(describe(h5file))["obs/frozen_then_moving"]
    assert r["frozen"] is True
    assert r["first_equals_last"] is False


def test_frame_count_first_last_min_max(h5file):
    r = by_path(describe(h5file))["obs/joint_pos"]
    data = np.arange(N * 77, dtype=np.float32).reshape(N, 77)
    assert r["frames"] == N
    np.testing.assert_array_equal(r["first"], data[0])
    np.testing.assert_array_equal(r["last"], data[-1])
    assert r["min"] == data.min() and r["max"] == data.max()
    assert r["minmax_sampled"] is False


def test_min_max_computed_in_small_slices_matches_numpy(h5file):
    with h5py.File(h5file) as f:
        action = f["action"][()]
    r = by_path(describe(h5file, max_slice_bytes=500))["action"]
    assert r["min"] == action.min() and r["max"] == action.max()


def test_large_dataset_min_max_is_sampled(h5file):
    r = by_path(describe(h5file, full_scan_bytes=1000))["obs/images/head"]
    assert r["minmax_sampled"] is True


def test_never_reads_more_than_one_slice_at_a_time(h5file, monkeypatch):
    sizes = []
    original = h5py.Dataset.__getitem__

    def spy(self, key):
        out = original(self, key)
        sizes.append(np.asarray(out).nbytes)
        return out

    monkeypatch.setattr(h5py.Dataset, "__getitem__", spy)
    max_slice = 2000
    describe(h5file, max_slice_bytes=max_slice)
    row_bytes = 77 * 4  # largest single frame in the file (joint_pos)
    assert sizes and max(sizes) <= max(max_slice, row_bytes)


def test_short_stream_checks_all_its_frames(h5file):
    r = by_path(describe(h5file))["short"]
    assert r["frozen"] is True
    assert r["frozen_checked"] == 5


def test_all_nan_stream_counts_as_frozen(h5file):
    assert by_path(describe(h5file))["nan_stream"]["frozen"] is True


def test_scalar_and_string_datasets_have_no_frame_stats(h5file):
    r = by_path(describe(h5file))
    assert r["scalar"]["frames"] is None and r["scalar"]["value"] == 7
    assert r["name"]["frames"] is None and "ChamberServiceTask" in str(r["name"]["value"])


def test_time_dataset_reports_median_interval(h5file):
    r = by_path(describe(h5file))["time"]
    assert r["median_dt"] == pytest.approx(0.02)


def test_attributes_are_reported(h5file):
    r = by_path(describe(h5file))
    assert r[""]["attrs"]["fps"] == 30
    assert r["action"]["attrs"]["unit"] == "m"


def test_cli_prints_paths_and_flags_frozen_streams(h5file, capsys):
    assert main([str(h5file)]) == 0
    out = capsys.readouterr().out
    assert "obs/joint_pos" in out and "(150, 77)" in out and "float32" in out
    frozen_lines = [line for line in out.splitlines() if "FROZEN" in line]
    assert any("obs/frozen_state" in line for line in frozen_lines)
    assert not any("obs/joint_pos" in line for line in frozen_lines)


def test_cli_missing_file_returns_error(tmp_path, capsys):
    assert main([str(tmp_path / "nope.hdf5")]) != 0


# ---- chunk-aligned min/max (review follow-up) --------------------------------

from data.inspect_hdf5 import minmax_selections  # noqa: E402


def test_minmax_selections_start_on_chunk_boundaries():
    # Chunk row (10 frames x 192 B) fits in the slice budget: whole chunk rows per read.
    sels, sampled = minmax_selections((100, 8, 8, 3), (10, 4, 4, 3), 1, max_slice_bytes=4000,
                                      full_scan_bytes=10**9)
    assert not sampled
    assert all(s[0].start % 10 == 0 for s in sels)
    assert sels[0][0] == slice(0, 20) and sels[-1][0].stop == 100


def test_minmax_selections_tile_a_chunk_row_that_is_too_big():
    # One chunk row (10 frames x 192 B = 1920 B) > budget 500 B: read chunk by chunk.
    sels, _ = minmax_selections((20, 8, 8, 3), (10, 4, 4, 3), 1, max_slice_bytes=500,
                                full_scan_bytes=10**9)
    assert len(sels) == 2 * 2 * 2 * 1  # 2 chunk rows x 2 x 2 x 1 spatial chunks
    for s in sels:
        assert s[0].start % 10 == 0 and s[1].start % 4 == 0 and s[2].start % 4 == 0


def test_minmax_sampling_takes_whole_chunk_rows():
    sels, sampled = minmax_selections((100, 8, 8, 3), (10, 4, 4, 3), 1, max_slice_bytes=1920,
                                      full_scan_bytes=4000)
    assert sampled
    starts = sorted({s[0].start for s in sels})
    assert all(st % 10 == 0 for st in starts) and len(starts) < 10
    assert all(s[0].stop - s[0].start == 10 for s in sels)


def test_minmax_exact_on_chunked_compressed_dataset(tmp_path):
    rng = np.random.default_rng(1)
    data = rng.integers(3, 250, size=(60, 8, 8, 3), dtype=np.uint8)
    data[37, 5, 6, 2], data[12, 0, 1, 0] = 0, 255
    p = tmp_path / "chunked.hdf5"
    with h5py.File(p, "w") as f:
        f.create_dataset("img", data=data, chunks=(20, 4, 4, 3), compression="gzip")
    r = by_path(describe(p, max_slice_bytes=1000))["img"]
    assert (r["min"], r["max"], r["minmax_sampled"]) == (0, 255, False)


def test_empty_and_null_datasets_do_not_abort_the_report(tmp_path):
    p = tmp_path / "empty.hdf5"
    with h5py.File(p, "w") as f:
        f.create_dataset("null", data=h5py.Empty("f"))
        f.create_dataset("zero_frames", shape=(0, 3), dtype="f4")
        f.create_dataset("ok", data=np.ones((3, 2)))
    r = by_path(describe(p))
    assert r["null"]["shape"] is None and r["zero_frames"]["frames"] == 0 and r["ok"]["frames"] == 3
