"""Tests for data/download_demos.py and data/upload_demos.py.

huggingface_hub is replaced by a fake module, so no network or token is needed.
"""

import io
import sys
import tarfile
import types
from pathlib import Path

import pytest

from data import download_demos as dl
from data import upload_demos as up

B1 = "ChamberServiceTask_1793172869923601"
B2 = "ChamberServiceTask_1792554403175855"
B3 = "ChamberServiceTask_1793761533049661"
INDEX_TEXT = f"""# Demo index

## Batch 1 (2)

- {B1}
- ChamberServiceTask_1793175080863674

## Batch 2 (1)

- {B2}

## Batch 3 (1)

- {B3}
"""


@pytest.fixture
def index_file(tmp_path):
    p = tmp_path / "DEMO_INDEX.md"
    p.write_text(INDEX_TEXT, encoding="utf-8")
    return p


# ---- index and name resolution ---------------------------------------------

def test_load_index_maps_names_to_batches(index_file):
    idx = dl.load_index(index_file)
    assert idx == {B1: "batch1", "ChamberServiceTask_1793175080863674": "batch1", B2: "batch2", B3: "batch3"}


def test_real_demo_index_has_all_four_batches():
    idx = dl.load_index()
    counts = {b: sum(v == b for v in idx.values()) for b in ("batch1", "batch2", "batch3", "batch4")}
    assert counts == {"batch1": 173, "batch2": 227, "batch3": 200, "batch4": 300}


def test_resolve_accepts_plain_and_batch_prefixed_names(index_file):
    idx = dl.load_index(index_file)
    assert dl.resolve([B1, f"batch2/{B2}", f"Roco/batch2/{B2}/",
                       f"Roco_ChamberTask/batch3/{B3}.tar.gz"], idx) == [
        ("batch1", B1), ("batch2", B2), ("batch2", B2), ("batch3", B3)]


def test_resolve_unknown_name_raises_clear_error(index_file):
    with pytest.raises(ValueError, match="not in DEMO_INDEX"):
        dl.resolve(["ChamberServiceTask_0000"], dl.load_index(index_file))


def test_default_repo_is_the_renamed_official_dataset():
    assert dl.DEFAULT_REPO == "sgeaichallenge/ecm2027_sim_data"


# ---- download (one <name>.tar.gz per demo under Roco_ChamberTask/<batch>/) --------

class EntryNotFoundError(Exception):
    pass


def fake_hub(monkeypatch, **attrs):
    mod = types.ModuleType("huggingface_hub")
    errors = types.ModuleType("huggingface_hub.errors")
    errors.EntryNotFoundError = EntryNotFoundError
    mod.errors = errors
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, "huggingface_hub", mod)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    return mod


def make_archive(path, name, members=("galbot_success.hdf5", "running_args.json", "galbot.zip"), extra=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for arcname in [f"{name}/{m}" for m in members] + list(extra):
            data = f"content of {arcname}".encode()
            info = tarfile.TarInfo(arcname)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def archive_hub(monkeypatch, calls, members=None, extra=(), missing=()):
    """Fake hf_hub_download that serves a small tar.gz for every requested demo."""
    def hf_hub_download(repo_id, filename, repo_type, local_dir):
        calls.append(dict(repo_id=repo_id, filename=filename, repo_type=repo_type, local_dir=local_dir))
        name = filename.rsplit("/", 1)[-1].removesuffix(".tar.gz")
        if name in missing:
            raise EntryNotFoundError(filename)
        dest = Path(local_dir) / filename
        kw = {} if members is None else {"members": members}
        make_archive(dest, name, extra=extra, **kw)
        return str(dest)
    fake_hub(monkeypatch, hf_hub_download=hf_hub_download)


def test_download_fetches_archives_and_extracts_into_roco_layout(tmp_path, index_file, monkeypatch):
    calls = []
    archive_hub(monkeypatch, calls)
    out = tmp_path / "out"
    assert dl.download([B1, B2], out, index=dl.load_index(index_file)) == []
    assert [c["filename"] for c in calls] == [f"Roco_ChamberTask/batch1/{B1}.tar.gz",
                                              f"Roco_ChamberTask/batch2/{B2}.tar.gz"]
    assert {c["repo_id"] for c in calls} == {"sgeaichallenge/ecm2027_sim_data"}
    assert {c["repo_type"] for c in calls} == {"dataset"}
    for batch, name in (("batch1", B1), ("batch2", B2)):
        demo = out / "Roco" / batch / name
        assert (demo / "galbot_success.hdf5").read_bytes() == f"content of {name}/galbot_success.hdf5".encode()
        assert (demo / "running_args.json").is_file()
        assert not (demo / "galbot.zip").exists()  # optional, only with include_zip
    assert not list(out.rglob("*.tar.gz"))  # archives are deleted after extraction


def test_download_keeps_zip_only_when_asked(tmp_path, index_file, monkeypatch):
    archive_hub(monkeypatch, [])
    dl.download([B2], tmp_path, index=dl.load_index(index_file), include_zip=True)
    assert (tmp_path / "Roco" / "batch2" / B2 / "galbot.zip").is_file()


def test_download_does_nothing_when_everything_is_present(tmp_path, index_file, monkeypatch):
    calls = []
    archive_hub(monkeypatch, calls)
    demo = tmp_path / "Roco" / "batch1" / B1
    demo.mkdir(parents=True)
    for f in ("galbot_success.hdf5", "running_args.json"):
        (demo / f).write_bytes(b"x")
    assert dl.download([B1], tmp_path, index=dl.load_index(index_file)) == []
    assert calls == []
    assert (demo / "galbot_success.hdf5").read_bytes() == b"x"  # not overwritten


def test_download_fetches_the_archive_when_one_file_is_missing(tmp_path, index_file, monkeypatch):
    calls = []
    archive_hub(monkeypatch, calls)
    demo = tmp_path / "Roco" / "batch1" / B1
    demo.mkdir(parents=True)
    (demo / "galbot_success.hdf5").write_bytes(b"x")
    dl.download([B1], tmp_path, index=dl.load_index(index_file))
    assert len(calls) == 1 and (demo / "running_args.json").is_file()


def test_download_rejects_archive_members_outside_the_demo_folder(tmp_path, index_file, monkeypatch):
    archive_hub(monkeypatch, [], extra=("../evil.txt",))
    with pytest.raises(ValueError, match="unsafe"):
        dl.download([B1], tmp_path / "out", index=dl.load_index(index_file))
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "out" / "evil.txt").exists()


def test_download_reports_demos_not_on_the_hub(tmp_path, index_file, monkeypatch, capsys):
    archive_hub(monkeypatch, [], missing=(B1,))
    not_found = dl.download([B1], tmp_path, index=dl.load_index(index_file))
    assert f"Roco/batch1/{B1}/galbot_success.hdf5" in not_found
    assert "not on the Hub" in capsys.readouterr().out


def test_download_cli_rejects_unknown_name(tmp_path, monkeypatch, capsys):
    archive_hub(monkeypatch, [])
    assert dl.main(["--names", "ChamberServiceTask_0000", "--out", str(tmp_path)]) != 0
    assert "not in DEMO_INDEX" in capsys.readouterr().err


def test_download_cli_fails_when_the_archive_lacks_the_hdf5(tmp_path, monkeypatch):
    archive_hub(monkeypatch, [], members=("running_args.json",))
    assert dl.main(["--names", B1, "--out", str(tmp_path)]) != 0


def test_download_cli_ok_when_only_the_optional_zip_is_missing(tmp_path, monkeypatch):
    # batch 1 archives carry no galbot.zip
    archive_hub(monkeypatch, [], members=("galbot_success.hdf5", "running_args.json"))
    assert dl.main(["--names", B1, "--out", str(tmp_path), "--include-zip"]) == 0


# ---- upload --------------------------------------------------------------------

class FakeApi:
    private = True
    missing = False

    def __init__(self):
        self.uploads = []
        FakeApi.last = self

    def repo_info(self, repo_id, repo_type):
        if FakeApi.missing:
            raise RuntimeError("404 Repository Not Found")
        return types.SimpleNamespace(id=repo_id, private=FakeApi.private)

    def upload_folder(self, **kw):
        self.uploads.append(kw)


@pytest.fixture
def local_demos(tmp_path):
    for batch, name in (("batch1", B1), ("batch2", B2)):
        d = tmp_path / "Roco" / batch / name
        d.mkdir(parents=True)
        (d / "galbot_success.hdf5").write_bytes(b"h5")
        (d / "running_args.json").write_text("{}")
    (tmp_path / "Roco" / "batch2" / B2 / "galbot.zip").write_bytes(b"zip")
    return tmp_path


@pytest.fixture
def api(monkeypatch):
    FakeApi.private, FakeApi.missing = True, False
    fake_hub(monkeypatch, HfApi=FakeApi)
    return FakeApi


def test_find_local_demo_returns_batch_and_folder(local_demos):
    assert up.find_local(local_demos, B2) == ("batch2", local_demos / "Roco" / "batch2" / B2)
    assert up.find_local(local_demos, f"batch1/{B1}")[0] == "batch1"


def test_find_local_missing_demo_raises(local_demos):
    with pytest.raises(FileNotFoundError):
        up.find_local(local_demos, "ChamberServiceTask_0000")


def test_upload_keeps_roco_paths_and_uses_dataset_repo(local_demos, api):
    up.upload([B1, B2], local_demos)
    uploads = api.last.uploads
    assert [u["path_in_repo"] for u in uploads] == [f"Roco/batch1/{B1}", f"Roco/batch2/{B2}"]
    for u in uploads:
        assert u["repo_id"] == "doraemon-ecm27/ecm27-demos"
        assert u["repo_type"] == "dataset"
        assert sorted(u["allow_patterns"]) == ["galbot_success.hdf5", "running_args.json"]
    assert Path(uploads[1]["folder_path"]) == local_demos / "Roco" / "batch2" / B2


def test_upload_includes_zip_only_when_asked(local_demos, api):
    up.upload([B2], local_demos, include_zip=True)
    assert "galbot.zip" in api.last.uploads[0]["allow_patterns"]


def test_upload_refuses_public_repo(local_demos, api):
    api.private = False
    with pytest.raises(RuntimeError, match="public"):
        up.upload([B1], local_demos)
    assert api.last.uploads == []


def test_upload_reports_missing_repo_clearly(local_demos, api):
    api.missing = True
    with pytest.raises(RuntimeError, match="create it"):
        up.upload([B1], local_demos)


def test_upload_dry_run_touches_no_network(local_demos, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # any import would fail
    up.upload([B1], local_demos, dry_run=True)
    assert f"Roco/batch1/{B1}" in capsys.readouterr().out


def test_upload_checks_all_demos_exist_before_uploading_any(local_demos, api):
    with pytest.raises(FileNotFoundError):
        up.upload([B1, "ChamberServiceTask_0000"], local_demos)
    assert api.last.uploads == []


def test_upload_refuses_demo_folder_without_hdf5(local_demos, api):
    (local_demos / "Roco" / "batch1" / B1 / "galbot_success.hdf5").unlink()
    with pytest.raises(FileNotFoundError, match="galbot_success.hdf5"):
        up.upload([B1, B2], local_demos)
    assert api.last.uploads == []
