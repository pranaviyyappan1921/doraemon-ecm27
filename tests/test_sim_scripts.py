"""Tests for the pod scripts in eval/, the stub policy and the Docker policy client.

Nothing here needs a GPU, Isaac Sim or network: the render check runs against fake
nvidia-smi / vulkaninfo / apt-get programs placed first on PATH.
"""

import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from eval.make_server_config import build_config, main as make_config_main
from policy.adapter import validate_action
from policy.stub_policy import StubPolicy

REPO = Path(__file__).resolve().parents[1]
SCENE_REL = "robofinals/data/assets/Scene/scene04_1.usd"
needs_bash = pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs bash")


# ---- server config ------------------------------------------------------------------

@pytest.fixture
def sim_dir(tmp_path):
    sim = tmp_path / "ecm2027_sim_track"
    (sim / "configs" / "evaluation").mkdir(parents=True)
    (sim / "configs" / "evaluation" / "chamber_server.example.json").write_text(json.dumps({
        "task": "ChamberServiceTask", "robot": "Galbot-Mobile",
        "layout": "/home/pine/ecm27/ecm2027_sim_track/" + SCENE_REL,
        "device": "cpu", "num_envs": 1, "seed": 42,
        "replay_cfgs": {"add_camera_to_observation": True},
    }))
    scene = sim / SCENE_REL
    scene.parent.mkdir(parents=True)
    scene.write_bytes(b"#usda 1.0\n" + b"x" * 4096)  # a real (non-LFS-pointer) scene file
    return sim


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_config_has_absolute_layout_and_requested_device(sim_dir, device):
    cfg = build_config(sim_dir, device=device)
    assert Path(cfg["layout"]).is_absolute()
    assert Path(cfg["layout"]) == (sim_dir / SCENE_REL).resolve()
    assert cfg["device"] == device


def test_config_keeps_every_other_key_from_the_example(sim_dir):
    cfg = build_config(sim_dir)
    assert cfg["device"] == "cpu"  # official default
    assert (cfg["task"], cfg["num_envs"], cfg["seed"]) == ("ChamberServiceTask", 1, 42)
    assert cfg["replay_cfgs"] == {"add_camera_to_observation": True}


def test_relative_sim_dir_still_gives_an_absolute_layout(sim_dir, monkeypatch):
    monkeypatch.chdir(sim_dir.parent)
    assert Path(build_config(Path(sim_dir.name))["layout"]).is_absolute()


@pytest.mark.parametrize("device", ["gpu", "cuda0", "CUDA:0", ""])
def test_invalid_device_is_rejected(sim_dir, device):
    with pytest.raises(ValueError, match="device"):
        build_config(sim_dir, device=device)


def test_missing_scene_is_rejected(sim_dir):
    (sim_dir / SCENE_REL).unlink()
    with pytest.raises(FileNotFoundError, match="scene"):
        build_config(sim_dir)


def test_git_lfs_pointer_scene_is_rejected(sim_dir):
    (sim_dir / SCENE_REL).write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1\n")
    with pytest.raises(ValueError, match="git lfs pull"):
        build_config(sim_dir)


def test_cli_writes_the_config_file(sim_dir, tmp_path):
    out = tmp_path / "out" / "server_cuda0.json"
    assert make_config_main(["--sim-dir", str(sim_dir), "--device", "cuda:0", "--out", str(out)]) == 0
    cfg = json.loads(out.read_text())
    assert cfg["device"] == "cuda:0" and Path(cfg["layout"]).is_absolute()


# ---- render check (pod_setup.sh --render-check-only) ----------------------------------

def _fake_bin(tmp_path, driver, vulkan_out, vulkan_rc=0, with_nvidia_smi=True):
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    scripts = {
        "apt-get": "exit 0",
        # Always take the non-root path (CI runners are not root), and record how sudo is called.
        "id": 'if [[ "$1" == "-u" ]]; then echo 1000; else command -p id "$@"; fi',
        "sudo": f'echo "$*" >> "{tmp_path}/sudo_calls"\n'
                'while [[ "${1:-}" == -* ]]; do shift; done\nexec "$@"',
        "vulkaninfo": f"cat <<'EOF'\n{vulkan_out}\nEOF\nexit {vulkan_rc}",
    }
    if with_nvidia_smi:
        scripts["nvidia-smi"] = f"echo '{driver}'"
    for name, body in scripts.items():
        p = bin_dir / name
        p.write_text("#!/usr/bin/env bash\n" + body + "\n")
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return bin_dir


def _render_check(tmp_path, bin_dir):
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "WORKSPACE": str(tmp_path / "ws")}
    return subprocess.run(["bash", str(REPO / "eval" / "pod_setup.sh"), "--render-check-only"],
                          env=env, capture_output=True, text=True, timeout=60)


NVIDIA_SUMMARY = "Devices:\n========\nGPU0:\n\tdeviceName = NVIDIA GeForce RTX 4090\n\tdriverName = NVIDIA"
LLVMPIPE_SUMMARY = "Devices:\n========\nGPU0:\n\tdeviceName = llvmpipe (LLVM 17.0.6, 256 bits)\n\tdriverName = llvmpipe"


@needs_bash
def test_render_check_passes_with_driver_580_and_nvidia_vulkan(tmp_path):
    r = _render_check(tmp_path, _fake_bin(tmp_path, "580.65.06", NVIDIA_SUMMARY))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "RENDER CHECK PASSED" in r.stdout
    assert "RENDER CHECK PASSED" in (tmp_path / "ws" / "setup.log").read_text()
    # Not root: apt-get must go through non-interactive sudo, so a password prompt cannot hang SSH.
    calls = (tmp_path / "sudo_calls").read_text().splitlines()
    assert calls and all(c.startswith("-n ") for c in calls), calls


@needs_bash
@pytest.mark.parametrize("case, kwargs, reason", [
    ("old driver", dict(driver="575.57.08", vulkan_out=NVIDIA_SUMMARY), "580"),
    ("no nvidia-smi", dict(driver="", vulkan_out=NVIDIA_SUMMARY, with_nvidia_smi=False), "nvidia-smi"),
    ("software vulkan only", dict(driver="580.65.06", vulkan_out=LLVMPIPE_SUMMARY), "NVIDIA"),
    ("vulkaninfo fails", dict(driver="580.65.06", vulkan_out="ERROR_INCOMPATIBLE_DRIVER", vulkan_rc=1), "vulkaninfo"),
])
def test_render_check_fails_with_exit_code_2(tmp_path, case, kwargs, reason):
    r = _render_check(tmp_path, _fake_bin(tmp_path, **kwargs))
    assert r.returncode == 2, f"{case}: {r.stdout}{r.stderr}"
    out = r.stdout + r.stderr
    assert "FAIL" in out and reason in out


# ---- shellcheck ---------------------------------------------------------------------

def test_shellcheck_all_scripts():
    sc = shutil.which("shellcheck") or shutil.which("shellcheck", path=str(Path(sys.executable).parent))
    if sc is None:
        pytest.skip("shellcheck not installed (apt-get install shellcheck, or pip install shellcheck-py)")
    scripts = sorted(str(p) for d in ("eval", "docker") for p in (REPO / d).glob("*.sh"))
    assert scripts, "no shell scripts found in eval/ or docker/"
    r = subprocess.run([sc, "--severity=style", *scripts], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


# ---- stub policy and Docker client ------------------------------------------------------

def test_stub_policy_returns_valid_20_value_action_with_zero_wheels():
    stub = StubPolicy()
    stub.reset()
    a = stub.predict({})
    assert a.shape == (20,) and a.dtype == np.float32
    assert validate_action(a) is None
    np.testing.assert_array_equal(a[16:20], 0.0)
    assert a[14] > 0 and a[15] > 0  # grippers open


def _load_client():
    spec = importlib.util.spec_from_file_location("policy_client", REPO / "docker" / "policy_client.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_client_decodes_observation_fields_to_evaluator_shapes():
    client = _load_client()
    raw = {name: np.zeros(shape, dtype).tobytes() for name, (dtype, shape) in client.FIELD_SHAPES.items()}
    obs = client.decode(types.SimpleNamespace(**raw))
    assert obs["first_person_camera_rgb"].shape == (480, 640, 3)
    assert obs["joint_pos"].shape == (77,) and obs["joint_pos"].dtype == np.float32
    assert obs["eef_quat"].shape == (2, 4)


def test_client_policy_selection(monkeypatch):
    client = _load_client()
    monkeypatch.setenv("DORAEMON_POLICY", "stub")
    assert isinstance(client.make_policy(), StubPolicy)
    monkeypatch.setenv("DORAEMON_POLICY", "nonsense")
    with pytest.raises(ValueError, match="DORAEMON_POLICY"):
        client.make_policy()


def test_client_requires_the_endpoint_variable(monkeypatch, capsys):
    client = _load_client()
    monkeypatch.delenv("ECM27_EVAL_ENDPOINT", raising=False)
    assert client.main() == 2
    assert "ECM27_EVAL_ENDPOINT" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX paths")
def test_client_module_imports_without_the_official_repo():
    # The Docker client must be importable for tests; robofinals is only needed inside main().
    client = _load_client()
    assert hasattr(client, "main")


# ---- run_batch.sh against a fake evaluator ------------------------------------------------

FAKE_SERVER = r'''
import json, os, socket, sys, time
from pathlib import Path
args = sys.argv[1:]
rec = Path(args[args.index("--record-dir") + 1]); port = int(args[args.index("--port") + 1])
rec.mkdir(parents=True, exist_ok=True)
(rec / "fake_server.pid").write_text(str(os.getpid()))
if os.environ.get("FAKE_SERVER_CRASH"):
    print("fake server crashing", flush=True); sys.exit(3)
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("127.0.0.1", port)); s.listen()
print("fake server listening", flush=True)
import signal
def _stop(*_):
    d = rec / "20261126T000000Z_abc" / "env_0000" / "episode_999999"
    d.mkdir(parents=True, exist_ok=True)
    (d / "score.json").write_text(json.dumps({"process_score": 0, "end_reason": "service_shutdown"}))
    sys.exit(0)
signal.signal(signal.SIGINT, _stop); signal.signal(signal.SIGTERM, _stop)
for k in range(100):
    time.sleep(0.3)
    d = rec / "20261126T000000Z_abc" / "env_0000" / f"episode_{k:06d}"
    d.mkdir(parents=True)
    (d / "score.json").write_text(json.dumps({"end_reason": "wall_clock_timeout", "process_score": 0}))
'''


def _run_batch(tmp_path, n, policy_cmd, crash=False):
    server = tmp_path / "fake_server.sh"
    (tmp_path / "fake_server.py").write_text(FAKE_SERVER)
    server.write_text(f'#!/usr/bin/env bash\nexec "{sys.executable}" "{tmp_path / "fake_server.py"}" "$@"\n')
    server.chmod(0o755)
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "WORKSPACE": str(tmp_path / "ws"), "RUN_SERVER": str(server), "PORT": str(port),
           "POLL_S": "0.2", "STOP_GRACE_S": "3", "SERVER_START_TIMEOUT_S": "30"}
    if crash:
        env["FAKE_SERVER_CRASH"] = "1"
    r = subprocess.run(["bash", str(REPO / "eval" / "run_batch.sh"), str(n), policy_cmd],
                       env=env, capture_output=True, text=True, timeout=120)
    return r, sorted((tmp_path / "ws" / "eval_result").glob("*"))


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return Path(f"/proc/{pid}").exists() and "zombie" not in Path(f"/proc/{pid}/status").read_text().lower()


@needs_bash
def test_run_batch_stops_after_n_episodes_and_kills_everything(tmp_path):
    r, recs = _run_batch(tmp_path, 2, "echo policy started with $ECM27_EVAL_ENDPOINT; sleep 300")
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(recs) == 1
    rec = recs[0]
    assert f"RECORDS: {rec}" in r.stdout
    assert "policy started with 127.0.0.1:" in (rec / "policy.log").read_text()
    assert len(list(rec.rglob("score.json"))) >= 2
    assert not _alive(int((rec / "fake_server.pid").read_text()))
    assert "end_reason=wall_clock_timeout" in r.stdout
    assert "interrupted at stop" in r.stdout and "service_shutdown" in r.stdout


@needs_bash
def test_run_batch_refuses_a_port_already_in_use(tmp_path):
    import socket
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0)); busy.listen()
        port = busy.getsockname()[1]
        env = {**os.environ, "WORKSPACE": str(tmp_path / "ws"), "PORT": str(port),
               "RUN_SERVER": "/bin/false", "POLL_S": "0.2"}
        r = subprocess.run(["bash", str(REPO / "eval" / "run_batch.sh"), "1", "sleep 300"],
                           env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1
    assert "already in use" in r.stdout + r.stderr


@needs_bash
def test_run_batch_fails_when_the_server_dies(tmp_path):
    r, _ = _run_batch(tmp_path, 1, "sleep 300", crash=True)
    assert r.returncode == 1
    assert "server exited" in r.stdout + r.stderr


@needs_bash
@pytest.mark.parametrize("n", ["0", "-1", "two"])
def test_run_batch_rejects_a_bad_episode_count(tmp_path, n):
    r = subprocess.run(["bash", str(REPO / "eval" / "run_batch.sh"), n, "true"],
                       env={**os.environ, "WORKSPACE": str(tmp_path)}, capture_output=True, text=True)
    assert r.returncode == 1 and "N must be" in r.stderr


# ---- docker/build_baseline.sh --stage-only ---------------------------------------------

OFFICIAL_CLIENT_FILES = ["robofinals/__init__.py", "robofinals/distributed/chamber_schema.py",
                         "robofinals/distributed/grpc_policy.py", "robofinals/distributed/policy_v1_pb2.py"]


def _stage(tmp_path, with_checkpoint=True):
    sim = tmp_path / "sim"
    for rel in OFFICIAL_CLIENT_FILES + ["robofinals/data/huge.bin", ".venv/lib/x.py"]:
        (sim / rel).parent.mkdir(parents=True, exist_ok=True)
        (sim / rel).write_text("# official\n")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    if with_checkpoint:
        for f in ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
            (ckpt / f).write_text("{}")
    stage = tmp_path / "stage"
    r = subprocess.run(["bash", str(REPO / "docker" / "build_baseline.sh"), "--sim-dir", str(sim),
                        "--checkpoint", str(ckpt), "--stage-only", str(stage)],
                       capture_output=True, text=True, timeout=60)
    return r, stage


@needs_bash
def test_build_context_contains_only_what_the_image_needs(tmp_path):
    r, stage = _stage(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    files = {p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()}
    expected = set(OFFICIAL_CLIENT_FILES) | {
        "Dockerfile", "policy_client.py", "checkpoint/config.json", "checkpoint/model.safetensors",
        "checkpoint/policy_preprocessor.json", "policy/__init__.py", "policy/adapter.py",
        "policy/act_baseline.py", "policy/stub_policy.py"}
    assert expected <= files
    assert not any(f.startswith((".venv", "robofinals/data", "data_raw")) for f in files)


@needs_bash
def test_build_refuses_a_missing_checkpoint(tmp_path):
    r, _ = _stage(tmp_path, with_checkpoint=False)
    assert r.returncode == 1 and "model.safetensors" in r.stdout + r.stderr


# ---- docker/policy_client.py end to end against a fake gRPC evaluator ---------------------

def _official_repo():
    for cand in (os.environ.get("DORAEMON_SIM_DIR"), REPO.parent / "ecm2027_sim_track"):
        if cand and (Path(cand) / "robofinals" / "distributed" / "policy_v1_pb2.py").is_file():
            return Path(cand)
    return None


def test_client_streams_validated_20_value_actions_and_recovers_from_wall_timeout(tmp_path):
    grpc = pytest.importorskip("grpc")
    sim = _official_repo()
    if sim is None:
        pytest.skip("official repo not found (set DORAEMON_SIM_DIR)")
    import threading
    from concurrent import futures

    sys.path.insert(0, str(sim))
    try:
        from robofinals.distributed import policy_v1_pb2 as pb
    finally:
        sys.path.remove(str(sim))
    client_mod = _load_client()
    obs = pb.Observation(**{name: np.zeros(shape, dtype).tobytes()
                            for name, (dtype, shape) in client_mod.FIELD_SHAPES.items()})
    calls = {"get": 0, "step": 0, "actions": []}
    done = threading.Event()

    def get_observation(request, context):
        calls["get"] += 1
        return pb.Transition(observations=[obs], terminated=[False], truncated=[False])

    def step(request, context):
        calls["step"] += 1
        calls["actions"].append([list(a.values) for a in request.actions])
        if calls["step"] == 3:  # like the evaluator after a wall-clock timeout reset
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "episode timed out; call GetObservation")
        if calls["step"] >= 6:
            done.set()
        return pb.Transition(observations=[obs], terminated=[calls["step"] == 4], truncated=[False])

    handlers = {
        "GetObservation": grpc.unary_unary_rpc_method_handler(
            get_observation, request_deserializer=pb.Empty.FromString,
            response_serializer=pb.Transition.SerializeToString),
        "Step": grpc.unary_unary_rpc_method_handler(
            step, request_deserializer=pb.ActionBatch.FromString,
            response_serializer=pb.Transition.SerializeToString),
    }
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler("ecm27.policy.v1.Policy", handlers),))
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    env = {**os.environ, "ECM27_EVAL_ENDPOINT": f"127.0.0.1:{port}", "DORAEMON_POLICY": "stub",
           "PYTHONPATH": os.pathsep.join([str(REPO), str(sim)])}
    proc = subprocess.Popen([sys.executable, str(REPO / "docker" / "policy_client.py")], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        assert done.wait(60), f"client did not keep stepping; output:\n{proc.stdout.read() if proc.poll() is not None else ''}"
    finally:
        proc.kill()
        out = proc.communicate()[0]
        server.stop(0)
    expected = StubPolicy().predict({}).tolist()
    assert calls["get"] == 2, out  # initial + after FAILED_PRECONDITION
    for batch in calls["actions"]:
        assert len(batch) == 1 and len(batch[0]) == 20
        np.testing.assert_allclose(batch[0], expected, rtol=0, atol=1e-6)
    assert "policy=stub" in out
