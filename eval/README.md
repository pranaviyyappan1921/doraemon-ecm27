# Running the official evaluator on a rented GPU pod

For Arvind. Everything below is scripted and safe to re-run.

**Pod:** Ubuntu 24.04, NVIDIA RTX 4090, persistent volume at `/workspace`, SSH access. The
container must expose the NVIDIA **graphics** driver, not only CUDA. On most providers that means
`NVIDIA_DRIVER_CAPABILITIES=all`. Without it the render check fails.

Rule of thumb: run step 2 within the first minutes. If it fails, terminate the pod at once and
rent another host, before paying for a long install.

## 1. Connect and get our repo

Run everything inside `tmux`, so a dropped SSH connection does not kill a long install or episode.

```bash
tmux new -s ecm
```

Re-attach later with `tmux attach -t ecm`.

Clone the repo with your GitHub access (it is private), for example with a personal access token:

```bash
git clone https://github.com/antonyjasfer/doraemon-ecm27.git /workspace/doraemon-ecm27
```

```bash
cd /workspace/doraemon-ecm27
```

## 2. Render check (about 1 minute)

```bash
bash eval/pod_setup.sh --render-check-only
```

Expected output, ending with `RENDER CHECK PASSED`:

```
==== a. Render check ====
OK NVIDIA driver 580.xx (>= 580)
NVIDIA GeForce RTX 4090, 24564 MiB
        deviceName         = NVIDIA GeForce RTX 4090
        driverName         = NVIDIA
RENDER CHECK PASSED
```

**Exit code 2 / `FAIL (render check)`:** driver older than 580, no NVIDIA Vulkan device (only
`llvmpipe`), or `vulkaninfo` failing. **Terminate this pod and rent another host.** Everything
is also logged to `/workspace/setup.log`.

## 3. Full setup (long: downloads Isaac Sim, PyTorch and Isaac Lab)

Isaac Sim needs its NVIDIA EULA accepted. **Read it yourself**; the script will not accept it
for you. Then:

```bash
OMNI_KIT_ACCEPT_EULA=YES bash eval/pod_setup.sh
```

The script runs these steps in order:
1. the render check again;
2. installs the system packages from the official README (plus `tmux` and `python3.12-venv`);
3. clones or updates the official repo at `/workspace/ecm2027_sim_track`, runs `git lfs pull`, prints the commit, and fails if it is older than `17159e5`;
4. creates the Python 3.12 venv and runs the official `scripts/install_env.sh`, `pip install -r requirements/policy-grpc.txt` and `python scripts/check_environment.py`;
5. writes `/workspace/configs/chamber_server_cpu.json`.

Expected end: `OK ...` lines from `check_environment.py`, then `SETUP COMPLETE`.

Re-running skips the slow install when the official commit has not changed (`REINSTALL=1` forces it).

## 4. First episode (official example client)

The first server start can take many minutes, because Isaac Sim compiles its shaders.
`EPISODE_MINUTES` cuts each episode short with the evaluator's own wall-clock limit;
without it, an episode runs up to 900 s of simulated time (45,000 steps).

```bash
OMNI_KIT_ACCEPT_EULA=YES EPISODE_MINUTES=3 bash eval/run_batch.sh 1 example
```

Expected:

```
Starting server (device cpu, port 50000); log: /workspace/eval_result/<time>_batch1_cpu/server.log
Server listening after ...s. Starting policy; log: .../policy.log
1/1 episodes finished.
stopping policy ... / stopping server ...
RECORDS: /workspace/eval_result/<time>_batch1_cpu
  .../env_0000/episode_000000  end_reason=wall_clock_timeout process_score=...
  .../env_0000/episode_000001  end_reason=service_shutdown process_score=0  (interrupted at stop; ignore)
```

The second line is normal. The evaluator had already started the next episode when the batch
stopped, and it records that one as `service_shutdown`. Count only the first N.

Each episode folder holds `score.json`, `manifest.json`, `events.jsonl` and one MP4 per camera.
This is the "done" check for rent day: one recorded episode.

## 5. Sponge sanity check (CPU vs GPU physics)

Run one short episode with physics on the CPU (the official default) and one on the GPU, using
the `stub` policy. It holds both arms at the demos' start pose, keeps the grippers open and
sends zero wheel commands, so **nothing should move except the robot settling**.

```bash
OMNI_KIT_ACCEPT_EULA=YES DEVICE=cpu EPISODE_MINUTES=2 bash eval/run_batch.sh 1 stub
```

```bash
OMNI_KIT_ACCEPT_EULA=YES DEVICE=cuda:0 EPISODE_MINUTES=2 bash eval/run_batch.sh 1 stub
```

Copy the head-camera videos to your laptop and watch them:

```bash
scp -r root@<pod-ip>:/workspace/eval_result ./eval_result_pod
```

Open `env_0000/episode_000000/first_person_camera_rgb.mp4` from each run.
- **Pass:** the sponge stays still on the table in both videos.
- **Fail:** in either run the sponge slides, jitters, sinks into the table or flies off.

Note which device failed in `SESSION.md`, and post it with question 4 in `docs/DISCORD_QUESTIONS.md` (physics on CPU or GPU).

## 6. Our ACT baseline as a policy

**Without Docker** (most pods cannot run Docker inside a container), use a separate venv so
LeRobot does not touch the simulator's packages:

```bash
python3.12 -m venv /workspace/policy-venv && /workspace/policy-venv/bin/pip install -e "/workspace/doraemon-ecm27[act]" grpcio==1.85.3 protobuf==7.36.2
```

```bash
/workspace/policy-venv/bin/hf download rocochallenge2025/ecm27_sim_track --include "checkpoint-40000/pretrained_model/*" --local-dir /workspace/doraemon-ecm27/checkpoints/act_baseline
```

```bash
OMNI_KIT_ACCEPT_EULA=YES EPISODE_MINUTES=10 bash eval/run_batch.sh 1 "DORAEMON_ACT_CHECKPOINT=/workspace/doraemon-ecm27/checkpoints/act_baseline/checkpoint-40000/pretrained_model PYTHONPATH=/workspace/doraemon-ecm27:/workspace/ecm2027_sim_track /workspace/policy-venv/bin/python -u /workspace/doraemon-ecm27/docker/policy_client.py"
```

**Docker image** (for submission; build on a machine with Docker, for example a laptop):

```bash
bash docker/build_baseline.sh --save doraemon-act-baseline.tar
```

```bash
OMNI_KIT_ACCEPT_EULA=YES bash eval/run_batch.sh 1 "docker run --rm --init --network host -e ECM27_EVAL_ENDPOINT doraemon-act-baseline:latest"
```

The image starts with no arguments and reads `ECM27_EVAL_ENDPOINT`, as the official README requires.

## 7. Stop the pod without losing `/workspace`

1. Wait for `run_batch.sh` to print `RECORDS:`. It stops the server itself. If something still
   runs, press Ctrl+C in its tmux window; the server finishes its videos before exiting.
2. Copy the results off the pod (step 5's `scp`). `/workspace` survives a stop, but not a terminate.
3. In the provider's dashboard, press **Stop**, not Terminate or Delete. Only the persistent volume
   at `/workspace` survives a stop; everything else on the container disk is lost. A stopped pod
   still bills for its volume storage.
4. **Restarting later:**
   - run `bash eval/pod_setup.sh --render-check-only`, since the new host may differ;
   - then run `OMNI_KIT_ACCEPT_EULA=YES bash eval/pod_setup.sh`, which re-installs only the system packages (the venv and the pip cache live on `/workspace`).
   - The first server start after a restart is slow again: Isaac Sim keeps its shader cache in `$HOME`, not on `/workspace`.

**Network note:** the evaluator listens on `0.0.0.0:50000`, as the official README does, and the
port has no authentication. Do not expose it in the provider's port settings; `run_batch.sh` and
`docker --network host` connect through `127.0.0.1`.

## Troubleshooting

- `server did not open port 50000`: read `server.log` in the record folder. A slow first start
  needs a longer `SERVER_START_TIMEOUT_S` (default 1800 s).
- Port already in use: a server from an earlier run is still alive. Stop it with
  `pkill -f env_server` and run again.
- `FAIL: official repo commit ... is older than 17159e5`: set `SIM_REF=main` (the default) or a newer commit.

## Where these scripts differ from the official README

- **Clone URL:** the README says `git clone https://github.com/LightwheelAI/RoCo-SG27-x-Lightwheel.git`.
  That repo is not publicly readable (it asks for credentials). We use the public
  `rocochallenge/ecm2027_sim_track`, which is the repo the README lives in (override with `SIM_REPO_URL`).
- **Extra packages:** `tmux`, `python3.12` and `python3.12-venv` (needed for `python3.12 -m venv` on Ubuntu 24.04).
  The README runs `apt-get` with `sudo`; the scripts use sudo only when not root.
- **Driver 580+ and the Vulkan check** are our requirements. The README only says "a compatible driver".
- **Config:** the README says to edit the example config. We write a copy to `/workspace/configs/`
  with the absolute scene path and keep `"device": "cpu"`, so the official repo stays unmodified.
- **Headless:** the README says to run under `xvfb-run -a`. We add a 24-bit virtual screen
  (`-s "-screen 0 1280x1024x24"`) because the 8-bit default can break GL/Vulkan.
- **Short episodes** use the official `--eval_wall_timeout_minutes` (default 300 min). Such episodes end with
  `end_reason: wall_clock_timeout` and are recorded like any other episode.
- **EULA:** the official installer does not accept licences; our scripts require `OMNI_KIT_ACCEPT_EULA=YES`
  from a person who has read it.
