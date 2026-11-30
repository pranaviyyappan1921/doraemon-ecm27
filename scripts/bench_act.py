"""Time ActBaseline.predict() on CPU, and on GPU if one is present.

Usage (repo root, after `pip install -e ".[act]"` and downloading the checkpoint):
    python scripts/bench_act.py                 # 50 timed calls per device
    python scripts/bench_act.py --n 200 --checkpoint path/to/pretrained_model

Budget: the evaluator allows 300 min wall-clock per episode for up to 45,000 control steps
(900 s / 0.02 s), i.e. ~0.4 s per step for policy + simulator together. If CPU p95 exceeds
150 ms, the policy Docker image must request a GPU.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from policy.act_baseline import DEFAULT_CHECKPOINT, ActBaseline  # noqa: E402

CPU_P95_LIMIT_MS = 150.0
STEP_BUDGET_MS = 300 * 60 * 1000 / 45_000  # 400 ms for policy + simulator


def synthetic_obs(rng) -> dict:
    return {
        "first_person_camera_rgb": rng.integers(0, 256, (480, 640, 3), dtype=np.uint8),
        "left_hand_camera_rgb": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "right_hand_camera_rgb": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "joint_pos": rng.normal(0, 0.05, 77).astype(np.float32),
    }


def bench(device: str, checkpoint: Path, n: int, warmup: int) -> dict:
    policy = ActBaseline().load(checkpoint, device=device)
    rng = np.random.default_rng(0)
    pool = [synthetic_obs(rng) for _ in range(10)]
    for i in range(warmup):
        policy.predict(pool[i % len(pool)])
    policy.reset()  # time a fresh episode, as the evaluator runs it
    ms = []
    for i in range(n):
        t0 = time.perf_counter()
        policy.predict(pool[i % len(pool)])  # returns a CPU numpy array, so GPU work is finished
        ms.append((time.perf_counter() - t0) * 1000)
    ms = np.array(ms)
    return {"device": policy.device, "n": n, "mean": ms.mean(), "p95": np.percentile(ms, 95),
            "min": ms.min(), "max": ms.max()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark ActBaseline.predict().")
    parser.add_argument("--checkpoint", type=Path, default=REPO / DEFAULT_CHECKPOINT)
    parser.add_argument("--n", type=int, default=50, help="timed predict() calls per device")
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args(argv)

    import torch

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    print(f"torch {torch.__version__}, CPU threads {torch.get_num_threads()}, "
          f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    print(f"step budget (policy + simulator): {STEP_BUDGET_MS:.0f} ms; CPU p95 limit: {CPU_P95_LIMIT_MS:.0f} ms")
    results = [bench(d, args.checkpoint, args.n, args.warmup) for d in devices]
    print(f"{'device':8} {'calls':>5} {'mean ms':>8} {'p95 ms':>8} {'min ms':>8} {'max ms':>8}")
    for r in results:
        print(f"{r['device']:8} {r['n']:5d} {r['mean']:8.1f} {r['p95']:8.1f} {r['min']:8.1f} {r['max']:8.1f}")
    cpu = results[0]
    if cpu["p95"] > CPU_P95_LIMIT_MS:
        print(f"FLAG: CPU p95 {cpu['p95']:.1f} ms > {CPU_P95_LIMIT_MS:.0f} ms -> the Docker image must request a GPU.")
    else:
        print(f"OK: CPU p95 {cpu['p95']:.1f} ms <= {CPU_P95_LIMIT_MS:.0f} ms.")
    if len(results) == 1:
        print("No GPU here: run this script on a machine with a GPU for GPU timings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
