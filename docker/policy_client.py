"""Policy container entrypoint: gRPC client for the ECM 2027 evaluator.

Starts with no arguments (as the official README requires) and connects to the address in
ECM27_EVAL_ENDPOINT ("host:port"). Mirrors the official examples/policy_docker/example_policy.py
loop: GetObservation, then Step with one action per environment, resetting a policy whenever
its environment reports terminated/truncated, and re-reading the observation after a
FAILED_PRECONDITION (wall-clock timeout reset).

Policy: DORAEMON_POLICY=act (default) -> policy.act_baseline.ActBaseline from
DORAEMON_ACT_CHECKPOINT (default /app/checkpoint); DORAEMON_POLICY=stub -> policy.stub_policy
(fixed valid action, for pipeline tests). Each environment gets its own policy instance so
per-episode state (ACT temporal ensembling) never mixes between environments. Every action is
the legacy 20-value format, checked by validate_action() before sending.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

# Evaluator observation fields (official README / example_policy.py), little-endian.
FIELD_SHAPES = {
    "first_person_camera_rgb": (np.uint8, (480, 640, 3)),
    "left_hand_camera_rgb": (np.uint8, (224, 224, 3)),
    "right_hand_camera_rgb": (np.uint8, (224, 224, 3)),
    "actions": (np.dtype("<f4"), (19,)),
    "joint_pos": (np.dtype("<f4"), (77,)),
    "joint_vel": (np.dtype("<f4"), (77,)),
    "eef_pos": (np.dtype("<f4"), (2, 3)),
    "eef_quat": (np.dtype("<f4"), (2, 4)),
    "gripper_pos": (np.dtype("<f4"), (2,)),
}
RPC_TIMEOUT_S = 300 * 60  # the evaluator's per-episode wall-clock limit
MAX_MESSAGE_BYTES = 64 * 1024 * 1024
DEFAULT_CHECKPOINT = Path("/app/checkpoint")


def decode(observation) -> dict:
    return {name: np.frombuffer(getattr(observation, name), dtype=dtype).reshape(shape).copy()
            for name, (dtype, shape) in FIELD_SHAPES.items()}


def make_policy():
    kind = os.environ.get("DORAEMON_POLICY", "act").strip().lower()
    if kind == "stub":
        from policy.stub_policy import StubPolicy

        return StubPolicy()
    if kind == "act":
        from policy.act_baseline import ActBaseline

        ckpt = Path(os.environ.get("DORAEMON_ACT_CHECKPOINT", DEFAULT_CHECKPOINT))
        return ActBaseline().load(ckpt, device=os.environ.get("DORAEMON_DEVICE", "auto"))
    raise ValueError(f"DORAEMON_POLICY must be 'act' or 'stub', got {kind!r}")


def main() -> int:
    endpoint = os.environ.get("ECM27_EVAL_ENDPOINT")
    if not endpoint:
        print("error: ECM27_EVAL_ENDPOINT is not set (expected host:port of the evaluator)", file=sys.stderr)
        return 2

    import grpc

    from policy.adapter import validate_action
    from robofinals.distributed import policy_v1_pb2 as pb
    from robofinals.distributed.grpc_policy import PolicyClient

    policies = []  # one per environment, created lazily
    print(f"connecting to {endpoint} (policy={os.environ.get('DORAEMON_POLICY', 'act')})", flush=True)
    channel = grpc.insecure_channel(endpoint, options=[("grpc.max_receive_message_length", MAX_MESSAGE_BYTES)])
    grpc.channel_ready_future(channel).result(timeout=RPC_TIMEOUT_S)
    client = PolicyClient(channel)
    transition = client.get_observation(pb.Empty(), timeout=RPC_TIMEOUT_S)
    while True:
        while len(policies) < len(transition.observations):
            policies.append(make_policy())
            print(f"policy {len(policies) - 1} loaded on {policies[-1].device}", flush=True)
        for i, (terminated, truncated) in enumerate(zip(transition.terminated, transition.truncated)):
            if terminated or truncated:
                policies[i].reset()
        rows = []
        for policy, obs in zip(policies, transition.observations):
            action = policy.predict(decode(obs))
            validate_action(action)
            rows.append(pb.Action(values=action.tolist()))
        try:
            transition = client.step(pb.ActionBatch(actions=rows), timeout=RPC_TIMEOUT_S)
        except grpc.RpcError as error:
            if error.code() != grpc.StatusCode.FAILED_PRECONDITION:
                raise
            transition = client.get_observation(pb.Empty(), timeout=RPC_TIMEOUT_S)


if __name__ == "__main__":
    sys.exit(main())
