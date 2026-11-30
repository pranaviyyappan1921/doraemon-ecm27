"""The organisers' ACT baseline as a single-environment policy.

    from policy.act_baseline import ActBaseline
    policy = ActBaseline().load()          # default checkpoint path, GPU if available
    policy.reset()                         # at every episode start
    action = policy.predict(observation)   # evaluator observation dict -> (20,) float32

Checkpoint: rocochallenge2025/ecm27_sim_track, checkpoint-40000/pretrained_model (LeRobot 0.6.1,
PyTorch 2.11). Inputs: three RGB cameras at 3x224x224 and observation.state = joint_pos (77,
relative to the default joint positions, exactly like the evaluator's joint_pos). Output: the
legacy 20-value action (16 arm/gripper values + 4 wheel values). Send all 20 values; never cut
it to 19. Details and evidence: policy/README_act_baseline.md.

Needs the optional extra: pip install -e ".[act]".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from policy.adapter import validate_action

DEFAULT_CHECKPOINT = Path("checkpoints/act_baseline/checkpoint-40000/pretrained_model")
CAMERAS = ("first_person_camera_rgb", "left_hand_camera_rgb", "right_hand_camera_rgb")
STATE_FIELD = "joint_pos"
STATE_KEY = "observation.state"
ACTION_DIM = 20


def _image_key(camera: str) -> str:
    return f"observation.images.{camera}"


def resize_area(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Squash the full frame to (h, w) like the official export helper
    (robofinals/utils/viewport_capture._resize_rgb_hwc: cv2 INTER_AREA, PIL bilinear fallback)."""
    h, w = hw
    if img.shape[:2] == (h, w):
        return img
    try:
        import cv2

        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    except ImportError:
        from PIL import Image

        return np.asarray(Image.fromarray(img).resize((w, h), Image.Resampling.BILINEAR))


class ActBaseline:
    """ACT baseline with the checkpoint's own pre/post-processors and per-episode state."""

    def __init__(self):
        self.policy = None
        self.device = None
        self._pre = self._post = None
        self._image_hw: dict[str, tuple[int, int]] = {}
        self._state_dim = None

    def load(self, path=DEFAULT_CHECKPOINT, device: str = "auto") -> "ActBaseline":
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.act.modeling_act import ACTPolicy

        path = Path(path)
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"no ACT checkpoint at {path} (see policy/README_act_baseline.md)")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        config = PreTrainedConfig.from_pretrained(str(path))
        config.device = device  # the checkpoint was saved with device="cuda"
        self.policy = ACTPolicy.from_pretrained(str(path), config=config).to(device).eval()
        self._pre, self._post = make_pre_post_processors(
            self.policy.config, pretrained_path=str(path),
            preprocessor_overrides={"device_processor": {"device": device}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        self.device = device

        features = self.policy.config.input_features
        self._image_hw = {cam: tuple(features[_image_key(cam)].shape[1:]) for cam in CAMERAS}
        self._state_dim = features[STATE_KEY].shape[0]
        out_dim = self.policy.config.output_features["action"].shape[0]
        if out_dim != ACTION_DIM:
            raise ValueError(f"checkpoint outputs {out_dim} values, expected {ACTION_DIM}")
        self.reset()
        return self

    def reset(self) -> None:
        """Start a new episode: clears the temporal-ensemble buffer (or action queue)."""
        self._require_loaded()
        self.policy.reset()

    @property
    def pending_actions(self) -> int:
        """Actions buffered for future steps (temporal-ensemble buffer or action queue)."""
        self._require_loaded()
        ensembler = getattr(self.policy, "temporal_ensembler", None)
        if ensembler is not None:
            buf = ensembler.ensembled_actions
            return 0 if buf is None else int(buf.shape[1])
        return len(getattr(self.policy, "_action_queue", ()))

    def predict(self, obs: dict) -> np.ndarray:
        """Evaluator observation for one environment -> validated (20,) float32 action."""
        import torch

        self._require_loaded()
        batch = self._to_model_inputs(obs)
        # no_grad, not inference_mode: the ensemble buffer created here must stay a normal tensor.
        with torch.no_grad():
            action = self._post(self.policy.select_action(self._pre(batch)))
        out = np.asarray(action.detach().cpu(), dtype=np.float32).reshape(-1)
        validate_action(out)  # raises ValueError for anything the simulator would reject
        return out

    # ---- internals ---------------------------------------------------------------

    def _require_loaded(self):
        if self.policy is None:
            raise RuntimeError("call load() first")

    def _to_model_inputs(self, obs: dict) -> dict:
        import torch

        batch = {}
        for cam in CAMERAS:
            img = self._field(obs, cam)
            if img.ndim != 3 or img.shape[2] != 3:
                raise ValueError(f"{cam} must be HxWx3 RGB, got shape {img.shape}")
            if img.dtype != np.uint8:  # a float [0,1] or int16 image would be silently corrupted
                raise ValueError(f"{cam} must be uint8 (evaluator format), got {img.dtype}")
            img = resize_area(np.array(img, copy=True, order="C"), self._image_hw[cam])
            # uint8 HWC -> float CHW in [0, 1]; the preprocessor then applies ImageNet mean/std.
            batch[_image_key(cam)] = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
        state = np.asarray(self._field(obs, STATE_FIELD), dtype=np.float32)
        if state.shape != (self._state_dim,):
            raise ValueError(f"{STATE_FIELD} must have shape ({self._state_dim},), got {state.shape}")
        batch[STATE_KEY] = torch.from_numpy(state.copy())
        return batch

    @staticmethod
    def _field(obs: dict, name: str) -> np.ndarray:
        if name not in obs:
            raise ValueError(f"observation is missing '{name}'")
        return np.asarray(obs[name])
