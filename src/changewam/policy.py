"""LIBERO inference with the evaluation preprocessing used by the released model."""
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
import torch

PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


class Normalizer:
    def __init__(self, stats):
        if isinstance(stats, (str, Path)):
            stats = json.loads(Path(stats).read_text())
        self.params = {}
        for name in ("state", "action"):
            lo = torch.tensor(stats[name]["global_min"], dtype=torch.float32)
            hi = torch.tensor(stats[name]["global_max"], dtype=torch.float32)
            span = hi - lo
            ignored = span < 1e-4
            span[ignored] = 2.0
            scale = 2.0 / span
            offset = -1.0 - scale * lo
            offset[ignored] = -lo[ignored]
            self.params[name] = scale, offset

    def state(self, value):
        scale, offset = self.params["state"]
        return (torch.as_tensor(value, dtype=torch.float32) * scale + offset).clamp(-5, 5)

    def action(self, value):
        value = torch.as_tensor(value, dtype=torch.float32).cpu()
        scale, offset = self.params["action"]
        action = ((value - offset) / scale).numpy().copy()
        # Training uses 0=closed, 1=open. LIBERO expects -1=open, +1=closed.
        action[..., -1] = -(action[..., -1] * 2.0 - 1.0)
        return action


def observation_to_input(obs, normalizer, device, dtype=torch.bfloat16):
    cameras = []
    for key in ("agentview_image", "robot0_eye_in_hand_image"):
        image = np.asarray(obs[key])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"{key} must be a raw LIBERO uint8 HWC RGB image")
        image = Image.fromarray(np.ascontiguousarray(image[::-1, ::-1]))
        w, h = image.size
        factor = max(224 / w, 224 / h)
        image = image.resize((round(w * factor), round(h * factor)), Image.Resampling.BILINEAR)
        w, h = image.size
        left, top = max((w - 224) // 2, 0), max((h - 224) // 2, 0)
        cameras.append(np.asarray(image.crop((left, top, left + 224, top + 224))))
    # Conversion order intentionally matches the evaluated BF16 path.
    canvas = torch.tensor(np.concatenate(cameras, axis=1)).permute(2, 0, 1)[None].to(device=device, dtype=dtype)
    canvas = canvas * (2.0 / 255.0) - 1.0
    quat = np.asarray(obs["robot0_eef_quat"]).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    angle = np.zeros(3) if math.isclose(den, 0.0) else quat[:3] * 2.0 * math.acos(quat[3]) / den
    state = np.concatenate((obs["robot0_eef_pos"], angle, obs["robot0_gripper_qpos"])).astype(np.float32)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("Expected LIBERO state [xyz, rotation vector, two finger positions]")
    return canvas, normalizer.state(state)[None]


class LiberoPolicy:
    """One observation -> 32 simulator actions; execute the first 10 then replan."""
    def __init__(self, model, stats, *, steps=10, seed=42):
        self.model, self.normalizer = model, Normalizer(stats)
        self.steps, self.seed = steps, seed
        self.text_cache = {}

    @torch.no_grad()
    def predict(self, observation, instruction=None, *, context=None, context_mask=None):
        if context is None:
            if not instruction or self.model.text_encoder is None:
                raise ValueError("Provide context/context_mask or load the text encoder and give an instruction")
            if instruction not in self.text_cache:
                self.text_cache[instruction] = tuple(x.detach().cpu() for x in self.model.encode_prompt(PROMPT.format(task=instruction)))
            context, context_mask = self.text_cache[instruction]
        if context_mask is None:
            raise ValueError("A text padding mask is required")
        if context.ndim == 2:
            context = context[None]
        if context_mask.ndim == 1:
            context_mask = context_mask[None]
        if context.shape != (1, 128, 4096) or context_mask.shape != (1, 128):
            raise ValueError("Expected text [1,128,4096] and mask [1,128]")
        image, state = observation_to_input(observation, self.normalizer, self.model.device)
        output = self.model.infer_action(
            prompt=None, input_image=image, action_horizon=32, proprio=state,
            context=context.to(self.model.device), context_mask=context_mask.to(self.model.device),
            num_inference_steps=self.steps, seed=self.seed, rand_device="cpu", tiled=False)
        actions = self.normalizer.action(output["action"])
        # Match the canonical LIBERO evaluator: execute binary gripper commands.
        actions[..., -1] = np.sign(actions[..., -1])
        if actions.shape != (32, 7) or not np.isfinite(actions).all():
            raise ValueError("Invalid action chunk")
        return actions
