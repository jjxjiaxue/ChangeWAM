"""Small training-data boundary: nested tensor samples with prepared targets."""
import json
from pathlib import Path
import torch
from safetensors.torch import load_file

SHAPES = {
    "video": (3, 9, 224, 448), "action": (32, 7), "context": (128, 4096),
    "context_mask": (128,), "image_is_pad": (9,), "action_is_pad": (32,),
    "frozen_features.vae": (48, 3, 14, 28), "frozen_features.trace": (9, 98, 1024),
    "native_targets.pi3x": (7, 7, 2048), "native_targets.pi3x_valid": (7, 7),
    "native_targets.depth_delta": (8, 28, 28), "native_targets.depth_valid": (8, 28, 28),
    "trajectory_targets.pose": (8, 6), "trajectory_targets.pose_valid": (8,),
    "trajectory_targets.world_pose": (8, 6), "trajectory_targets.world_pose_valid": (8,),
    "trajectory_targets.gripper": (8,), "trajectory_targets.gripper_valid": (8,),
}


class CachedSamples(torch.utils.data.Dataset):
    """Manifest: {\"samples\": [\"relative/file.safetensors\", ...]}. No resampling."""
    def __init__(self, manifest):
        manifest = Path(manifest)
        self.paths = [manifest.parent / name for name in json.loads(manifest.read_text())["samples"]]
        if not self.paths or len(set(p.resolve() for p in self.paths)) != len(self.paths):
            raise ValueError("Empty or duplicate sample manifest")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        flat = load_file(self.paths[index])
        for key, shape in SHAPES.items():
            if key not in flat or tuple(flat[key].shape) != shape:
                raise ValueError(f"{self.paths[index]}: {key} must have shape {shape}")
        if "proprio" not in flat or flat["proprio"].ndim != 2 or flat["proprio"].shape[-1] != 8:
            raise ValueError("Expected normalized proprio [T,8]")
        # The original loader retains validity for all H+1 sampled states,
        # while its returned proprio sequence has H entries.
        if flat.get("proprio_is_pad") is None or tuple(flat["proprio_is_pad"].shape) != (33,):
            raise ValueError("Expected proprio padding for current state + H=32 future states")
        result = {}
        for key, value in flat.items():
            if key.endswith(("_valid", "_is_pad")) and value.dtype != torch.bool:
                raise ValueError(f"{key} must be boolean")
            if value.is_floating_point() and not value.isfinite().all():
                raise ValueError(f"Nonfinite data in {key}")
            parts = key.split(".")
            target = result
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = value
        return result
