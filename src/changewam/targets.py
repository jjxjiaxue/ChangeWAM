"""Compute Pi3X spatial and depth targets from the transformed policy video."""
from contextlib import nullcontext
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F


def depth_differences(depth, confidence_logits, frame_valid, size,
                      confidence_threshold=.1, min_coverage=.5):
    """Difference before pooling, same support per pair, one current-frame scale."""
    depth, conf = depth.detach().float(), confidence_logits.detach().float()
    if depth.ndim != 4 or conf.shape != depth.shape or frame_valid.shape != depth.shape[:2]:
        raise ValueError("Expected depth/conf [B,T,H,W], frame_valid [B,T]")
    if frame_valid.dtype != torch.bool or depth.shape[1] < 2:
        raise ValueError("Need boolean frame validity and at least two frames")
    if not 0 <= confidence_threshold <= 1 or not 0 < min_coverage <= 1:
        raise ValueError("Invalid depth confidence/coverage threshold")
    frame_valid = frame_valid.to(depth.device)
    good = torch.isfinite(depth) & (depth > 0) & torch.isfinite(conf) & (conf.sigmoid() > confidence_threshold)
    scales = []
    for d, g, first_valid in zip(depth[:, 0], good[:, 0], frame_valid[:, 0]):
        if not first_valid or not g.any():
            raise ValueError("No valid current depth; refusing to invent a normalization scale")
        scale = d[g].median()
        if scale < 1e-6:
            raise ValueError("Degenerate depth scale")
        scales.append(scale)
    scale = torch.stack(scales)
    pair = good[:, 1:] & good[:, :-1]
    pair &= (frame_valid[:, 1:] & frame_valid[:, :-1])[:, :, None, None]
    safe = torch.where(good, depth, 0.)
    delta = torch.where(pair, safe[:, 1:] - safe[:, :-1], 0.) / scale[:, None, None, None]
    b, t, h, w = delta.shape
    coverage = F.adaptive_avg_pool2d(pair.float().reshape(b*t, 1, h, w), size)
    mean = F.adaptive_avg_pool2d(delta.reshape(b*t, 1, h, w), size)
    valid = coverage >= min_coverage
    target = torch.where(valid, mean / coverage.clamp_min(1e-8), 0.)
    return target.reshape(b, t, *size), valid.reshape(b, t, *size), scale


class Pi3XNativeTargets(nn.Module):
    def __init__(self, model, image_size=224, confidence_threshold=.1, min_coverage=.5, precision="bf16"):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.image_size = int(image_size)
        self.confidence_threshold = float(confidence_threshold)
        self.min_coverage = float(min_coverage)
        if precision not in ("fp32", "bf16"):
            raise ValueError("Pi3X precision must be fp32 or bf16")
        self.precision = precision
        if self.image_size != 224:
            raise ValueError("The verified Pi3X decoder tap currently uses 224x224 inputs")

    def train(self, mode=True):
        # Parent model.train() must not turn the teacher's dropout on.
        super().train(False)
        return self

    @classmethod
    def from_local(cls, source_root, checkpoint, **kwargs):
        source_root, checkpoint = Path(source_root).resolve(), Path(checkpoint).resolve()
        if not (source_root / "pi3/models/pi3x.py").is_file() or not checkpoint.is_file():
            raise FileNotFoundError("Provide existing Pi3X source and safetensors checkpoint; no auto-download")
        sys.path.insert(0, str(source_root))
        from pi3.models.pi3x import Pi3X
        from safetensors.torch import load_file
        model = Pi3X(use_multimodal=False)
        mismatch = model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=False)
        allowed = ("depth_encoder.", "ray_embed.", "pose_inject_blk.")
        bad = [key for key in mismatch.unexpected_keys
               if key != "depth_emb" and not key.startswith(allowed)]
        if mismatch.missing_keys or bad:
            raise ValueError(f"Pi3X checkpoint mismatch: {mismatch.missing_keys}, {bad}")
        return cls(model, **kwargs)

    @torch.no_grad()
    def forward(self, sample, native):
        unknown = set(native.teachers) - {"pi3x"}
        if unknown:
            raise ValueError(f"Pi3X producer cannot supply {unknown}; use another target provider")
        device = next(self.model.parameters()).device
        video = sample["video"].detach().to(device=device, dtype=torch.float32)
        if video.ndim != 5 or video.shape[1] != 3 or not torch.isfinite(video).all():
            raise ValueError("Expected finite post-transform [B,3,T,H,W] video")
        if video.min() < -1.001 or video.max() > 1.001:
            raise ValueError("Policy video must be normalized to [-1,1]")
        b, _, t, h, w = video.shape
        gh, gw = native.grid
        y0, y1, x0, x1 = native.view
        if h % gh or w % gw:
            raise ValueError("Teacher crop must lie on the student token grid")
        clip = video[:, :, :, y0*h//gh:y1*h//gh, x0*w//gw:x1*w//gw]
        clip = (clip.permute(0, 2, 1, 3, 4) + 1.) * .5
        clip = F.interpolate(clip.reshape(b*t, 3, *clip.shape[-2:]),
                             (224, 224), mode="bilinear", align_corners=False).reshape(b, t, 3, 224, 224)
        valid = ~sample.get("image_is_pad", torch.zeros(b, t, dtype=torch.bool, device=device)).to(device)
        if valid.shape != (b, t):
            raise ValueError("Teacher frame validity does not match sampled video")
        targets = {}
        if self.precision == "fp32" and any(p.dtype != torch.float32 for p in self.model.parameters()):
            raise ValueError("FP32 teacher weights were cast; reload original checkpoint outside DeepSpeed")
        autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.precision == "bf16") if device.type == "cuda" else nullcontext()
        with autocast:
            if "pi3x" in native.teachers and float(native.teachers["pi3x"]["weight"]):
                # Separate call with T=1: not frame zero from a multi-frame encoding.
                current = clip[:, :1]
                hidden, poses, _, mask, _ = self.model.encode(
                    (current - self.model.image_mean) / self.model.image_std, with_prior=False)
                hidden = hidden.reshape(b, 1, -1, self.model.dec_embed_dim)
                decoded, _ = self.model.decode(hidden, 1, 224, 224, poses, mask)
                patches = decoded[:, self.model.patch_start_idx:]
                if patches.shape != (b, 256, 2048):
                    raise ValueError(f"Unexpected Pi3X decoder tap: {patches.shape}")
                feature = patches.float().reshape(b, 16, 16, 2048).permute(0, 3, 1, 2)
                feature = F.adaptive_avg_pool2d(feature, (y1-y0, x1-x0)).permute(0, 2, 3, 1)
                targets["pi3x"] = F.normalize(feature, dim=-1)
                targets["pi3x_valid"] = valid[:, :1, None].expand(b, y1-y0, x1-x0)
            if native.depth_weight:
                if t != native.depth_steps + 1:
                    raise ValueError("depth_steps must equal sampled RGB frames minus one (no temporal interpolation)")
                result = self.model(clip, with_prior=False)
                depth, confidence = result["local_points"][..., 2], result["conf"][..., 0]
                delta, mask, scale = depth_differences(
                    depth, confidence, valid, native.depth_size,
                    self.confidence_threshold, self.min_coverage)
                targets.update(depth_delta=delta, depth_valid=mask, depth_current_scale=scale)
        return targets
