"""Spatial world-change tokens and their visual targets."""
import math
import json
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


def native_attention_mask(video_len, action_len, tokens_per_frame, device):
    """Layout [current, noisy future, one spatial Delta map, action]."""
    n = int(tokens_per_frame)
    real = video_len - n
    if n < 1 or real < n or real % n:
        raise ValueError("Native Delta requires complete real frames plus one Delta map")
    mask = torch.zeros(video_len + action_len, video_len + action_len,
                       dtype=torch.bool, device=device)
    mask[:n, :n] = True
    mask[n:real, :real] = True
    mask[real:video_len, :n] = True
    mask[real:video_len, real:video_len] = True
    mask[video_len:, :n] = True
    mask[video_len:, real:] = True
    return mask


def masked_per_sample_mean(error, valid):
    if valid.dtype != torch.bool or error.shape != valid.shape:
        raise ValueError("Loss requires a boolean mask of exactly the error shape")
    error = torch.where(valid, error, torch.zeros_like(error))
    return (error.flatten(1).sum(1) / valid.flatten(1).sum(1).clamp_min(1)).mean()


def regression_loss(pred, target, valid, *, huber=False):
    if pred.shape != target.shape or valid.shape != target.shape:
        raise ValueError(f"Target mismatch: {pred.shape}, {target.shape}, {valid.shape}")
    target = target.detach().to(device=pred.device, dtype=torch.float32)
    valid = valid.to(device=pred.device, dtype=torch.bool)
    if not torch.isfinite(target[valid]).all():
        raise ValueError("Nonfinite valid target")
    # Sanitize BEFORE computing error: NaN * 0 is not masking.
    target = torch.where(valid, target, 0.)
    prediction = torch.where(valid, pred.float(), 0.)
    with torch.autocast(device_type=pred.device.type, enabled=False):
        error = (F.smooth_l1_loss(prediction, target, reduction="none") if huber
                 else (prediction - target).square())
        return masked_per_sample_mean(error, valid)


def video_delta_target(latents, patch_size, image_is_pad, temporal_factor):
    """Same adjacent clean-latent difference and C,ph,pw order as WAM F.unfold."""
    pt, ph, pw = patch_size
    b, c, frames, h, w = latents.shape
    if pt != 1 or frames < 2 or h % ph or w % pw:
        raise ValueError("Expected spatial patches and at least two latent frames")
    # Compute differences in FP32 to avoid additional rounding of BF16 latents.
    latents = latents.detach().float()
    delta = latents[:, :, 1:] - latents[:, :, :-1]
    target = F.unfold(delta.permute(0, 2, 1, 3, 4).reshape(-1, c, h, w),
                      (ph, pw), stride=(ph, pw)).transpose(1, 2)
    target = target.reshape(b, frames - 1, (h // ph) * (w // pw), c * ph * pw)
    valid = torch.ones(b, frames, dtype=torch.bool, device=latents.device)
    if image_is_pad is not None:
        if image_is_pad.shape != (b, 1 + (frames - 1) * temporal_factor):
            raise ValueError("RGB padding mask and VAE temporal factor disagree")
        pad = image_is_pad.to(device=latents.device, dtype=torch.bool)
        # Reject partially padded compression groups too: both endpoints matter.
        valid = torch.cat([~pad[:, :1], ~pad[:, 1:].reshape(b, -1, temporal_factor).any(-1)], 1)
    valid = (valid[:, 1:] & valid[:, :-1])[:, :, None, None].expand_as(target)
    return target, valid


class NativeDelta(nn.Module):
    def __init__(self, hidden_dim, latent_channels, patch_size, config):
        super().__init__()
        self.config = deepcopy(dict(config))
        allowed = {"grid", "video_steps", "depth_steps", "depth_patch", "view",
                   "source_layer", "video_weight", "depth_weight", "teachers"}
        if set(config) - allowed:
            raise ValueError(f"Unknown native_delta options: {set(config) - allowed}")
        self.grid = tuple(map(int, config["grid"]))
        if len(self.grid) != 2 or min(self.grid) < 1:
            raise ValueError("grid must contain two positive spatial dimensions")
        self.video_steps = int(config["video_steps"])
        self.depth_steps = int(config.get("depth_steps", 0))
        self.depth_patch = int(config.get("depth_patch", 4))
        self.source_layer = int(config.get("source_layer", 20))  # zero based
        self.video_weight = float(config.get("video_weight", .5))
        self.depth_weight = float(config.get("depth_weight", 0.))
        self.teachers = {k: dict(v) for k, v in config.get("teachers", {}).items()}
        self.view = tuple(map(int, config.get("view", [0, self.grid[0], 0, self.grid[1]])))
        if len(self.view) != 4:
            raise ValueError("view must be [y0,y1,x0,x1] in student grid coordinates")
        y0, y1, x0, x1 = self.view
        if (len(self.grid) != 2 or min(self.grid) < 1 or self.video_steps < 1
                or self.depth_steps < 0 or self.depth_patch < 1
                or not (0 <= y0 < y1 <= self.grid[0] and 0 <= x0 < x1 <= self.grid[1])):
            raise ValueError("Invalid Delta grid, horizon or view rectangle")
        weights = [self.video_weight, self.depth_weight]
        for name, spec in self.teachers.items():
            if set(spec) != {"dim", "weight"} or int(spec["dim"]) < 1:
                raise ValueError(f"Teacher {name} requires dim and weight")
            weights.append(float(spec["weight"]))
        if any(not math.isfinite(v) or v < 0 for v in weights):
            raise ValueError("Loss weights must be finite and nonnegative")
        if self.depth_weight and not self.depth_steps:
            raise ValueError("Positive depth weight requires depth_steps")
        self.patch_size = tuple(patch_size)
        if self.patch_size[0] != 1:
            raise ValueError("Native Delta supports temporal patch size 1 only")
        self.patch_dim = latent_channels * math.prod(self.patch_size)
        self.queries = nn.Parameter(torch.randn(1, math.prod(self.grid), hidden_dim) / hidden_dim**.5)
        self.video_head = nn.Sequential(nn.LayerNorm(hidden_dim, eps=1e-6),
                                       nn.Linear(hidden_dim, self.video_steps * self.patch_dim))
        self.depth_head = (nn.Sequential(nn.LayerNorm(hidden_dim, eps=1e-6),
                           nn.Linear(hidden_dim, self.depth_steps * self.depth_patch**2))
                           if self.depth_steps else None)
        self.current_heads = nn.ModuleDict({name: nn.Sequential(
            nn.LayerNorm(hidden_dim, eps=1e-6), nn.Linear(hidden_dim, int(spec["dim"])))
            for name, spec in self.teachers.items()})
        # Tensor-only metadata is compatible with Accelerate/safetensors save_state.
        contract = json.dumps({"version": 1, "config": self.config}, sort_keys=True).encode("utf-8")
        self.register_buffer("_native_contract", torch.tensor(list(contract), dtype=torch.uint8))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        incoming = state_dict.get(prefix + "_native_contract")
        if incoming is not None and not torch.equal(incoming.cpu(), self._native_contract.cpu()):
            raise ValueError("Native Delta checkpoint configuration mismatch")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def append(self, expert, pre):
        from .wan_video_dit import sinusoidal_embedding_1d
        tokens = pre["tokens"]
        b, real, dim = tokens.shape
        _, h, w = pre["meta"]["grid_size"]
        if (h, w) != self.grid:
            raise ValueError(f"Delta grid {self.grid} != input patch grid {(h, w)}")
        n = h * w
        pre["meta"]["real_video_seq_len"] = real
        pre["tokens"] = torch.cat([tokens, self.queries.to(tokens).expand(b, -1, -1)], 1)
        # WAM's fractional time t=current+0.5, same spatial coordinates.
        ft, fh, fw = expert.freqs
        temporal = torch.polar(torch.ones_like(ft[1].real), torch.angle(ft[1]) * .5)
        freqs = torch.cat([temporal.view(1, 1, -1).expand(h, w, -1),
                           fh[:h, None].expand(h, w, -1),
                           fw[None, :w].expand(h, w, -1)], -1).reshape(n, 1, -1)
        pre["freqs"] = torch.cat([pre["freqs"], freqs.to(pre["freqs"].device)], 0)
        zero_t = tokens.new_zeros(b)
        time = expert.time_embedding(sinusoidal_embedding_1d(expert.freq_dim, zero_t))
        mod = expert.time_projection(time).unflatten(1, (6, dim))
        pre["t_mod"] = torch.cat([pre["t_mod"], mod[:, None].expand(-1, n, -1, -1)], 1)
        pre["context_mask"] = torch.cat([pre["context_mask"], pre["context_mask"][:, :n]], 1)
        return pre

    def view_tokens(self, tokens):
        y0, y1, x0, x1 = self.view
        return tokens.reshape(tokens.shape[0], *self.grid, -1)[:, y0:y1, x0:x1]

    @property
    def depth_size(self):
        y0, y1, x0, x1 = self.view
        return (y1-y0)*self.depth_patch, (x1-x0)*self.depth_patch

    def losses(self, output_tokens, current_tokens, latents, sample, temporal_factor):
        b = output_tokens.shape[0]
        n = math.prod(self.grid)
        if output_tokens.shape[1] != latents.shape[2] * n + n:
            raise ValueError("Delta output tokens do not match clean video latent shape")
        delta = output_tokens[:, -n:]
        losses = {}
        if self.video_weight:
            prediction = self.video_head(delta).reshape(b, n, self.video_steps, self.patch_dim).transpose(1, 2)
            target, valid = video_delta_target(latents, self.patch_size,
                                               sample.get("image_is_pad"), temporal_factor)
            losses["loss_delta_video"] = self.video_weight * regression_loss(prediction, target, valid)
        else:
            losses["loss_delta_video"] = self.video_head(delta).sum() * 0.
        targets = sample.get("native_targets", {})
        required = set()
        if self.depth_weight:
            required.update(("depth_delta", "depth_valid"))
        for name, spec in self.teachers.items():
            if float(spec["weight"]):
                required.update((name, name + "_valid"))
        if required - targets.keys():
            raise ValueError(f"Missing native_targets {sorted(required - targets.keys())}; configure an online provider or supply aligned targets")
        if self.depth_weight:
            values = self.depth_head(self.view_tokens(delta))
            _, h, w, _ = values.shape
            p = self.depth_patch
            prediction = values.reshape(b, h, w, self.depth_steps, p, p).permute(0, 3, 1, 4, 2, 5)
            prediction = prediction.reshape(b, self.depth_steps, h*p, w*p)
            valid = targets["depth_valid"].to(device=prediction.device, dtype=torch.bool)
            padding = sample.get("image_is_pad")
            if padding is not None:
                if padding.shape != (b, self.depth_steps+1):
                    raise ValueError("Depth horizon and sampled RGB padding mask disagree")
                padding = padding.to(device=prediction.device, dtype=torch.bool)
                valid = valid & (~padding[:, 1:] & ~padding[:, :-1])[:, :, None, None]
            losses["loss_delta_depth"] = self.depth_weight * regression_loss(
                prediction, targets["depth_delta"], valid, huber=True)
        elif self.depth_head is not None:
            losses["loss_delta_depth"] = self.depth_head(self.view_tokens(delta)).sum() * 0.
        for name, spec in self.teachers.items():
            prediction = self.current_heads[name](self.view_tokens(current_tokens[:, :n])).float()
            if not float(spec["weight"]):
                losses["loss_current_" + name] = prediction.sum() * 0.
                continue
            target = targets[name].detach().to(prediction)
            valid = targets[name + "_valid"].to(device=prediction.device)
            if target.shape != prediction.shape or valid.shape != target.shape[:-1] or valid.dtype != torch.bool:
                raise ValueError(f"Invalid current spatial target/mask for {name}")
            if sample.get("image_is_pad") is not None:
                valid = valid & ~sample["image_is_pad"][:, :1, None].to(valid.device)
            if not torch.isfinite(target[valid]).all() or (target[valid].norm(dim=-1) < 1e-8).any():
                raise ValueError(f"Invalid valid feature for {name}")
            target = torch.where(valid[..., None], target, 0.)
            with torch.autocast(device_type=prediction.device.type, enabled=False):
                error = 1 - F.cosine_similarity(prediction, target, dim=-1, eps=1e-6)
                losses["loss_current_" + name] = float(spec["weight"]) * masked_per_sample_mean(error, valid)
        return losses
