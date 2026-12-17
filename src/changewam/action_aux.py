"""Predict normalized actions from pooled world-change tokens."""
import json
import math
import types

import torch
from torch import nn


def clean_action_loss(pred, target, is_pad):
    if pred.ndim != 3 or pred.shape[1:] != (32, 7) or target.shape != pred.shape:
        raise ValueError('Expected clean normalized actions [B,32,7]')
    if is_pad is None or is_pad.dtype != torch.bool or is_pad.shape != pred.shape[:2]:
        raise ValueError('Require explicit boolean action padding [B,32]')
    target = target.detach().to(device=pred.device, dtype=torch.float32)
    valid = ~is_pad.detach().to(device=pred.device)
    if not torch.isfinite(target[valid]).all():
        raise ValueError('Nonfinite valid action target')
    if not torch.isfinite(pred[valid]).all():
        raise ValueError('Nonfinite valid action prediction')
    with torch.autocast(device_type=pred.device.type, enabled=False):
        mask = valid[..., None].expand_as(pred)
        error = (torch.where(mask, pred.float(), 0.) - torch.where(mask, target, 0.)).square()
        return (error.flatten(1).sum(1) / mask.flatten(1).sum(1).clamp_min(1)).mean()


class DeltaActionAux(nn.Module):
    def __init__(self, hidden, config):
        super().__init__()
        config = dict(config)
        expected = {'weight', 'horizon', 'action_dim', 'init_seed', 'target', 'readout'}
        if set(config) != expected:
            raise ValueError('Unknown/missing auxiliary action option')
        if (config['horizon'], config['action_dim'], config['target'], config['readout']) != (
                32, 7, 'normalized_clean_action', 'mean_ln_linear'):
            raise ValueError('Unqualified action target/readout contract')
        if not math.isfinite(config['weight']) or config['weight'] < 0:
            raise ValueError('Invalid loss weight')
        self.weight = float(config['weight'])
        # Use a local seed so head initialization leaves the noise sequence unchanged.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(int(config['init_seed']))
            self.head = nn.Sequential(nn.LayerNorm(hidden, eps=1e-6), nn.Linear(hidden, 32*7))
        encoded = json.dumps(dict(version=1, hidden=hidden, **config), sort_keys=True).encode()
        self.register_buffer('_action_aux_contract', torch.tensor(list(encoded), dtype=torch.uint8))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        incoming = state_dict.get(prefix + '_action_aux_contract')
        if incoming is not None and not torch.equal(incoming.cpu(), self._action_aux_contract.cpu()):
            raise ValueError('Delta action auxiliary checkpoint contract differs')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def predict(self, delta):
        if delta.ndim != 3:
            raise ValueError('Expected spatial Delta [B,N,D]')
        return self.head(delta.mean(1)).reshape(delta.shape[0], 32, 7)

    def loss(self, delta, target, is_pad):
        # No target is accepted by predict(); labels enter only this loss.
        return self.weight * clean_action_loss(self.predict(delta), target, is_pad)


def install_action_aux(model, config):
    from fastwam.models.wan22.native_delta import native_attention_mask
    native = model.video_expert.native_delta
    if hasattr(native, 'action_aux'):
        raise ValueError('Auxiliary action head already installed')
    if not hasattr(native, 'trajectory_aux') or native.trajectory_aux.condition is not None:
        raise ValueError('The world-change motion head must be installed without Gaussian conditioning')
    if model.video_expert.action_conditioned or model.video_expert.patch_embedding._forward_hooks:
        raise ValueError('Refusing GT action conditioning / Gaussian hooks')
    n = math.prod(native.grid)
    actual = model._build_mot_attention_mask(4*n, 32, n, torch.device('cpu'))
    if not torch.equal(actual, native_attention_mask(4*n, 32, n, torch.device('cpu'))):
        raise ValueError('Unexpected attention mask for world-change tokens')
    aux = DeltaActionAux(model.video_expert.hidden_dim, config).to(
        device=model.device, dtype=model.torch_dtype)
    native.action_aux = aux
    original = native.losses

    def losses(this, output_tokens, current_tokens, latents, sample, temporal_factor):
        result = original(output_tokens, current_tokens, latents, sample, temporal_factor)
        result['loss_delta_action_aux'] = aux.loss(
            output_tokens[:, -n:], sample['action'], sample.get('action_is_pad'))
        return result

    native.losses = types.MethodType(losses, native)
    return model
