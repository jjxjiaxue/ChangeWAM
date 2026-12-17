"""Predict end-effector motion from pooled world-change tokens."""
import json
import math
import types
import torch
from torch import nn
from torch.nn import functional as F

class TrajectoryAux(nn.Module):
    def __init__(self,hidden,channels,config):
        super().__init__()
        if set(config)!={'pose_weight','sigma','pose_contract'}: raise ValueError('Unknown trajectory config')
        if not math.isfinite(config['pose_weight']) or config['pose_weight']<0: raise ValueError('Invalid pose weight')
        self.pose_weight=float(config['pose_weight']); self.sigma=float(config['sigma'])
        self.pose_head=nn.Sequential(nn.LayerNorm(hidden,eps=1e-6),nn.Linear(hidden,8*6))
        self.gaussian_proj=nn.Conv3d(channels+1,hidden,(1,2,2),stride=(1,2,2),bias=False)
        nn.init.zeros_(self.gaussian_proj.weight)
        self.condition=None
        self.stats={}
        encoded=json.dumps(dict(version=1,**dict(config)),sort_keys=True).encode()
        self.register_buffer('_trajectory_contract',torch.tensor(list(encoded),dtype=torch.uint8))

    def _load_from_state_dict(self,state_dict,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs):
        incoming=state_dict.get(prefix+'_trajectory_contract')
        if incoming is not None and not torch.equal(incoming.cpu(),self._trajectory_contract.cpu()):
            raise ValueError('Trajectory checkpoint contract differs')
        super()._load_from_state_dict(state_dict,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs)

    def hook(self,module,inputs,output):
        if self.condition is None: return output
        condition=self.condition
        residual=self.gaussian_proj(condition.to(dtype=self.gaussian_proj.weight.dtype))
        if residual.shape!=output.shape: raise ValueError('Injected shape differs from video patches')
        with torch.no_grad():
            region=(F.max_pool3d(condition[:,-1:],(1,2,2))>.05).expand_as(output)
            a=residual.float()[region]; b=output.float()[region]
            self.stats={'trajectory/injection_rms_ratio':float(a.square().mean().sqrt()/b.square().mean().sqrt().clamp_min(1e-8)) if a.numel() else 0.,
                        'trajectory/condition_coverage':float(region.float().mean())}
        return output+residual.to(output.dtype)

    def loss(self,delta,target,valid):
        pred=self.pose_head(delta.mean(1)).reshape(delta.shape[0],8,6)
        target=target.detach().to(pred.device,dtype=torch.float32)
        valid=valid.detach().to(pred.device,dtype=torch.bool)
        if pred.shape!=target.shape or valid.shape!=pred.shape[:2]: raise ValueError('Pose target shape mismatch')
        if not torch.isfinite(target[valid]).all(): raise ValueError('Nonfinite valid pose label')
        mask=valid[...,None].expand_as(pred)
        with torch.autocast(device_type=pred.device.type,enabled=False):
            error=F.smooth_l1_loss(torch.where(mask,pred.float(),0.),torch.where(mask,target,0.),reduction='none')
            loss=(error.flatten(1).sum(1)/mask.flatten(1).sum(1).clamp_min(1)).mean()
        return self.pose_weight*loss

def install_pose_only(model, config):
    native = model.video_expert.native_delta
    assert not hasattr(native, 'trajectory_aux')
    aux = TrajectoryAux(model.video_expert.hidden_dim, model.video_expert.in_dim, config)
    native.trajectory_aux = aux.to(device=model.device, dtype=model.torch_dtype)
    old_losses = native.losses
    def losses(this, output_tokens, current_tokens, latents, sample, temporal_factor):
        result = old_losses(output_tokens, current_tokens, latents, sample, temporal_factor)
        targets = sample['trajectory_targets']
        # Keep the unused projection in the distributed training graph.
        result['loss_delta_eef_pose'] = aux.loss(
            output_tokens[:, -math.prod(native.grid):], targets['pose'], targets['pose_valid'])
        result['loss_delta_eef_pose'] = result['loss_delta_eef_pose'] + aux.gaussian_proj.weight.sum()*0
        return result
    native.losses = types.MethodType(losses, native)
    return model
