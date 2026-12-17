"""Action-effect guidance, independent predictive readouts, and feedback."""
import json
import math
import types
import copy

import torch
from torch import nn


OFFSETS = tuple(range(4, 33, 4))


def future_key_padding(sources, image_is_pad):
    """Mask fully padded VAE temporal groups, preserving partial valid groups."""
    n = sources['W'].shape[1]
    memory = sources['F']
    if n < 1 or memory.shape[1] < n or memory.shape[1] % n:
        raise ValueError('Future memory does not match the spatial token grid')
    if sources['C'].shape[1] != n:
        raise ValueError('Current and world-change spatial grids differ')
    groups = memory.shape[1] // n
    pads = image_is_pad.detach().to(device=memory.device)
    if pads.dtype != torch.bool or pads.shape != (memory.shape[0], 9) or 8 % groups:
        raise ValueError('Future RGB padding does not match VAE temporal groups')
    group_pad = pads[:, 1:].reshape(memory.shape[0], groups, -1).all(-1)
    key_pad = group_pad.repeat_interleave(n, dim=1)
    # Retain one key to avoid an all-masked softmax.
    key_pad = key_pad.clone()
    key_pad[key_pad.all(1), 0] = False
    return key_pad


def reciprocal_attention_mask(video_len, action_len, tokens_per_frame,
                              effect_tokens, device):
    """Base mask without either explicit reciprocal residual edge."""
    n = int(tokens_per_frame)
    e = int(effect_tokens)
    real = int(video_len) - n
    noisy_actions = int(action_len) - e
    if n < 1 or e < 1 or real < n or real % n or noisy_actions < 1:
        raise ValueError("Incomplete video/action token groups")
    total = int(video_len) + int(action_len)
    mask = torch.zeros(total, total, dtype=torch.bool, device=device)
    current_video = slice(0, n)
    future_video = slice(n, real)
    visual_delta = slice(real, video_len)
    noisy_action = slice(video_len, video_len + noisy_actions)
    action_effect = slice(video_len + noisy_actions, total)
    mask[current_video, current_video] = True
    mask[future_video, :real] = True
    mask[visual_delta, current_video] = True
    mask[visual_delta, visual_delta] = True
    mask[noisy_action, current_video] = True
    mask[noisy_action, visual_delta] = True
    mask[noisy_action, noisy_action] = True
    mask[action_effect, current_video] = True
    mask[action_effect, noisy_action] = True
    mask[action_effect, action_effect] = True
    return mask


def scale_gradient(value, factor):
    factor = float(factor)
    if not 0.0 <= factor <= 1.0:
        raise ValueError("Gradient scale must be in [0,1]")
    return value.detach() + factor * (value - value.detach())


class ReciprocalActionEffect(nn.Module):
    def __init__(self, action_hidden, video_hidden, num_layers, *, pose_weight,
                 gripper_weight, alignment_weight, effect_width, effect_heads,
                 world_pose_contract, geometry_contract, bridge_layers,
                 video_max_gate, action_max_gate, bridge_gradient_scale, seed=42, visual_source_readout="cwf_independent_detach_zero"):
        super().__init__()
        if visual_source_readout != "cwf_independent_detach_zero":
            raise ValueError("Explicit C/W/F gated readout contract required")
        self.effect_tokens = len(OFFSETS)
        self.pose_weight = float(pose_weight)
        self.gripper_weight = float(gripper_weight)
        self.alignment_weight = float(alignment_weight)
        self.effect_width = int(effect_width)
        self.effect_heads = int(effect_heads)
        self.bridge_layers = int(bridge_layers)
        self.bridge_start = int(num_layers) - self.bridge_layers
        self.video_max_gate = float(video_max_gate)
        self.action_max_gate = float(action_max_gate)
        self.bridge_gradient_scale = float(bridge_gradient_scale)
        if (self.bridge_start < 0 or self.bridge_layers < 1
                or self.effect_width < 1 or self.effect_width % self.effect_heads
                or not 0.0 < self.video_max_gate <= 1.0
                or not 0.0 < self.action_max_gate <= 1.0
                or not 0.0 <= self.bridge_gradient_scale <= 1.0
                or min(self.pose_weight, self.gripper_weight,
                       self.alignment_weight) < 0):
            raise ValueError("Invalid Reciprocal-Effect configuration")

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(int(seed))
            self.token_queries = nn.Parameter(
                torch.randn(1, self.effect_tokens, action_hidden) / action_hidden**0.5)
            self.action_projection = nn.Sequential(
                nn.LayerNorm(action_hidden, eps=1e-6),
                nn.Linear(action_hidden, self.effect_width))
            self.visual_memory = nn.Sequential(
                nn.LayerNorm(video_hidden, eps=1e-6),
                nn.Linear(video_hidden, self.effect_width))
            self.visual_queries = nn.Parameter(torch.randn(
                self.effect_tokens, self.effect_width) * 0.02)
            self.visual_attention = nn.MultiheadAttention(
                self.effect_width, self.effect_heads, dropout=0.0, batch_first=True)
            self.shared_pose_head = nn.Sequential(
                nn.LayerNorm(self.effect_width, eps=1e-6),
                nn.Linear(self.effect_width, 6))
            self.shared_gripper_head = nn.Sequential(
                nn.LayerNorm(self.effect_width, eps=1e-6),
                nn.Linear(self.effect_width, 1))

        # Independent copies preserve the initial RNG sequence.
        self.visual_memories = nn.ModuleDict({s: copy.deepcopy(self.visual_memory) for s in ('C','F')})
        self.visual_attentions = nn.ModuleDict({s: copy.deepcopy(self.visual_attention) for s in ('C','F')})
        self.visual_source_raw_gates = nn.Parameter(torch.zeros(self.effect_tokens, 2))
        self.last_visual_diagnostics = None

        phases = torch.tensor(OFFSETS, dtype=torch.float32)[:, None] * torch.exp(
            torch.arange(0, self.effect_width, 2, dtype=torch.float32)
            * (-math.log(10000.0) / self.effect_width))[None]
        encoding = torch.empty(self.effect_tokens, self.effect_width)
        encoding[:, 0::2] = phases.sin()
        encoding[:, 1::2] = phases.cos()
        self.register_buffer("visual_time_encoding", encoding)

        self.video_raw_gates = nn.Parameter(torch.zeros(self.bridge_layers))
        self.action_raw_gates = nn.Parameter(torch.zeros(self.bridge_layers))
        self.config = dict(
            version=7,
            action_hidden=int(action_hidden),
            video_hidden=int(video_hidden),
            offsets=list(OFFSETS),
            pose_weight=self.pose_weight,
            gripper_weight=self.gripper_weight,
            alignment_weight=self.alignment_weight,
            effect_width=self.effect_width,
            effect_heads=self.effect_heads,
            world_pose_contract=world_pose_contract,
            geometry_contract=geometry_contract,
            visual_source_readout=visual_source_readout,
            visual_source_order=["C", "W", "F"],
            bridge_layers=self.bridge_layers,
            bridge_start=self.bridge_start,
            video_max_gate=self.video_max_gate,
            action_max_gate=self.action_max_gate,
            bridge_gradient_scale=self.bridge_gradient_scale,
            seed=int(seed),
        )
        payload = json.dumps(self.config, sort_keys=True).encode()
        self.register_buffer("_reciprocal_effect_contract",
                             torch.tensor(list(payload), dtype=torch.uint8))

    def _load_from_state_dict(self, state, prefix, metadata, strict, missing,
                              unexpected, errors):
        contract = state.get(prefix + "_reciprocal_effect_contract")
        if contract is not None:
            if contract.ndim != 1 or contract.dtype != torch.uint8:
                raise ValueError("Invalid action-effect configuration")
            saved = json.loads(bytes(contract.cpu().tolist()))
            if (not isinstance(saved, dict) or saved.get("W_only_matched_control", False)
                    or any(saved.get(k) != v for k, v in self.config.items())):
                raise ValueError("Reciprocal-Effect checkpoint contract mismatch")
            # Older checkpoints include extra descriptions in this buffer.
            self._reciprocal_effect_contract.resize_(contract.shape)
        super()._load_from_state_dict(
            state, prefix, metadata, strict, missing, unexpected, errors)

    def append(self, action_expert, pre):
        tokens = pre["tokens"]
        batch, length, dim = tokens.shape
        out = dict(pre)
        out["meta"] = dict(pre["meta"], native_action_length=length,
                           reciprocal_effect=self.effect_tokens)
        out["tokens"] = torch.cat((tokens,
            self.token_queries.to(tokens).expand(batch, -1, -1)), dim=1)
        indices = torch.tensor([offset - 1 for offset in OFFSETS],
                               device=pre["freqs"].device)
        freqs = action_expert.freqs.to(pre["freqs"].device).index_select(0, indices)
        freqs = freqs.view(self.effect_tokens, 1, -1)
        out["freqs"] = torch.cat((pre["freqs"], freqs), dim=0)
        original = pre["t_mod"]
        if original.ndim == 3:
            original = original[:, None].expand(-1, length, -1, -1)
        if original.shape != (batch, length, 6, dim):
            raise ValueError(f"Unexpected action time modulation {tuple(original.shape)}")
        out["t_mod"] = torch.cat((original,
            original[:, :1].expand(-1, self.effect_tokens, -1, -1)), dim=1)
        out["context_mask"] = torch.cat((pre["context_mask"],
            pre["context_mask"][:, :1].expand(-1, self.effect_tokens, -1)), dim=1)
        return out

    def layer_gate(self, layer_idx, kind):
        if layer_idx < self.bridge_start:
            return None
        index = layer_idx - self.bridge_start
        if kind == "video":
            return self.video_max_gate * torch.tanh(self.video_raw_gates[index])
        if kind == "action":
            return self.action_max_gate * torch.tanh(self.action_raw_gates[index])
        raise ValueError(f"Unknown bridge kind {kind}")

    @staticmethod
    def noise_gate(action_timestep, dtype, device):
        if action_timestep is None or action_timestep.ndim != 1:
            raise ValueError("Reciprocal-Effect requires per-sample 1D action timestep")
        gate = (1.0 - (action_timestep.float() / 1000.0).clamp(0.0, 1.0)).square()
        return gate.to(device=device, dtype=dtype).view(-1, 1, 1)

    def source_gates(self):
        raw = self.visual_source_raw_gates.float().clamp_min(0.)
        weights=torch.stack((raw[:,0],torch.ones_like(raw[:,0]),raw[:,1]),dim=-1)
        return weights / weights.sum(-1,keepdim=True)

    @torch.no_grad()
    def project_source_gates(self):
        self.visual_source_raw_gates.clamp_(min=0.)

    def source_modules(self, source):
        if source == 'W': return self.visual_memory, self.visual_attention
        return self.visual_memories[source], self.visual_attentions[source]

    def representations(self, action_tokens, visual_tokens, future_padding=None):
        if not isinstance(visual_tokens, dict) or set(visual_tokens) != {"C", "W", "F"}:
            raise ValueError("C/W/F readout requires all three explicit source groups")
        if action_tokens.ndim != 3 or action_tokens.shape[1] != self.effect_tokens:
            raise ValueError("Action-effect token shape mismatch")
        for name, source in visual_tokens.items():
            if (source.ndim != 3 or source.shape[0] != action_tokens.shape[0]
                    or source.shape[1] < 1 or source.shape[2] != self.config["video_hidden"]):
                raise ValueError(f"Invalid {name} visual source shape")
        dtype = self.token_queries.dtype
        low_precision = dtype in (torch.bfloat16, torch.float16)
        with torch.autocast(action_tokens.device.type,
                            dtype=dtype if low_precision else torch.bfloat16,
                            enabled=low_precision):
            action = self.action_projection(action_tokens)
            query = (self.visual_queries + self.visual_time_encoding).to(action)
            query = query.unsqueeze(0).expand(action.shape[0], -1, -1)
            reads = []
            for name in ("C", "W", "F"):
                # Detach the input so the readout still learns.
                mapping, attention = self.source_modules(name)
                memory = mapping(visual_tokens[name].detach())
                read, _ = attention(query, memory, memory,
                    key_padding_mask=future_padding if name == "F" else None,
                    need_weights=False)
                reads.append(read)
            reads = torch.stack(reads, dim=2)  # B, offset, source, feature
            weights = self.source_gates()
            read = (reads.float() * weights[None, :, :, None]).sum(2).to(query.dtype)
            visual = query + read
        with torch.no_grad():
            ablated = weights.clone(); ablated[:,2]=0.
            ablated=ablated/ablated.sum(-1,keepdim=True).clamp_min(1e-12)
            without_f = query + (reads.float()*ablated[None,:,:,None]).sum(2).to(query.dtype)
            relative = ((visual.float() - without_f).norm(dim=-1)
                        / visual.float().norm(dim=-1).clamp_min(1e-6)).mean()
            cosine = (1.0 - torch.nn.functional.cosine_similarity(
                visual.float(), without_f, dim=-1, eps=1e-6)).mean()
            self.last_visual_diagnostics = dict(
                gate_weights=weights.detach(), f_relative_l2_without_F=relative.detach(),
                f_cosine_distance_without_F=cosine.detach(),
                source_lengths=[visual_tokens[k].shape[1] for k in ("C", "W", "F")])
        return action, visual

    @staticmethod
    def _regression(prediction, truth, valid):
        from torch.nn import functional as F
        truth = truth.detach().to(prediction.device, dtype=torch.float32)
        valid = valid.detach().to(prediction.device, dtype=torch.bool)
        if prediction.shape != truth.shape or valid.shape != truth.shape[:2]:
            raise ValueError("Reciprocal target shape mismatch")
        if not torch.isfinite(truth[valid]).all():
            raise ValueError("Nonfinite valid reciprocal target")
        mask = valid
        while mask.ndim < prediction.ndim:
            mask = mask.unsqueeze(-1)
        mask = mask.expand_as(prediction)
        with torch.autocast(prediction.device.type, enabled=False):
            error = F.smooth_l1_loss(
                torch.where(mask, prediction.float(), 0.0),
                torch.where(mask, truth, 0.0), reduction="none")
            denominator = mask.flatten(1).sum(1).clamp_min(1)
            return (error.flatten(1).sum(1) / denominator).mean()

    def loss(self, action_tokens, visual_tokens, sample):
        from torch.nn import functional as F
        padding = future_key_padding(visual_tokens, sample['image_is_pad'])
        action, visual = self.representations(action_tokens, visual_tokens, padding)
        dtype = self.token_queries.dtype
        low_precision = dtype in (torch.bfloat16, torch.float16)
        with torch.autocast(action.device.type,
                            dtype=dtype if low_precision else torch.bfloat16,
                            enabled=low_precision):
            action_pose = self.shared_pose_head(action)
            visual_pose = self.shared_pose_head(visual)
            action_gripper = self.shared_gripper_head(action).squeeze(-1).sigmoid() * 1.05
            visual_gripper = self.shared_gripper_head(visual).squeeze(-1).sigmoid() * 1.05

        target = sample["trajectory_targets"]
        action_pad = sample["action_is_pad"].detach().to(action.device)
        proprio_pad = sample["proprio_is_pad"].detach().to(action.device)
        image_pad = sample["image_is_pad"].detach().to(action.device)
        if action_pad.dtype != torch.bool or action_pad.shape != (len(action), 32):
            raise ValueError("Expected bool [B,32] action padding")
        if image_pad.dtype != torch.bool or image_pad.shape != (len(action), 9):
            raise ValueError("Expected bool [B,9] image padding")
        if proprio_pad.dtype != torch.bool:
            raise ValueError("Expected bool proprio padding")
        base_valid = (action_pad.long().cumsum(1)[:, 3::4] == 0)
        base_valid = (base_valid & ~proprio_pad[:, 0, None]
                      & ~image_pad[:, 1:] & ~image_pad[:, :1])
        pose_valid = base_valid & target["world_pose_valid"].detach().to(
            action.device, dtype=torch.bool)
        gripper_valid = base_valid & target["gripper_valid"].detach().to(
            action.device, dtype=torch.bool)
        pose_target = target["world_pose"]
        gripper_target = target["gripper"]

        result = {
            "loss_action_effect_pose": 0.5 * self.pose_weight * self._regression(
                action_pose, pose_target, pose_valid),
            "loss_visual_effect_pose": 0.5 * self.pose_weight * self._regression(
                visual_pose, pose_target, pose_valid),
            "loss_action_effect_gripper": 0.5 * self.gripper_weight * self._regression(
                action_gripper, gripper_target, gripper_valid),
            "loss_visual_effect_gripper": 0.5 * self.gripper_weight * self._regression(
                visual_gripper, gripper_target, gripper_valid),
        }
        alignment_valid = pose_valid & gripper_valid
        with torch.autocast(action.device.type, enabled=False):
            error = 1.0 - F.cosine_similarity(
                action.float(), visual.detach().float(), dim=-1, eps=1e-6)
            error = torch.where(alignment_valid, error, 0.0)
            result["loss_effect_alignment"] = self.alignment_weight * (
                error.sum(1) / alignment_valid.sum(1).clamp_min(1)).mean()
        return result


def _reciprocal_mot_forward(mot, module, state, embeds_all, attention_mask,
                            freqs_all, context_all, t_mod_all,
                            capture_layer_idx=None, capture_experts=("video",)):
    """MoT.forward with isolated late ActionEffect->video/action edges."""
    if capture_layer_idx is not None and not 0 <= capture_layer_idx < mot.num_layers:
        raise ValueError("capture_layer_idx out of range")
    tokens_all = {key: value for key, value in embeds_all.items()}
    video_length = tokens_all["video"].shape[1]
    action_length = tokens_all["action"].shape[1]
    n = int(state["tokens_per_frame"])
    real_video = video_length - n
    effect_start = action_length - module.effect_tokens
    captured = {}
    noise_gate = module.noise_gate(
        state["action_timestep"], tokens_all["action"].dtype,
        tokens_all["action"].device)

    for layer_idx in range(mot.num_layers):
        q_chunks, k_chunks, v_chunks, lengths = [], [], [], []
        cache = {}
        for name in mot.expert_order:
            expert = mot.mixtures[name]
            block = expert.blocks[layer_idx]
            values = mot._build_expert_attention_io(
                expert=expert, block=block, x=tokens_all[name],
                freqs=freqs_all[name], t_mod=t_mod_all[name])
            q, key, value, residual, gate_msa, shift_mlp, scale_mlp, gate_mlp, checkpoint = values
            q_chunks.append(q); k_chunks.append(key); v_chunks.append(value)
            lengths.append(tokens_all[name].shape[1])
            cache[name] = dict(block=block, residual_x=residual, gate_msa=gate_msa,
                shift_mlp=shift_mlp, scale_mlp=scale_mlp, gate_mlp=gate_mlp,
                use_gradient_checkpointing=checkpoint)
        q_cat = torch.cat(q_chunks, dim=1)
        k_cat = torch.cat(k_chunks, dim=1)
        v_cat = torch.cat(v_chunks, dim=1)
        if attention_mask.shape != (q_cat.shape[1], q_cat.shape[1]):
            raise ValueError("Reciprocal attention mask length mismatch")
        video_index = mot.expert_order.index("video")
        action_index = mot.expert_order.index("action")
        # Separate queries preserve the BF16 attention shape.
        base_q = torch.cat((q_chunks[video_index],
                            q_chunks[action_index][:, :effect_start]), dim=1)
        base_k = torch.cat((k_chunks[video_index],
                            k_chunks[action_index][:, :effect_start]), dim=1)
        base_v = torch.cat((v_chunks[video_index],
                            v_chunks[action_index][:, :effect_start]), dim=1)
        base_indices = torch.cat((
            torch.arange(video_length, device=attention_mask.device),
            torch.arange(video_length, video_length + effect_start,
                         device=attention_mask.device)))
        base_mask = attention_mask.index_select(0, base_indices).index_select(1, base_indices)
        base_mixed = mot._mixed_attention(
            q_cat=base_q, k_cat=base_k, v_cat=base_v, attention_mask=base_mask)
        effect_row = video_length + effect_start
        effect_mixed = mot._mixed_attention(
            q_cat=q_chunks[action_index][:, effect_start:], k_cat=k_cat, v_cat=v_cat,
            attention_mask=attention_mask[effect_row:effect_row + module.effect_tokens])
        mixed = torch.cat((base_mixed[:, :video_length],
                           base_mixed[:, video_length:], effect_mixed), dim=1)
        effect_k = scale_gradient(
            k_chunks[action_index][:, effect_start:], module.bridge_gradient_scale)
        effect_v = scale_gradient(
            v_chunks[action_index][:, effect_start:], module.bridge_gradient_scale)

        video_gate = module.layer_gate(layer_idx, "video")
        if video_gate is not None and real_video > n:
            video_q = q_chunks[video_index][:, n:real_video]
            bridge = mot._mixed_attention(
                q_cat=video_q, k_cat=effect_k, v_cat=effect_v,
                attention_mask=torch.ones(video_q.shape[1], module.effect_tokens,
                                          dtype=torch.bool, device=video_q.device))
            mixed = mixed.clone()
            mixed[:, n:real_video] += bridge * noise_gate * video_gate

        action_gate = module.layer_gate(layer_idx, "action")
        if action_gate is not None:
            action_q = q_chunks[action_index][:, :effect_start]
            feedback = mot._mixed_attention(
                q_cat=action_q, k_cat=effect_k, v_cat=effect_v,
                attention_mask=torch.ones(action_q.shape[1], module.effect_tokens,
                                          dtype=torch.bool, device=action_q.device))
            if video_gate is None:
                mixed = mixed.clone()
            action_begin = video_length
            mixed[:, action_begin:action_begin + effect_start] += (
                feedback * noise_gate * action_gate)

        start = 0
        for name, length in zip(mot.expert_order, lengths):
            end = start + length
            item = cache[name]
            tokens_all[name] = mot._apply_post_with_optional_checkpoint(
                block=item["block"], residual_x=item["residual_x"],
                gate_msa=item["gate_msa"], shift_mlp=item["shift_mlp"],
                scale_mlp=item["scale_mlp"], gate_mlp=item["gate_mlp"],
                use_gradient_checkpointing=item["use_gradient_checkpointing"],
                mixed_slice=mixed[:, start:end],
                context_payload=context_all.get(name))
            start = end
        if capture_layer_idx is not None and layer_idx == capture_layer_idx:
            captured = {name: tokens_all[name] for name in capture_experts
                        if name in tokens_all}
    return (tokens_all, captured) if capture_layer_idx is not None else tokens_all


def _reciprocal_action_cache_forward(mot, module, state, action_tokens,
        action_freqs, action_t_mod, action_context_payload, video_kv_cache,
        attention_mask, video_seq_len):
    """Cached action inference with the same late effect-to-action feedback."""
    if len(video_kv_cache) != mot.num_layers:
        raise ValueError("Video cache layer count mismatch")
    action_seq_len = int(action_tokens.shape[1])
    total = int(video_seq_len) + action_seq_len
    if attention_mask.shape != (total, total):
        raise ValueError("Cached reciprocal mask length mismatch")
    action_mask = attention_mask[video_seq_len:, :]
    effect_start = action_seq_len - module.effect_tokens
    if effect_start < 1:
        raise ValueError("Cached action sequence lacks Effect tokens")
    noise_gate = module.noise_gate(
        state["action_timestep"], action_tokens.dtype, action_tokens.device)
    expert = mot.mixtures["action"]
    x = action_tokens
    for layer_idx in range(mot.num_layers):
        block = expert.blocks[layer_idx]
        values = mot._build_expert_attention_io(
            expert=expert, block=block, x=x,
            freqs=action_freqs, t_mod=action_t_mod)
        q, key, value, residual, gate_msa, shift_mlp, scale_mlp, gate_mlp, checkpoint = values
        layer_cache = video_kv_cache[layer_idx]
        k_video, v_video = layer_cache["k"], layer_cache["v"]
        if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
            raise ValueError("Cached video length mismatch")
        base_k = torch.cat((k_video, key[:, :effect_start]), dim=1)
        base_v = torch.cat((v_video, value[:, :effect_start]), dim=1)
        noisy_mixed = mot._mixed_attention(
            q_cat=q[:, :effect_start], k_cat=base_k, v_cat=base_v,
            attention_mask=action_mask[:effect_start, :video_seq_len + effect_start])
        full_k = torch.cat((k_video, key), dim=1)
        full_v = torch.cat((v_video, value), dim=1)
        effect_mixed = mot._mixed_attention(
            q_cat=q[:, effect_start:], k_cat=full_k, v_cat=full_v,
            attention_mask=action_mask[effect_start:])
        mixed = torch.cat((noisy_mixed, effect_mixed), dim=1)
        gate = module.layer_gate(layer_idx, "action")
        if gate is not None:
            effect_k = scale_gradient(key[:, effect_start:], module.bridge_gradient_scale)
            effect_v = scale_gradient(value[:, effect_start:], module.bridge_gradient_scale)
            feedback = mot._mixed_attention(
                q_cat=q[:, :effect_start], k_cat=effect_k, v_cat=effect_v,
                attention_mask=torch.ones(effect_start, module.effect_tokens,
                                          dtype=torch.bool, device=q.device))
            mixed = mixed.clone()
            mixed[:, :effect_start] += feedback * noise_gate * gate
        x = mot._apply_post_with_optional_checkpoint(
            block=block, residual_x=residual, gate_msa=gate_msa,
            shift_mlp=shift_mlp, scale_mlp=scale_mlp, gate_mlp=gate_mlp,
            use_gradient_checkpointing=checkpoint, mixed_slice=mixed,
            context_payload=action_context_payload)
    return x


def install(model, *, pose_weight, gripper_weight, alignment_weight,
            effect_width, effect_heads, world_pose_contract, geometry_contract,
            bridge_layers, video_max_gate, action_max_gate,
            bridge_gradient_scale, seed=42, visual_source_readout="cwf_independent_detach_zero"):
    from fastwam.models.wan22.native_delta import native_attention_mask
    native = model.video_expert.native_delta
    action = model.action_expert
    if (hasattr(action, "native_action_delta")
            or hasattr(action, "ordered_action_effect")
            or hasattr(action, "reciprocal_effect")):
        raise ValueError("Do not stack Action-Effect modules")
    if not hasattr(native, "trajectory_aux") or native.trajectory_aux.condition is not None:
        raise ValueError("Action-effect tokens require the world-change motion head without Gaussian conditioning")
    if model.video_expert.action_conditioned:
        raise ValueError("No clean GT action may enter video conditioning")
    n = int(native.grid[0] * native.grid[1])
    old_mask = model._build_mot_attention_mask
    if not torch.equal(old_mask(4*n, 32, n, torch.device("cpu")),
                       native_attention_mask(4*n, 32, n, torch.device("cpu"))):
        raise ValueError("Unexpected base attention contract")
    module = ReciprocalActionEffect(
        action.hidden_dim, model.video_expert.hidden_dim, model.mot.num_layers,
        pose_weight=pose_weight, gripper_weight=gripper_weight,
        alignment_weight=alignment_weight, effect_width=effect_width,
        effect_heads=effect_heads, world_pose_contract=world_pose_contract,
        geometry_contract=geometry_contract, bridge_layers=bridge_layers,
        video_max_gate=video_max_gate, action_max_gate=action_max_gate,
        bridge_gradient_scale=bridge_gradient_scale, seed=seed,
        visual_source_readout=visual_source_readout).to(
            device=model.device, dtype=model.torch_dtype)
    action.reciprocal_effect = module
    old_pre, old_post = action.pre_dit, action.post_dit
    old_losses, old_training, old_infer = native.losses, model.training_loss, model.infer_action
    old_mot_forward = model.mot.forward
    state = dict(training=False, action_inference=False, effect=None,
                 action_timestep=None, tokens_per_frame=n)
    model.reciprocal_effect_debug = None
    model.reciprocal_effect_debug_enabled = False

    def pre(this, *args, **kwargs):
        result = old_pre(*args, **kwargs)
        timestep = kwargs.get("timestep", args[1] if len(args) > 1 else None)
        if timestep is None:
            raise ValueError("Unable to capture action timestep")
        state["action_timestep"] = timestep
        return module.append(action, result)

    def post(this, tokens, pre_state):
        length = pre_state["meta"].get("native_action_length")
        if length is None or tokens.shape[1] != length + module.effect_tokens:
            raise ValueError("Reciprocal Effect output token length mismatch")
        effect = tokens[:, length:]
        if state["training"]:
            state["effect"] = effect
        if model.reciprocal_effect_debug_enabled:
            model.reciprocal_effect_debug = effect
        return old_post(tokens[:, :length], pre_state)

    def mask(this, video_seq_len, action_seq_len, video_tokens_per_frame, device):
        if video_tokens_per_frame != n:
            raise ValueError("Unexpected video grid")
        effective = int(action_seq_len) + (
            module.effect_tokens if state["action_inference"] else 0)
        return reciprocal_attention_mask(
            video_seq_len, effective, n, module.effect_tokens, device)

    def mot_forward(this, *args, **kwargs):
        return _reciprocal_mot_forward(this, module, state, *args, **kwargs)

    def cache_forward(this, *args, **kwargs):
        return _reciprocal_action_cache_forward(this, module, state, *args, **kwargs)

    def losses(this, output_tokens, current_tokens, latents, sample, temporal_factor):
        result = old_losses(output_tokens, current_tokens, latents, sample, temporal_factor)
        if not state["training"] or state["effect"] is None:
            raise RuntimeError("Reciprocal Action-Effect readout missing")
        if output_tokens.shape[1] < 3*n or output_tokens.shape[1] % n:
            raise ValueError("Training C/W/F layout lacks future video tokens")
        sources = {"C": output_tokens[:, :n], "W": output_tokens[:, -n:],
                   "F": output_tokens[:, n:-n]}
        result.update(module.loss(state["effect"], sources, sample))
        return result

    def training(this, *args, **kwargs):
        if state["training"] or state["action_inference"]:
            raise RuntimeError("Reentrant Reciprocal-Effect training")
        state["training"] = True
        state["effect"] = state["action_timestep"] = None
        try:
            return old_training(*args, **kwargs)
        finally:
            state["training"] = False
            state["effect"] = state["action_timestep"] = None

    def infer(this, *args, **kwargs):
        if state["training"] or state["action_inference"]:
            raise RuntimeError("Reentrant reciprocal action inference")
        state["action_inference"] = True
        state["action_timestep"] = None
        try:
            return old_infer(*args, **kwargs)
        finally:
            state["action_inference"] = False
            state["action_timestep"] = None

    action.pre_dit = types.MethodType(pre, action)
    action.post_dit = types.MethodType(post, action)
    model._build_mot_attention_mask = types.MethodType(mask, model)
    model.mot.forward = types.MethodType(mot_forward, model.mot)
    model.mot.forward_action_with_video_cache = types.MethodType(cache_forward, model.mot)
    native.losses = types.MethodType(losses, native)
    model.training_loss = types.MethodType(training, model)
    model.infer_action = types.MethodType(infer, model)
    return model
