"""Construct the trained architecture without importing dataset/cluster code."""
import copy
import json
from pathlib import Path
import torch
from torch import nn

COMPONENTS = ("mot", "proprio_encoder", "trace_proj", "align_repr_proj")


def build_model(config, *, vae_path, device="cuda:0", training=False,
                model_id="Wan-AI/Wan2.2-TI2V-5B",
                tokenizer_model_id="Wan-AI/Wan2.1-T2V-1.3B",
                load_text_encoder=False, initialize_backbone=False,
                action_dit_pretrained_path=None):
    from fastwam.models.wan22.fastwam import FastWAM
    from .motion import install_pose_only
    from .action_aux import install_action_aux
    from .effects import install
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text())
    cfg = copy.deepcopy(config)
    for key in ("video_dit_config", "action_dit_config"):
        cfg[key]["use_gradient_checkpointing"] = bool(training)
    video, action = cfg["video_scheduler"], cfg["action_scheduler"]
    model = FastWAM.from_wan22_pretrained(
        device=device, torch_dtype=torch.bfloat16,
        model_id=model_id, tokenizer_model_id=tokenizer_model_id,
        vae_path=str(vae_path), tokenizer_max_len=cfg["tokenizer_max_len"],
        load_text_encoder=load_text_encoder, proprio_dim=cfg["proprio_dim"],
        redirect_common_files=cfg["redirect_common_files"],
        video_dit_config=cfg["video_dit_config"], action_dit_config=cfg["action_dit_config"],
        action_dit_pretrained_path=action_dit_pretrained_path if initialize_backbone else None,
        skip_dit_load_from_pretrain=not initialize_backbone,
        mot_checkpoint_mixed_attn=bool(training), traceanything_config=None,
        video_train_shift=video["train_shift"], video_infer_shift=video["infer_shift"],
        video_num_train_timesteps=video["num_train_timesteps"],
        action_train_shift=action["train_shift"], action_infer_shift=action["infer_shift"],
        action_num_train_timesteps=action["num_train_timesteps"],
        loss_lambda_video=cfg["loss"].get("lambda_video", 1.0),
        loss_lambda_action=cfg["loss"].get("lambda_action", 1.0))
    trace = cfg["traceanything"]
    hidden, target = cfg["video_dit_config"]["hidden_dim"], trace["alignment_target_dim"]
    # Load the saved projections without instantiating the teacher.
    model.trace_proj = nn.Sequential(nn.Linear(1024, hidden), nn.GELU(), nn.Linear(hidden, target)).to(device=device, dtype=torch.bfloat16)
    model.align_repr_proj = nn.Sequential(nn.Linear(hidden, target), nn.GELU(), nn.Linear(target, target)).to(device=device, dtype=torch.bfloat16)
    model.trace_align_layer = trace["align_layer"]
    model.trace_loss_weight = trace["loss_weight"]
    model.trace_dest_loss_enabled = trace["enable_dest_loss"]
    model.trace_motion_loss_enabled = trace["enable_motion_loss"]
    model.trace_dest_loss_weight = trace["dest_loss_weight"]
    model.trace_motion_loss_weight = trace["motion_loss_weight"]
    model.enable_native_delta(cfg["native_delta"])
    install_pose_only(model, cfg["trajectory_aux"])
    install_action_aux(model, cfg["action_aux"])
    install(model, **cfg["reciprocal_effect"])
    if cfg.get("cf_readout_fp32", False):
        effect = model.action_expert.reciprocal_effect
        effect.visual_memories.float()
        effect.visual_attentions.float()
        effect.visual_source_raw_gates = nn.Parameter(effect.visual_source_raw_gates.detach().float())
    model.requires_grad_(False)
    if training:
        from .cache import install_cache
        model.cache_calls = install_cache(model)
        for name in COMPONENTS:
            getattr(model, name).requires_grad_(True)
        model.train()
        model.vae.eval()
        if model.text_encoder is not None:
            model.text_encoder.eval()
    else:
        model.eval()
    return model


def load_checkpoint(model, path, expected_step=None):
    """Load all components strictly and optionally check the saved step."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if meta.get("architecture") != "changewam-cwf-libero-v1":
                raise ValueError("Unrecognized release checkpoint architecture")
            step = int(meta["step"]) if "step" in meta else None
            keys = set(f.keys())
            payload = {}
            for name in COMPONENTS:
                prefix = name + "."
                payload[name] = {key[len(prefix):]: f.get_tensor(key) for key in keys if key.startswith(prefix)}
            if set().union(*(set(name + "." + key for key in payload[name]) for name in COMPONENTS)) != keys:
                raise ValueError("Unexpected checkpoint components")
    else:
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        step = payload.get("step")
    if expected_step is not None and step != expected_step:
        raise ValueError(f"Expected step {expected_step}, got {step}")
    model.mot.load_state_dict(payload["mot"], strict=True)
    counts = {"mot": len(payload["mot"])}
    for name in COMPONENTS:
        if name == "mot":
            continue
        getattr(model, name).load_state_dict(payload[name], strict=True)
        counts[name] = len(payload[name])
    return {"step": step, "strict": True, "initialized_tensors": 0, "components": counts}



def save_checkpoint(model, path, step):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {name: {key: value.detach().cpu() for key, value in getattr(model, name).state_dict().items()} for name in COMPONENTS}
    payload["step"] = int(step)
    torch.save(payload, path)
