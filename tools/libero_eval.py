"""Shared setup and closed-loop control for the two LIBERO benchmarks."""
import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from changewam import LiberoPolicy, build_model, load_checkpoint


def arguments(description, *, pro=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/libero.json")
    parser.add_argument("--stats", default="configs/libero_stats.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vae", required=True)
    parser.add_argument("--wan", required=True, help="Wan directory containing the UMT5 encoder")
    parser.add_argument("--tokenizer", required=True, help="Wan2.1 directory containing google/umt5-xxl")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--max-cases", type=int, help="Limit episodes per worker for a smoke test")
    if pro:
        parser.add_argument("--pro-root", required=True, type=Path, help="LIBERO-Pro repository root")
        parser.add_argument("--data-root", required=True, type=Path, help="Directory with bddl_files and init_files")
    args = parser.parse_args()
    if not 0 <= args.rank < args.world_size:
        parser.error("Require 0 <= rank < world-size")
    if args.max_cases is not None and args.max_cases < 1:
        parser.error("--max-cases must be positive")
    os.environ.setdefault("MUJOCO_GL", "egl")
    return args


def seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def load_policy(args):
    seed()
    torch.set_num_threads(4)
    digest = hashlib.sha256()
    with Path(args.checkpoint).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    identity = {
        "checkpoint_sha256": digest.hexdigest(),
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "stats_sha256": hashlib.sha256(Path(args.stats).read_bytes()).hexdigest(),
        "protocol": "H32/R10/denoise10/seed42/warmup30",
    }
    model = build_model(args.config, vae_path=args.vae, model_id=args.wan,
                        tokenizer_model_id=args.tokenizer, load_text_encoder=True)
    load_checkpoint(model, args.checkpoint)
    return LiberoPolicy(model, args.stats), identity


def rollout(env, initial_state, instruction, policy, limit):
    env.seed(42)
    env.reset()
    obs = env.set_init_state(initial_state)
    for _ in range(30):
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    commands = deque()
    for step in range(1, limit + 1):
        if not commands:
            commands.extend(policy.predict(obs, instruction)[:10].tolist())
        obs, _, done, _ = env.step(commands.popleft())
        if done:
            return True, step
    return False, limit


def completed(path, expected):
    if not path.exists():
        return False
    result = json.loads(path.read_text())
    if (result.get("complete") is not True or result.get("successes") not in (0, 1)
            or any(result.get(k) != v for k, v in expected.items())):
        raise ValueError(f"Existing incompatible result: {path}")
    return True


def record(path, case, success, steps):
    result = dict(case, complete=True, successes=int(success), steps=steps)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result), flush=True)
