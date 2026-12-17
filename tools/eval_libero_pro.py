"""Evaluate the four LIBERO-Pro categories in the ChangeWAM protocol."""
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import torch

from libero_eval import arguments, completed, load_policy, record, rollout, seed

SHIFTS = ("object", "swap", "lan", "task")
LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
# Hash of the ordered task-to-file digest map for the data revision in MODEL_CARD.md.
ASSETS_SHA256 = "bebd2c8f310e9feee2861657c995b6bebbd8d14ffe51e31844a8b921e09e2dd4"


def setup(args):
    repo, data = args.pro_root.resolve(), args.data_root.resolve()
    lib = repo / "libero/libero"
    paths = {"benchmark_root": lib, "assets": lib / "assets", "datasets": data,
             "bddl_files": data / "bddl_files", "init_states": data / "init_files"}
    for path in paths.values():
        if not path.is_dir():
            raise FileNotFoundError(path)
    # Keep the Pro configuration separate from ~/.libero and LIBERO-Plus.
    directory = args.output.resolve() / ".libero" / f"rank_{args.rank}"
    directory.mkdir(exist_ok=True, parents=True)
    config = directory / "config.yaml"
    settings = {k: str(v) for k, v in paths.items()}
    if config.exists():
        if json.loads(config.read_text()) != settings:
            raise ValueError(f"Existing LIBERO-Pro paths differ in {config}")
    else:
        with config.open("x") as stream:
            json.dump(settings, stream, indent=2)
    os.environ["LIBERO_CONFIG_PATH"] = str(directory)
    sys.path.insert(0, str(repo))
    from libero.libero import benchmark, get_libero_path
    if (not Path(benchmark.__file__).resolve().is_relative_to(lib.resolve())
            or Path(get_libero_path("init_states")).resolve() != paths["init_states"]):
        raise RuntimeError("Wrong LIBERO package or data. Check --pro-root and --data-root.")
    return benchmark.get_benchmark_dict()


def tasks(registry, data):
    variants, digests = {}, {}
    for shift in SHIFTS:
        for suite in LIMITS:
            key = f"{suite}_{shift}"
            group = registry[key]()
            if group.n_tasks != 10:
                raise ValueError(f"Expected 10 variants in {key}")
            for i in range(10):
                task = group.get_task(i)
                bddl = data / "bddl_files" / task.problem_folder / task.bddl_file
                initial = data / "init_files" / task.problem_folder / task.init_states_file
                hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (bddl, initial)]
                digests[f"{key}/{i}"] = hashes
                variants[shift, suite, i] = (bddl, initial, hashes[1])
    if hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest() != ASSETS_SHA256:
        raise ValueError("LIBERO-Pro task files or initial states differ from the reference revision")
    return variants


def cases():
    # Interleave suites and shifts to balance the long trials across workers.
    pairs = [(shift, suite) for shift in SHIFTS for suite in LIMITS]
    for trial in range(50):
        for i in range(10):
            offset = (trial + i) % len(pairs)
            for shift, suite in pairs[offset:] + pairs[:offset]:
                yield shift, suite, i, trial


@lru_cache(maxsize=160)
def states(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Initial states changed during evaluation: {path}")
    # The published states are legacy NumPy pickles. Load only byte-verified data.
    initial = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    if len(initial) < 50 or not np.isfinite(np.asarray(initial[:50])).all():
        raise ValueError(f"Invalid initial states: {path}")
    return initial[:50]


def instruction(bddl):
    # A semantic perturbation can change the instruction without changing the filename.
    match = re.search(r"\(:language\s+(.*?)\)", bddl.read_text(), re.S)
    if not match or not match.group(1).strip():
        raise ValueError(f"Missing language instruction: {bddl}")
    return " ".join(match.group(1).split()).lower()


def main():
    args = arguments(__doc__, pro=True)
    registry = setup(args)
    variants = tasks(registry, args.data_root.resolve())
    from libero.libero.envs import OffScreenRenderEnv
    policy, identity = load_policy(args)
    identity.update(benchmark="LIBERO-Pro", assets_sha256=ASSETS_SHA256, limits=LIMITS)
    shard = list(cases())[args.rank::args.world_size]
    for shift, suite, i, trial in shard[:args.max_cases]:
        path = args.output / f"{suite}_{shift}" / f"task_{i:02d}_trial_{trial:02d}.json"
        case = dict(category=shift, suite=suite, task_id=i, trial=trial, episodes=1, identity=identity)
        if completed(path, case):
            continue
        bddl, initial, digest = variants[shift, suite, i]
        state = states(initial, digest)[trial]
        text = instruction(bddl)
        seed()
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256,
                                  camera_widths=256, render_gpu_device_id=0)
        try:
            if " ".join(env.language_instruction.split()) != text:
                raise ValueError(f"Simulator instruction does not match {bddl}")
            success, steps = rollout(env, state, text, policy, LIMITS[suite])
        finally:
            env.close()
        record(path, case, success, steps)


if __name__ == "__main__":
    main()
