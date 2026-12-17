"""LIBERO-Plus evaluation, one process/GPU; shard by --rank/--world-size."""
from pathlib import Path

from libero_eval import arguments, completed, load_policy, record, rollout

COUNTS = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591, "libero_10": 2519}


def initial_state(suite, index):
    import numpy as np
    import torch

    # LIBERO-Plus stores simulator states as NumPy arrays. Scope the allowlist
    # to this one load instead of disabling PyTorch's weights-only loader.
    with torch.serialization.safe_globals([
        np.core.multiarray._reconstruct, np.ndarray, np.dtype,
        type(np.dtype(np.float32)), type(np.dtype(np.float64)),
    ]):
        return suite.get_task_init_states(index)[0]


def main():
    args = arguments(__doc__)
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    suites = {name: benchmark.get_benchmark_dict()[name]() for name in COUNTS}
    if any(suites[name].n_tasks != count for name, count in COUNTS.items()):
        raise ValueError("Expected the LIBERO-Plus benchmark with 10,030 cases")
    policy, identity = load_policy(args)
    cases = [(suite, i) for suite, count in COUNTS.items() for i in range(count)]
    shard = cases[args.rank::args.world_size]
    for name, i in shard[:args.max_cases]:
        path = args.output / name / f"task_{i:05d}.json"
        case = dict(suite=name, case=i, episodes=1, identity=identity)
        if completed(path, case):
            continue
        suite = suites[name]
        task = suite.get_task(i)
        initial = initial_state(suite, i)
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256,
                                  camera_widths=256, render_gpu_device_id=0)
        try:
            success, steps = rollout(env, initial, task.language, policy, 700 if name == "libero_10" else 400)
        finally:
            env.close()
        record(path, case, success, steps)


if __name__ == "__main__":
    main()
