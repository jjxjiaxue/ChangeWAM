# 4D-WAM + ChangeWAM on LIBERO

We trained this policy on LIBERO and evaluated the same checkpoint on
LIBERO-Plus and LIBERO-Pro without further fine-tuning.

- File: `weights/changewam_libero.safetensors`.
- Model configuration: `configs/libero.json`.
- Normalization: `configs/libero_stats.json`.
- Inputs: current front/wrist RGB, robot state, and language instruction.
- Output: 32 seven-dimensional LIBERO actions, replanning every 10 actions.
- Action inference: 10 denoising steps, without future-video generation.
- The checkpoint contains the trained policy and prediction heads. Supply
  the frozen VAE and text encoder separately.

## Evaluation

Both benchmarks use seed 42, 30 settling steps, and the action inference
settings above. See the [evaluation guide](docs/EVALUATION.md) for commands
and the [validation notes](validation/README.md) for benchmark records and export checks.

### LIBERO-Plus

| Suite | Successes | Cases | Success rate (%) |
|---|---:|---:|---:|
| Spatial | 2,137 | 2,402 | 88.97 |
| Object | 2,239 | 2,518 | 88.92 |
| Goal | 1,809 | 2,591 | 69.82 |
| Long | 1,846 | 2,519 | 73.28 |
| Average | | | **80.25** |

We give each suite equal weight across 10,030 cases. The policy has up to
400 steps for Spatial, Object, and Goal, and 700 for Long.

### LIBERO-Pro

| Shift | Successes | Trials | Success rate (%) |
|---|---:|---:|---:|
| Object | 1,693 | 2,000 | 84.65 |
| Position | 44 | 2,000 | 2.20 |
| Semantic | 1,930 | 2,000 | 96.50 |
| Task | 461 | 2,000 | 23.05 |
| **Overall** | **4,128** | **8,000** | **51.60** |

The evaluator uses the [LIBERO-Pro code](https://github.com/Zxy-MLlab/LIBERO-PRO/tree/eafdb809426b13153aa1e4c42d6601844217dfec)
and [task data](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/tree/c86fc3b8293185a6f373677018ff3e37f8391602)
linked here. We average the success rates of 160 task variants, each evaluated from 50
initial states. This four-category protocol excludes Environment. Each trial
uses the instruction in its task file. The step limits for Spatial, Object,
Goal, and Long are 220, 280, 300, and 520, respectively.

## Scope

The action format, camera layout and normalization are specific to LIBERO.
Using the checkpoint on another robot requires an appropriate adaptation.
