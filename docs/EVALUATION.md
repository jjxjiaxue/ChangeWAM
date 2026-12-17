# Evaluating ChangeWAM

Follow [Getting started](../README.md#getting-started) to install the policy
and download the checkpoint. Run the commands below from the ChangeWAM
repository root. Replace the example paths with your local paths.

Both benchmarks import a package named `libero`. Use separate environments
or start each evaluator in a fresh process with its own benchmark paths.
We tested with Python 3.11, NumPy 1.26.4, MuJoCo 3.3.2, robosuite 1.4.0,
Gym 0.25.2, BDDL 1.0.1, and EGL rendering.

Add `--max-cases 1` to either evaluation command for a single episode.
Run the same command without that flag to continue with the remaining cases.

## LIBERO-Plus

1. Install [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182)
   and its extra dependencies, including ImageMagick.
2. Extract [the benchmark assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus)
   under `LIBERO-plus/libero/libero/` following the benchmark instructions.
   Check that the benchmark configuration points to this installation.
   If you use a custom configuration, set `LIBERO_CONFIG_PATH` to the
   directory containing its `config.yaml`.

```bash
CUDA_VISIBLE_DEVICES=0 python tools/eval_libero_plus.py \
  --checkpoint weights/changewam_libero.safetensors \
  --vae /path/to/Wan2.2_VAE.safetensors \
  --wan /path/to/Wan2.2-TI2V-5B \
  --tokenizer /path/to/Wan2.1-T2V-1.3B \
  --output outputs/libero_plus

python tools/summarize_eval.py outputs/libero_plus --benchmark plus
```

The evaluator checks the suite sizes before loading the policy. The overall
score averages the success rates of Spatial, Object, Goal, and Long equally
across 10,030 cases.

## LIBERO-Pro

1. Install the simulator dependencies from [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO/tree/eafdb809426b13153aa1e4c42d6601844217dfec).
   Set `--pro-root` to the repository directory containing `libero/libero/assets/`.
2. Download the [task definitions and initial states](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/tree/c86fc3b8293185a6f373677018ff3e37f8391602).
   Set `--data-root` to the parent of `bddl_files/` and `init_files/`.
   The evaluator verifies the files against this revision and writes a
   worker-specific configuration under the output directory. Your existing
   LIBERO configuration stays unchanged.

```bash
hf download zhouxueyang/LIBERO-Pro --repo-type dataset \
  --revision c86fc3b8293185a6f373677018ff3e37f8391602 \
  --include 'bddl_files/*' --include 'init_files/*' --local-dir data/libero_pro

CUDA_VISIBLE_DEVICES=0 python tools/eval_libero_pro.py \
  --pro-root /path/to/LIBERO-PRO \
  --data-root data/libero_pro \
  --checkpoint weights/changewam_libero.safetensors \
  --vae /path/to/Wan2.2_VAE.safetensors \
  --wan /path/to/Wan2.2-TI2V-5B \
  --tokenizer /path/to/Wan2.1-T2V-1.3B \
  --output outputs/libero_pro

python tools/summarize_eval.py outputs/libero_pro --benchmark pro
```

We evaluate Object, Position, Semantic, and Task shifts, excluding Environment.
Each of 160 variants uses its own BDDL instruction and 50 initial states,
for 8,000 trials. All four categories have equal weight.

## Parallel evaluation and resuming

Launch one process per GPU. Give each process a distinct `CUDA_VISIBLE_DEVICES`
value and a unique `--rank` from zero to `--world-size` minus one. Use the same
`--world-size` and output directory across workers for that benchmark.

Each worker writes a JSON record after every completed episode. On restart,
the evaluator skips compatible records. Use a fresh output directory when
changing checkpoints, configurations, or benchmarks. The summary reports
progress by suite or category and returns an overall score once all expected
episodes have finished.

See the [model card](../MODEL_CARD.md#evaluation) for episode limits and
the [validation notes](../validation/README.md) for the recorded results.
