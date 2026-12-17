# ChangeWAM: Bidirectional Change Guidance for World-Action Models

[Paper](https://arxiv.org/abs/2611.36356) · [PDF](https://arxiv.org/pdf/2611.36356) · [Checkpoints](#checkpoints) · [Evaluation](docs/EVALUATION.md) · [Citation](#citation)

This is the official repository for **ChangeWAM**. Use the checkpoints and
scripts below to run policy inference and reproduce the benchmark evaluations.
See the [paper](https://arxiv.org/pdf/2611.36356) for the method.

## Checkpoints

| Model | Training data | [LIBERO-Plus](docs/EVALUATION.md#libero-plus) | [LIBERO-Pro](docs/EVALUATION.md#libero-pro) | Download |
|---|---|---:|---:|---|
| 4D-WAM + ChangeWAM | LIBERO | **80.25%** | **51.60%** | [Hugging Face](https://huggingface.co/jjxjiaxue/ChangeWAM-LIBERO) |

Both results use the same policy trained on LIBERO. LIBERO-Plus reports
the mean success rate across four suites (10,030 cases). LIBERO-Pro covers
Object, Position, Semantic, and Task shifts (8,000 trials), excluding Environment.
See the [model card](MODEL_CARD.md#evaluation) for detailed results.

## Getting started

Use Python 3.11 with a CUDA-enabled PyTorch installation. From the repository
root, install ChangeWAM and download the checkpoint.

```bash
pip install -e . 'huggingface_hub>=1.0'
hf download jjxjiaxue/ChangeWAM-LIBERO changewam_libero.safetensors --local-dir weights
```

See [tested dependency versions](requirements-tested.txt) for our setup.
The policy also uses three frozen Wan assets.

- `Wan2.2_VAE.safetensors` from [Wan-Series-Converted-Safetensors](https://huggingface.co/DiffSynth-Studio/Wan-Series-Converted-Safetensors).
- The UMT5 encoder from [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B).
- The `google/umt5-xxl` tokenizer from [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).

See [third-party notices](THIRD_PARTY.md) for external code and assets.

## Evaluation

Choose a benchmark for simulator setup, evaluation commands, and scoring.

- [LIBERO-Plus](docs/EVALUATION.md#libero-plus) · [Evaluation script](tools/eval_libero_plus.py)
- [LIBERO-Pro](docs/EVALUATION.md#libero-pro) · [Evaluation script](tools/eval_libero_pro.py)

Run either evaluator with `--max-cases 1` to check the full policy loop on one episode.
Both support [multi-GPU evaluation and resuming](docs/EVALUATION.md#parallel-evaluation-and-resuming).

## Inference

Given a raw observation dictionary `obs` from the LIBERO simulator, predict
an action chunk for the current instruction.

```python
from changewam import build_model, load_checkpoint, LiberoPolicy

model = build_model(
    "configs/libero.json",
    vae_path="/path/to/Wan2.2_VAE.safetensors",
    model_id="/path/to/Wan2.2-TI2V-5B",
    tokenizer_model_id="/path/to/Wan2.1-T2V-1.3B",
    load_text_encoder=True,
)
load_checkpoint(model, "weights/changewam_libero.safetensors")
policy = LiberoPolicy(model, "configs/libero_stats.json")
actions = policy.predict(obs, "pick up the black bowl")
```

The policy reads `agentview_image` and
`robot0_eye_in_hand_image` (uint8 HWC RGB), `robot0_eef_pos`,
`robot0_eef_quat` (xyzw), and `robot0_gripper_qpos`.
The policy handles image rotation, resizing, camera concatenation, normalization,
and conversion to simulator actions. It returns a **32 × 7** action chunk.
Execute the first **10** commands before replanning.

For cached text, omit `load_text_encoder=True` and pass `context` and
`context_mask` to `policy.predict`. Encode the instruction using this template.

```text
A video recorded from a robot's point of view executing the following instruction: {task}
```

To run inference with cached text embeddings, use the following command.

```bash
python tools/infer.py \
  --checkpoint weights/changewam_libero.safetensors \
  --vae /path/to/Wan2.2_VAE.safetensors \
  --observation observation.npz --text text.safetensors --output actions.npy
```

## Citation

```bibtex
@article{zhang2026changewam,
  title   = {{ChangeWAM}: Bidirectional Change Guidance for World-Action Models},
  author  = {Zhang, Hanxue and Fang, Baole and Wang, Yating and Yu, Mulin and
             Lu, Tao and Dong, Junting and Shen, Chunhua and Yao, Qingsong and Guo, Haoyu},
  journal = {arXiv preprint arXiv:2611.36356},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.36356}
}
```
