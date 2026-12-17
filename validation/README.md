# Validation

Run the CPU tests from the repository root.

```bash
python -m unittest discover -s tests -v
```

The tests cover checkpoint loading, cached action inference, gripper commands,
benchmark inputs, rollout scheduling, sharding, and scoring.

- **Benchmark results** cover [10,030 LIBERO-Plus cases](benchmark_receipt.json)
  and [8,000 LIBERO-Pro trials](libero_pro_receipt.json) before export.
- **Export checks** compare [weights](weight_export.json) and
  [predicted actions](model_parity.json) with the original checkpoint.
- **Simulator checks** use the exported weights for one episode each on
  [LIBERO-Plus](eval_episode.json) and [LIBERO-Pro](libero_pro_episode.json).
  To repeat them, add `--max-cases 1` to the [evaluation commands](../docs/EVALUATION.md).
