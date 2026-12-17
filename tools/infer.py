"""Infer one action chunk from raw LIBERO observation arrays and cached text."""
import argparse
from pathlib import Path
import numpy as np
from safetensors.torch import load_file
from changewam import LiberoPolicy, build_model, load_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/libero.json")
    p.add_argument("--stats", default="configs/libero_stats.json")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vae", required=True)
    p.add_argument("--observation", required=True, help="npz with raw LIBERO observation keys")
    p.add_argument("--text", required=True, help="safetensors: context [128,4096], context_mask [128]")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    if Path(a.output).exists():
        raise FileExistsError(a.output)
    model = build_model(a.config, vae_path=a.vae, device=a.device)
    load_checkpoint(model, a.checkpoint)
    policy = LiberoPolicy(model, a.stats)
    with np.load(a.observation, allow_pickle=False) as obs:
        text = load_file(a.text)
        action = policy.predict(dict(obs), context=text["context"], context_mask=text["context_mask"])
    with open(a.output, "xb") as f:
        np.save(f, action)
    print(f"Saved {action.shape} LIBERO commands to {a.output}")


if __name__ == "__main__":
    main()
