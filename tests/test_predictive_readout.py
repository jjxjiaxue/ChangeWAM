import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from safetensors.torch import save_file

from changewam.effects import ReciprocalActionEffect
from changewam.model import COMPONENTS, load_checkpoint


class CheckpointTests(unittest.TestCase):
    def test_step_is_optional_and_explicit_checks_are_enforced(self):
        model = SimpleNamespace(**{k: torch.nn.Linear(1, 1) for k in COMPONENTS})
        weights = {f"{k}.{n}": v for k in COMPONENTS
                   for n, v in getattr(model, k).state_dict().items()}
        meta = {"architecture": "changewam-cwf-libero-v1"}
        with TemporaryDirectory() as tmp:
            for step in (None, 17, 25000):
                path = Path(tmp) / f"{step}.safetensors"
                info = meta if step is None else dict(meta, step=str(step))
                save_file(weights, path, metadata=info)
                self.assertEqual(load_checkpoint(model, path)["step"], step)
                with self.assertRaisesRegex(ValueError, "Expected step"):
                    load_checkpoint(model, path, expected_step=18)

    @torch.no_grad()
    def test_readout_weights_survive_strict_loading(self):
        path = Path(__file__).resolve().parents[1] / "configs/libero.json"
        config = json.loads(path.read_text())["reciprocal_effect"]
        config.update(effect_width=16, bridge_layers=2)
        source = ReciprocalActionEffect(24, 36, 3, **config)
        source.visual_source_raw_gates.fill_(0.125)
        target = ReciprocalActionEffect(24, 36, 3, **config)
        target.load_state_dict(source.state_dict(), strict=True)
        torch.testing.assert_close(target.source_gates(), source.source_gates(), rtol=0, atol=0)
        state = source.state_dict()
        for heads in (source.effect_heads, source.effect_heads + 1):
            config = dict(source.config, effect_heads=heads, description="legacy")
            buffer = torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8)
            state["_reciprocal_effect_contract"] = buffer
            if heads == source.effect_heads:
                target.load_state_dict(state, strict=True)
                self.assertTrue(torch.equal(target._reciprocal_effect_contract, buffer))
            else:
                with self.assertRaisesRegex(ValueError, "contract mismatch"):
                    target.load_state_dict(state, strict=True)


if __name__ == "__main__":
    unittest.main()
