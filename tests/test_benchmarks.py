import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from eval_libero_plus import initial_state
from eval_libero_pro import cases, instruction, states
from libero_eval import rollout
from summarize_eval import expected_cases, summarize


class BenchmarkTests(unittest.TestCase):
    def test_plus_loads_numpy_states_with_local_allowlist(self):
        class Suite:
            def get_task_init_states(self, index):
                buf = io.BytesIO()
                torch.save(np.array([[index, 2.0], [3.0, 4.0]]), buf)
                buf.seek(0)
                return torch.load(buf, weights_only=True)

        before = set(torch.serialization.get_safe_globals())
        np.testing.assert_array_equal(initial_state(Suite(), 7), [7.0, 2.0])
        self.assertEqual(set(torch.serialization.get_safe_globals()), before)

    def test_pro_shards_match_summary_and_cover_all_initial_states(self):
        order = list(cases())
        shards = [set(order[i::8]) for i in range(8)]
        self.assertEqual(len(order), 8000)
        self.assertEqual(len(set().union(*shards)), 8000)
        expected = {(row["category"], row["suite"], row["task_id"], row["trial"])
                    for _, _, row in expected_cases("pro")}
        self.assertEqual(expected, set(order))
        self.assertEqual(sum(1 for _ in expected_cases("plus")), 10030)

    def test_pro_uses_bddl_instruction_and_checks_initial_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pick_up_the_bowl.bddl"
            path.write_text("(:language   Lift the\n RED cup )")
            self.assertEqual(instruction(path), "lift the red cup")
            with self.assertRaises(ValueError):
                states(path, "wrong digest")

    def test_partial_results_and_mixed_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = iter(expected_cases("pro"))
            for checkpoint in ("a", "b"):
                group, path, case = next(rows)
                dst = out / path
                dst.parent.mkdir(exist_ok=True)
                dst.write_text(json.dumps(dict(case, episodes=1, successes=1, complete=True,
                                               identity={"checkpoint_sha256": checkpoint})))
                if checkpoint == "a":
                    result = summarize(out, "pro")
                    self.assertEqual(result["categories"][group]["completed"], 1)
                    self.assertIsNone(result["four_category_mean_percent"])
            with self.assertRaisesRegex(ValueError, "Mixed checkpoints"):
                summarize(out, "pro")

    def test_rollout_settles_and_replans(self):
        class Simulator:
            steps = 0

            def seed(self, seed):
                self.initial_seed = seed

            def reset(self):
                self.steps = 0

            def set_init_state(self, state):
                return state

            def step(self, action):
                self.steps += 1
                return self.steps, 0, self.steps == 42, {}

        class Policy:
            calls = []

            def predict(self, obs, text):
                self.calls.append((obs, text))
                return np.zeros((32, 7))

        env, policy = Simulator(), Policy()
        self.assertEqual(rollout(env, None, "lift", policy, 220), (True, 12))
        self.assertEqual(env.initial_seed, 42)
        self.assertEqual(policy.calls, [(30, "lift"), (40, "lift")])
        self.assertEqual(rollout(env, None, "lift", policy, 10), (False, 10))
