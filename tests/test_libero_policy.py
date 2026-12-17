import unittest
from unittest.mock import patch
import numpy as np
import torch

from changewam.policy import LiberoPolicy


class LiberoPolicyTests(unittest.TestCase):
    def test_simulator_commands_use_binary_gripper_after_denormalization(self):
        # Training convention: 0 closed, 1 open. Simulator: +1 closed, -1 open.
        stats = {
            'state': {'global_min': [-1.] * 8, 'global_max': [1.] * 8},
            'action': {'global_min': [-1.] * 6 + [0.], 'global_max': [1.] * 7},
        }
        prediction = torch.zeros(32, 7)
        prediction[:, :6] = 0.125
        prediction[:, -1] = torch.tensor([-0.25, 0., 0.25, 1.] * 8)

        class Model:
            device = 'cpu'
            text_encoder = None

            def infer_action(self, **kwargs):
                return {'action': prediction.clone()}

        with patch('changewam.policy.observation_to_input',
                   return_value=(torch.zeros(1, 3, 224, 448), torch.zeros(1, 8))):
            commands = LiberoPolicy(Model(), stats).predict(
                {}, context=torch.zeros(1, 128, 4096),
                context_mask=torch.ones(1, 128, dtype=torch.bool))
        np.testing.assert_array_equal(commands[:, -1], [1., 0., -1., -1.] * 8)
        np.testing.assert_array_equal(commands[:, :6], prediction[:, :6].numpy())


if __name__ == '__main__':
    unittest.main()
