import math
import unittest

from slm.protocol import read_json
from slm.train import make_scheduler


class ScheduleTests(unittest.TestCase):
    def test_round_three_optimizer_uses_all_three_wsd_phases(self):
        import torch

        config = read_json('configs/midtrain_round3.json')
        total = config['expected_optimizer_steps']
        warmup = math.ceil(total * config['warmup_ratio'])
        peak = config['learning_rate']
        p = torch.nn.Parameter(torch.tensor(1.))
        optimizer = torch.optim.AdamW([p], lr=peak)
        scheduler = make_scheduler(optimizer, config, warmup, total)
        used = []
        for _ in range(total):
            used.append(optimizer.param_groups[0]['lr'])
            p.grad = torch.ones_like(p)
            optimizer.step()
            scheduler.step()
        self.assertEqual(len(used), 245)
        self.assertEqual(used[0], 0.)
        self.assertTrue(all(a < b for a, b in zip(used[:13], used[1:14])))
        self.assertEqual(used[13:197], [peak] * 184)
        self.assertTrue(all(a > b for a, b in zip(used[196:-1], used[197:])))
        self.assertGreater(used[-1], 0.)
        self.assertEqual(optimizer.param_groups[0]['lr'], 0.)
