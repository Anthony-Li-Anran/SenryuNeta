import tempfile
import unittest
from pathlib import Path
from slm.protocol import Deduplicator,StopPolicy,read_json,write_json,sha256,verify_manifest,check_deadline
from slm.prepare_retry import OverlapIndex


class ProtocolTests(unittest.TestCase):
    def setUp(self):self.c=read_json('configs/midtrain.json')

    def test_near_duplicate_and_benchmark_exclusion(self):
        d=Deduplicator()
        self.assertTrue(d.add('今天上班的时候老板问我为什么迟到我说因为不想来'))
        self.assertFalse(d.add('今天上班的时候，老板问我为什么迟到，我说因为不想来！'))
        self.assertFalse(d.add('今天上班的时候老板问我为什么迟到我说因为不想来啊'))
        self.assertTrue(d.add('下雨了记得带伞明天我们准备去图书馆看书'))

    def test_early_pass_requires_two(self):
        p=StopPolicy(self.c,2.,2.)
        self.assertIsNone(p.observe(1.95,2.)['stop'])
        self.assertEqual(p.observe(1.95,2.)['stop'],'validation_target')

    def test_retry_continues_after_success_and_stops_on_plateau_after_160(self):
        c = read_json('configs/midtrain_retry.json')
        policy = StopPolicy(c, 2., 2.)
        self.assertFalse(policy.observe(1.945, 2., 40)['eligible'])
        self.assertTrue(policy.observe(1.92, 2., 80)['eligible'])
        self.assertIsNone(policy.observe(1.92, 2., 120)['stop'])
        self.assertIsNone(policy.observe(1.92, 2., 159)['stop'])
        self.assertEqual(policy.observe(1.92, 2., 160)['stop'], 'plateau')

    def test_retry_retains_general_safety_stop_before_step_160(self):
        policy = StopPolicy(read_json('configs/midtrain_retry.json'), 2., 2.)
        self.assertIsNone(policy.observe(1.9, 2.1, 40)['stop'])
        self.assertEqual(policy.observe(1.85, 2.1, 80)['stop'], 'general_degradation')

    def test_round_three_covers_decay_unless_general_guard_fires(self):
        policy = StopPolicy(read_json('configs/midtrain_round3.json'), 2., 2.)
        for step in (40, 80, 120, 160, 200, 240):
            decision = policy.observe(1.94, 2., step)
            self.assertTrue(decision['eligible'])
            self.assertIsNone(decision['stop'])
        self.assertIsNone(policy.observe(1.93, 2.1, 244)['stop'])
        self.assertEqual(policy.observe(1.92, 2.11, 245)['stop'], 'general_degradation')

    def test_prefix_overlap_detects_nonidentical_edits_near_the_front(self):
        index = OverlapIndex(0.8)
        text = 'abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        self.assertTrue(index.add(text, reference=True))
        self.assertFalse(index.add('!`' + text.upper()))
        self.assertFalse(index.add('q' + text[1:] + 'a'))
        self.assertTrue(index.add('全新未见剧本与旧作品并无关联'))

    def test_general_guard_even_with_domain_gain(self):
        p=StopPolicy(self.c,2.,2.)
        self.assertFalse(p.observe(1.8,2.1)['eligible'])
        self.assertEqual(p.observe(1.7,2.1)['stop'],'general_degradation')

    def test_plateau_is_relative(self):
        p=StopPolicy(self.c,2.,2.)
        for i in range(2):self.assertIsNone(p.observe(1.999,2.)['stop'])
        self.assertEqual(p.observe(1.999,2.)['stop'],'plateau')

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):StopPolicy(self.c,2.,2.).observe(float('nan'),2.)

    def test_manifest_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.json';write_json(p,[1,2])
            write_json(Path(d)/'manifest.json',{'files':{'data.json':sha256(p)}})
            verify_manifest(d)
            write_json(p,[1,3])
            with self.assertRaises(ValueError):verify_manifest(d)

    def test_deadline(self):
        with self.assertRaises(TimeoutError):check_deadline(0)


if __name__=='__main__':unittest.main()
