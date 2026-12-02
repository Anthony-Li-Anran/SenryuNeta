import tempfile
import unittest
from pathlib import Path
from slm.protocol import Deduplicator,StopPolicy,read_json,write_json,sha256,verify_manifest,check_deadline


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
