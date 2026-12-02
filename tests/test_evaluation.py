import unittest
from slm.evaluate import acceptance_checks,improvement_interval,benchmark_interval
from slm.protocol import read_json


class EvaluationTests(unittest.TestCase):
    def test_paired_nll_improvement(self):
        a={'documents':[{'source_id':str(i),'tokens':i+1,'loss_sum':2*(i+1)} for i in range(10)]}
        b={'documents':[{**r,'loss_sum':r['loss_sum']*.9} for r in a['documents']]}
        for value in improvement_interval(a,b):self.assertAlmostEqual(value,.1)

    def test_mismatched_pairs_rejected(self):
        a={'documents':[{'source_id':'a','tokens':1,'loss_sum':2}]}
        b={'documents':[{'source_id':'b','tokens':1,'loss_sum':1}]}
        with self.assertRaises(ValueError):improvement_interval(a,b)

    def test_stratified_bootstrap_keeps_each_length_stratum_represented(self):
        base = {'documents': [
            {'source_id': 'a', 'group_id': 'a', 'length_stratum': 'long', 'tokens': 10, 'loss_sum': 20},
            {'source_id': 'b', 'group_id': 'b', 'length_stratum': 'short', 'tokens': 4, 'loss_sum': 8},
        ]}
        adapted = {'documents': [dict(base['documents'][0], loss_sum=18), base['documents'][1]]}
        self.assertEqual(improvement_interval(base, adapted, stratified=True), [2/28, 2/28])

    def test_retry_requires_both_point_and_interval_targets(self):
        config = read_json('configs/midtrain_retry.json')
        drops = {'cmmlu': 0.05, 'humorwb': 0.0}
        self.assertTrue(all(acceptance_checks(config, 0.03, 0.01, [0.02, 0.04],
                                              [0, 0.03], drops).values()))
        checks = acceptance_checks(config, 0.029, 0.01, [0.019, 0.04], [0, 0.031], drops)
        for key in ('domain_point_estimate', 'domain_ci_lower', 'general_degradation'):
            self.assertFalse(checks[key])

    def test_unchanged_benchmark_interval(self):
        a={'records':[{'id':str(i),'gold':i%2,'prediction':(i+1)%2} for i in range(10)]}
        self.assertEqual(benchmark_interval(a,a,'accuracy'),[0.,0.])
        self.assertEqual(benchmark_interval(a,a,'macro_f1'),[0.,0.])


if __name__=='__main__':unittest.main()
