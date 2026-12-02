import unittest
from slm.evaluate import improvement_interval,benchmark_interval


class EvaluationTests(unittest.TestCase):
    def test_paired_nll_improvement(self):
        a={'documents':[{'source_id':str(i),'tokens':i+1,'loss_sum':2*(i+1)} for i in range(10)]}
        b={'documents':[{**r,'loss_sum':r['loss_sum']*.9} for r in a['documents']]}
        for value in improvement_interval(a,b):self.assertAlmostEqual(value,.1)

    def test_mismatched_pairs_rejected(self):
        a={'documents':[{'source_id':'a','tokens':1,'loss_sum':2}]}
        b={'documents':[{'source_id':'b','tokens':1,'loss_sum':1}]}
        with self.assertRaises(ValueError):improvement_interval(a,b)

    def test_unchanged_benchmark_interval(self):
        a={'records':[{'id':str(i),'gold':i%2,'prediction':(i+1)%2} for i in range(10)]}
        self.assertEqual(benchmark_interval(a,a,'accuracy'),[0.,0.])
        self.assertEqual(benchmark_interval(a,a,'macro_f1'),[0.,0.])


if __name__=='__main__':unittest.main()
