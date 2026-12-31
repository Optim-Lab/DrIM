"""Regression checks for matching each frequency to its own category."""
import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.stats import entropy

def suite_for(freq, kld):
    class TestAlignedFrequency(unittest.TestCase):
        def test_reverse_frequency_order(self):
            gt=pd.DataFrame({"x":[0,0,0,1]})
            syn=pd.DataFrame({"x":[0,1,1,1]})
            a,b=freq(gt,syn)["x"]
            np.testing.assert_allclose(a,[.75,.25])
            np.testing.assert_allclose(b,[.25,.75])
            self.assertAlmostEqual(kld(SimpleNamespace(raw_data=gt,continuous_features=["x"]),syn),.5*np.log(3))
        def test_disjoint_support_smoothing(self):
            gt=pd.DataFrame({"x":[0,0,1]})
            syn=pd.DataFrame({"x":[1,2,2]})
            a,b=freq(gt,syn)["x"]
            np.testing.assert_allclose(a,[2/3,1/3,1e-11])
            np.testing.assert_allclose(b,[1e-11,1/3,2/3])
        def test_all_positive_counts_reference(self):
            from itertools import product
            for p in product(range(1,4),repeat=3):
                g=pd.DataFrame({"x":np.repeat([0,1,2],p)})
                for q in product(range(1,4),repeat=3):
                    z=pd.DataFrame({"x":np.repeat([0,1,2],q)})
                    a,b=freq(g,z)["x"]
                    self.assertAlmostEqual(entropy(b,a),entropy(q,p),places=11)
        def test_histograms_unchanged(self):
            gt=pd.DataFrame({"x":np.arange(10)})
            z=pd.DataFrame({"x":np.arange(10)[::-1]})
            a,b=freq(gt,z)["x"]
            np.testing.assert_allclose(a,b)
            self.assertAlmostEqual(entropy(b,a),0.)
    return unittest.defaultTestLoader.loadTestsFromTestCase(TestAlignedFrequency)

if __name__=="__main__":
    from modules.utils import get_frequency
    from evaluation.metrics_fidelity import KLDivergence
    result=unittest.TextTestRunner(verbosity=2).run(suite_for(get_frequency,KLDivergence))
    raise SystemExit(not result.wasSuccessful())
