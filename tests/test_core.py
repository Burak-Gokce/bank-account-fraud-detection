import unittest
from src.core import *

class Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def test_demo(self):
        expected = pd.read_csv(MET/'demo_expected_results.csv')
        frames = [pd.read_csv(SAMPLES/f'demo_{k}.csv') for k in expected.Demo]
        scores = [self.engine.predict(x).risk_score[0] for x in frames]
        np.testing.assert_allclose(scores,expected.Risk_Score,atol=1e-8,rtol=0)
        np.testing.assert_array_equal(np.array(scores)>=threshold(),expected.Reviewed)
        np.testing.assert_allclose(self.engine.predict(pd.concat(frames,ignore_index=True)).risk_score,scores)

    def test_scores(self):
        raw = joblib.load(PRED/'test_component_predictions.pkl')['component_scores']
        _,s = ensemble(raw,self.engine.refs)
        np.testing.assert_array_equal(s,np.load(PRED/'final_test_scores.npy'))
        ev = joblib.load(MET/'final_evaluation.pkl')
        np.testing.assert_array_equal(selection(s)[1],ev['test_predictions'])
        np.testing.assert_array_equal(selection(np.load(PRED/'validation_ensemble_scores.npy'))[1],ev['validation_predictions'])
        self.assertEqual(costs(ev['test_results'],**config('economic_assumptions')['base_scenario'])[2],7767400)

    def test_batches(self):
        for p in SAMPLES.glob('demo_batch*'):
            df = pd.read_csv(p)
            self.assertEqual(self.engine.predict(df).review_flag.sum(),round(len(df)*.15))
        np.testing.assert_array_equal(selection(np.ones(10))[1],np.arange(10)<2)

