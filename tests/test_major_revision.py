import hashlib,json,unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results/major_revision'
class MajorRevisionSnapshot(unittest.TestCase):
    def test_complete_pairs_and_summary(self):
        m=pd.read_csv(R/'audited_metrics.csv'); t=pd.read_csv(R/'audited_tasks.csv')
        self.assertEqual(len(m),625);self.assertEqual(len(t),5375)
        self.assertFalse(m.duplicated(['dataset','fold','seed_index','model']).any())
        self.assertTrue((m.groupby(['dataset','model']).size()==25).all());self.assertTrue((m.epochs==80).all())
        q=m.groupby(['dataset','model','fold'])[['auc','ap']].mean().groupby(level=[0,1]).mean()
        s=pd.read_csv(R/'seed_summary.csv').set_index(['dataset','model'])
        np.testing.assert_allclose(q.auc,s.auc_mean,atol=1e-12);np.testing.assert_allclose(q.ap,s.ap_mean,atol=1e-12)
        means=s.auc_mean.unstack(); self.assertTrue((means.block4>means.ring).all())
        self.assertEqual(int((means.block4>means.no_cnot).sum()),2)
        sd=s.auc_within_fold_seed_sd.unstack();self.assertTrue((sd.block4<sd.ring).all())
    def test_math_snapshot_and_provenance(self):
        m=pd.read_csv(R/'mps_checks.csv');self.assertEqual(len(m),180);self.assertLessEqual(m['rank'].max(),4);self.assertLess(m.amplitude_error.max(),1e-12);self.assertLess(m.sample_probability_error.max(),1e-12)
        s=pd.read_csv(R/'shots_checks.csv');self.assertEqual(len(s),14)
        for r in s.itertuples():
            v=(2.**r.order-1)/r.shots if r.estimator=='direct' else np.expm1(r.order*np.log1p(1/r.shots))
            np.testing.assert_allclose(v,r.theory,rtol=1e-12)
        e=json.loads((R/'training_environment.json').read_text());self.assertEqual(hashlib.sha256((ROOT/'research/major_revision/run.py').read_bytes()).hexdigest(),e['script_sha256'])
        a=json.loads((R/'audit_summary.json').read_text());self.assertEqual(a['fits'],625);self.assertLess(a['max_aggregate_error'],1e-12)
    def test_alternative_split(self):
        m=pd.read_csv(R/'tox21_alt_metrics.csv');self.assertEqual(len(m),15);self.assertTrue((m.groupby('model').size()==5).all());q=m.groupby('model').auc.mean();self.assertGreater(q.block4,q.ring);self.assertGreater(q.no_cnot,q.block4)
if __name__=='__main__':unittest.main()
