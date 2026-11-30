import unittest, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research/qlstm_fase5"))
from local_readout import dense, expectations, random_unitary

class CircuitTests(unittest.TestCase):
    def test_ring_formula(self):
        rng=np.random.default_rng(54)
        for n in (2,4,8):
            for _ in range(10):
                u=rng.uniform(-np.pi,np.pi,n)
                states=[np.array([np.cos(x/2),-1j*np.sin(x/2)]) for x in u]
                gates=[(i,(i+1)%n) for i in range(n)]
                a=np.cos(u); expected=np.r_[a[1:].prod(),a.cumprod()[1:]]
                np.testing.assert_allclose(dense(states,[np.eye(2)]*n,gates),expected,atol=1e-12,rtol=0)
    def test_general_local_readout(self):
        rng=np.random.default_rng(55)
        for n in (2,4,6):
            for _ in range(5):
                states=[random_unitary(rng)[:,0] for _ in range(n)]
                rotations=[random_unitary(rng) for _ in range(n)]
                gates=[tuple(rng.choice(n,2,replace=False)) for _ in range(2*n)]
                np.testing.assert_allclose(expectations(states,rotations,gates),dense(states,rotations,gates),atol=1e-12,rtol=0)
    def test_jacobian_closed_form(self):
        for n in (2,4,8,16,32,64,128):
            orders=[n-1]+list(range(2,n+1))
            self.assertAlmostEqual(sum(m*2.**(-m) for m in orders),1.5+(n-4)*2.**(-n))
    def test_published_snapshot(self):
        import pandas as pd
        r=pd.read_csv(ROOT/'results/audited_metrics.csv'); t=pd.read_csv(ROOT/'results/audited_tasks.csv'); s=pd.read_csv(ROOT/'results/audited_splits.csv')
        self.assertEqual(len(r),255); self.assertEqual(len(t),2225); self.assertEqual(len(s),25)
        self.assertLess(r.error.max(),1e-12); self.assertLess(t.error.max(),1e-12)
        self.assertLess(s.filter(like='max_').max().max(),.6)
        means=r.groupby(['dataset','model']).auc.mean().unstack()
        self.assertTrue((means.svm>=means.max(axis=1)-1e-12).all())
        self.assertEqual(int((means.block4>means.ring).sum()),4)
        models=['no_cnot','block2','block4','block8','block16','block32','ring']
        chosen=r[r.model.isin(models)].assign(order=lambda x:x.model.map({k:i for i,k in enumerate(models)})).sort_values(['dataset','fold','val_auc','order'],ascending=[True,True,False,True]).groupby(['dataset','fold']).head(1)
        saved=pd.read_csv(ROOT/'results/selected_sizes.csv')
        self.assertEqual(chosen.model.tolist(),saved.model.tolist())
        np.testing.assert_allclose(chosen.auc,saved.auc,atol=1e-12)

if __name__=='__main__':unittest.main()
