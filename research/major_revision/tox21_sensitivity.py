"""Post-review sensitivity: omit equality edges for empty scaffolds; retain Tanimoto >=.60 and nonempty scaffolds. Fixed original seed per fold, three original architectures, same CPU protocol. No outcome-based split selection."""
from pathlib import Path
import sys, multiprocessing as mp, numpy as np, pandas as pd
from types import SimpleNamespace
O=Path(__file__).parent
import os
sys.path.insert(0,str(Path(os.environ.get('JCIM_ROOT',str(O.parent)))/'JCIM_revision_mayor_linux'))
import run

def work(f):
 import torch
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
 d=dict(np.load(O/'Tox21_alternative_private.npz')); a=SimpleNamespace(smoke=False)
 for k in ['no_cnot','block4','ring']:run.run_one(d,'Tox21',f,k,0,a,torch.device('cpu'),O/'tox21_alt_runs_private')
if __name__=='__main__':
 with mp.get_context('spawn').Pool(3) as p:p.map(work,range(5))
 m=pd.concat([pd.read_csv(x) for x in (O/'tox21_alt_runs_private').rglob('metrics.csv')]);m.to_csv(O/'tox21_alt_metrics.csv',index=False)
 t=pd.concat([pd.read_csv(x) for x in (O/'tox21_alt_runs_private').rglob('tasks.csv')]);t.to_csv(O/'tox21_alt_tasks.csv',index=False)
 print(m.groupby('model')[['auc','ap']].agg(['mean','std'])); print(m.pivot(index='fold',columns='model',values='auc'))
