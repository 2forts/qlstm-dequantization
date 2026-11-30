"""Finite-shot moment experiment for independent uniform angles. Single parity marginals."""
import numpy as np,pandas as pd
from pathlib import Path
P=Path(__file__).resolve().parent
rng=np.random.default_rng(862); N=100000; shots=1024; rows=[]
for m in [1,2,4,8,16,32,64]:
 z=np.cos(rng.uniform(-np.pi,np.pi,(N,m))).prod(axis=1)
 k=rng.binomial(shots,(1+z)/2); zh=2*k/shots-1
 theory=(1-2.**(-m))/shots
 rows.append(dict(order=m,angles=N,shots=shots,theory_signal_rms=2.**(-m/2),theory_error_rms=np.sqrt(theory),empirical_error_rms=np.sqrt(np.mean((zh-z)**2)),theory_relative_rms=np.sqrt((2.**m-1)/shots),shots_for_relative_rms_le_1=2**m-1))
d=pd.DataFrame(rows); d.to_csv(P/'finite_shot_moments.csv',index=False); print(d.to_string(index=False))
