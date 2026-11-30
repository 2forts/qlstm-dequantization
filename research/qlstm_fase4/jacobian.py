"""Monte Carlo check of exact mean squared Jacobian row norms (uniform angles)."""
import numpy as np,pandas as pd,sys
from pathlib import Path
rng=np.random.default_rng(411); rows=[]; N=20000
for n in [4,8,16,32,64,128]:
 u=rng.uniform(-np.pi,np.pi,(N,n)); a=np.cos(u)**2; b=np.sin(u)**2
 for mode,block in [('ring',n),('block4',4)]:
  # Prefix derivative-squared sums via product rule, no division at zeros.
  v=a.reshape(N,-1,block); w=b.reshape(N,-1,block)
  p=v[:,:,0].copy(); g=w[:,:,0].copy(); sumg=np.zeros_like(g)
  for j in range(1,block):
   g=g*v[:,:,j]+p*w[:,:,j]; p=p*v[:,:,j]; sumg+=g
  p=v[:,:,1].copy(); g=w[:,:,1].copy()
  for j in range(2,block):
   g=g*v[:,:,j]+p*w[:,:,j]; p=p*v[:,:,j]
  empirical=((sumg+g).sum(1)/n); exact=(1.5+(block-4)*2.**(-block))/block
  rows.append(dict(n=n,mode=mode,empirical=empirical.mean(),theory=exact,mc_se=empirical.std(ddof=1)/np.sqrt(N)))
pd.DataFrame(rows).to_csv(Path(sys.argv[1])/'jacobian_scaling.csv',index=False); print(pd.DataFrame(rows).to_string(index=False))
