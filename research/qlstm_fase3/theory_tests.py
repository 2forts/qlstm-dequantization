"""Independent density-matrix vs classical probability tests and uniform-angle gradient study."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,pathlib
P=pathlib.Path(__file__).resolve().parent;rng=np.random.default_rng(20261127)
I=np.eye(2); X=np.array([[0,1],[1,0]]); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1,-1])
def kraus(ch,p):
 if ch=='bit_flip':return [np.sqrt(1-p)*I,np.sqrt(p)*X]
 if ch=='phase_flip':return [np.sqrt(1-p)*I,np.sqrt(p)*Z]
 if ch=='pauli_depolarizing':return [np.sqrt(1-p)*I,*[np.sqrt(p/3)*q for q in [X,Y,Z]]]
 if ch=='amplitude_damping':return [np.diag([1,np.sqrt(1-p)]),np.array([[0,np.sqrt(p)],[0,0]])]
def expand(k,q,n):
 a=np.ones((1,1))
 for j in range(n-1,-1,-1):a=np.kron(a,k if j==q else I)
 return a
def quantum(angles,ch,p):
 n=len(angles);psi=np.ones(1,complex)
 for a in angles[::-1]:psi=np.kron(psi,[np.cos(a/2),-1j*np.sin(a/2)])
 rho=np.outer(psi,psi.conj()); inds=np.arange(2**n)
 for c in range(n):
  t=(c+1)%n; perm=inds^(((inds>>c)&1)<<t);rho=rho[np.ix_(perm,perm)]
  for q in [c,t]:
   ks=[expand(k,q,n) for k in kraus(ch,p)];rho=sum(k@rho@k.conj().T for k in ks)
 return rho.diagonal().real
def classical(angles,ch,p):
 n=len(angles);pr=np.ones(1)
 for a in angles[::-1]:pr=np.kron(pr,[np.cos(a/2)**2,np.sin(a/2)**2])
 inds=np.arange(2**n)
 for c in range(n):
  t=(c+1)%n;perm=inds^(((inds>>c)&1)<<t);pr=pr[perm]
  for q in [c,t]:
   if ch=='phase_flip':continue
   perm=inds^(1<<q)
   if ch=='amplitude_damping':
    ones=(inds>>q)&1;pr=np.where(ones,(1-p)*pr,pr+p*pr[perm])
   else:
    r=p if ch=='bit_flip' else 2*p/3;pr=(1-r)*pr+r*pr[perm]
 return pr
rows=[]
for n in [2,4,5]:
 for ch in ['bit_flip','phase_flip','pauli_depolarizing','amplitude_damping']:
  for p in [.01,.05,.15]:
   for trial in range(8):
    a=rng.uniform(-np.pi,np.pi,n);q=quantum(a,ch,p);c=classical(a,ch,p);ideal=classical(a,'phase_flip',0);rows.append(dict(n=n,channel=ch,p=p,trial=trial,tv=.5*np.abs(q-c).sum(),max_error=np.abs(q-c).max(),tv_from_ideal=.5*np.abs(q-ideal).sum(),mass_error=abs(c.sum()-1)))
pd.DataFrame(rows).to_csv(P/'noise_density_tests.csv',index=False)
assert max(r['tv'] for r in rows)<1e-12
rows=[]
for n in [2,4,8,16,32,64,128]:
 a=rng.uniform(-np.pi,np.pi,(50000,n)); logc=np.log10(np.maximum(np.abs(np.cos(a)),np.finfo(float).tiny)); logz=logc.sum(1); logs=np.log10(np.maximum(np.abs(np.sin(a[:,0])),np.finfo(float).tiny))+logc[:,1:].sum(1);rows.append(dict(order=n,n_draws=len(a),mean_log10_abs_z=logz.mean(),median_log10_abs_z=np.median(logz),theory_mean_log10_abs_z=-n*np.log10(2),mean_log10_abs_derivative=logs.mean(),theory_E_z2=2.**(-n),theory_E_grad_norm2=n*2.**(-n)))
pd.DataFrame(rows).to_csv(P/'uniform_angles.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(pd.read_csv(P/'noise_density_tests.csv').groupby('channel').tv.max()))
