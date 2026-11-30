"""Independent numerical checks of the explicit bond-4 MPS and both shot estimators."""
from pathlib import Path
import numpy as np,pandas as pd
O=Path(__file__).parent
rng=np.random.default_rng(20261130)
def unitary():
 q,r=np.linalg.qr(rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)));return q@np.diag(np.diag(r)/np.abs(np.diag(r)))
def mps(f,V):
 n=len(f); ts=[]
 a=np.zeros((1,2,4),complex)
 for y in range(2):
  for r in range(2):
   c=y^r;a[0,y,2*r+c]=f[0,c]
 ts.append(a)
 for j in range(1,n-1):
  a=np.zeros((4,2,4),complex)
  for r in range(2):
   for c in range(2):
    for y in range(2):a[2*r+c,y,2*r+y]=f[j,c^y]
  ts.append(a)
 a=np.zeros((4,2,1),complex)
 for r in range(2):
  for c in range(2):a[2*r+c,r,0]=f[-1,c^r]
 ts.append(a)
 return [np.einsum('xy,ayb->axb',v,a) for v,a in zip(V,ts)]
def dense(f,V):
 n=len(f); state=f[0]
 for v in f[1:]:state=np.kron(state,v)
 inp=np.arange(2**n,dtype=np.int64);out=inp.copy()
 for i in range(n):
  c=n-1-i;t=n-1-(i+1)%n;out^=((out>>c)&1)<<t
 s=np.empty_like(state);s[out]=state;s=s.reshape([2]*n)
 for j,v in enumerate(V):s=np.moveaxis(np.tensordot(v,s,axes=(1,j)),0,j)
 return s.ravel()
def contract(ts):
 a=ts[0][0]
 for t in ts[1:]:a=np.einsum('...a,asb->...sb',a,t)
 return a.ravel()
def envs(ts):
 E=[None]*(len(ts)+1);E[-1]=np.ones((1,1),complex)
 for j in range(len(ts)-1,-1,-1):
  a=ts[j];E[j]=np.einsum('asb,bc,dsc->ad',a,E[j+1],a.conj())
 return E
def probs(l,a,E):
 L=np.einsum('a,asb->sb',l,a);p=np.einsum('sb,bc,sc->s',L,E,L.conj()).real;return L,np.maximum(p,0)
def sample(ts,E):
 l=np.ones(1,complex);ys=[];pall=1
 for j,a in enumerate(ts):
  L,p=probs(l,a,E[j+1]);p/=p.sum();y=int(rng.random()>=p[0]);ys.append(y);pall*=p[y];l=L[y]/np.linalg.norm(L[y])
 return ys,pall
rows=[]
for n in range(2,11):
 for trial in range(20):
  f=np.stack([unitary()[:,0] for _ in range(n)]); V=np.stack([unitary() for _ in range(n)]);ts=mps(f,V); E=envs(ts);s=dense(f,V);a=contract(ts)
  err=np.max(abs(s-a));p=abs(s)**2;maxerr=0
  for _ in range(20):
   ys,pr=sample(ts,E);idx=int(''.join(map(str,ys)),2);maxerr=max(maxerr,abs(pr-p[idx]))
  # Schmidt ranks computed from explicit state for numerical corroboration
  rank=max(np.linalg.matrix_rank(s.reshape(2**j,-1),tol=1e-10) for j in range(1,n));assert rank<=4
  rows.append(dict(n=n,trial=trial,amplitude_error=err,probability_error=np.max(abs(abs(a)**2-p)),sample_probability_error=maxerr,rank=rank))
pd.DataFrame(rows).to_csv(O/'mps_checks.csv',index=False);print(pd.DataFrame(rows).max())
# At fixed |cos u|=1/sqrt(2), both conditional MSEs equal their uniform-angle averages.
# Generate the same independent bits, apply and invert ring, compare estimators on identical shots.
rows=[];S=1024;R=4096
for m in [1,2,4,8,16,32,64]:
 errd=[];errf=[];z=2.**(-m/2)
 for start in range(0,R,64):
  b=rng.random((64,S,m)) < (1-1/np.sqrt(2))/2
  y=b.copy()
  if m>1:
   for j in range(m):y[:,:,(j+1)%m]^=y[:,:,j]
   for j in range(m-1,-1,-1):y[:,:,(j+1)%m]^=y[:,:,j]
  assert np.array_equal(b,y)
  direct=1-2*(y.sum(axis=2)%2).mean(axis=1); fact=(1-2*y.mean(axis=1)).prod(axis=1)
  errd.extend((direct-z)**2);errf.extend((fact-z)**2)
 for name,e,theory in [('direct',errd,(2.**m-1)/S),('factorized',errf,np.expm1(m*np.log1p(1/S)))]:
  e=np.array(e)/z**2;rows.append(dict(order=m,shots=S,replicates=R,estimator=name,relative_mse=e.mean(),mc_se=e.std(ddof=1)/np.sqrt(R),theory=theory))
pd.DataFrame(rows).to_csv(O/'shots_checks.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
