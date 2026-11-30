"""Exact local readout of product-state/CNOT/local-unitary circuits.
Independent check against dense state-vector propagation. Qubit 0 is the LSB.
"""
import numpy as np,pandas as pd
from pathlib import Path
import sys
I=np.eye(2,dtype=complex); X=np.array([[0,1],[1,0]],complex); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1,-1]).astype(complex); P=[X,Y,Z]
def mask(e,gates,which):
 a=np.zeros_like(e); b=np.zeros_like(e)
 if which in [0,1]: a=e.copy()
 if which in [1,2]: b=e.copy()
 old=int(a@b)
 for c,t in reversed(gates):
  a[t]^=a[c]; b[c]^=b[t]
 phase=(1j)**(old-int(a@b)); assert abs(phase.imag)==0
 return a,b,float(phase.real)
def expectations(states,rotations,gates):
 n=len(states); bloch=np.array([[np.vdot(s,p@s).real for p in P] for s in states]);out=[]
 for j,V in enumerate(rotations):
  O=V.conj().T@Z@V; v=np.array([np.trace(p@O).real/2 for p in P]); e=np.eye(n,dtype=int)[j]; m=[]
  for k in range(3):
   a,b,sign=mask(e,gates,k); f=np.ones(n);f[(a==1)&(b==0)]=bloch[(a==1)&(b==0),0];f[(a==1)&(b==1)]=bloch[(a==1)&(b==1),1];f[(a==0)&(b==1)]=bloch[(a==0)&(b==1),2];m.append(sign*np.prod(f))
  out.append(v@np.array(m))
 return np.array(out)
def dense(states,rotations,gates):
 n=len(states);s=np.array([1+0j]);
 for q in states[::-1]:s=np.kron(s,q)
 idx=np.arange(2**n)
 for c,t in gates:s=s[idx^(((idx>>c)&1)<<t)]
 for j,V in enumerate(rotations):
  ids=idx[(idx&(1<<j))==0]; other=ids|(1<<j); s[ids],s[other]=V[0,0]*s[ids]+V[0,1]*s[other],V[1,0]*s[ids]+V[1,1]*s[other]
 prob=abs(s)**2;return np.array([prob@(1-2*((idx>>j)&1)) for j in range(n)])
def random_unitary(rng):
 q,r=np.linalg.qr(rng.normal(size=(2,2))+1j*rng.normal(size=(2,2))); return q
if __name__=='__main__':
 rng=np.random.default_rng(528);rows=[]
 for n in [2,4,8,12,16]:
  for topology in ['ring','random']:
   for sample in range(20):
    s=[random_unitary(rng)[:,0] for _ in range(n)]; v=[random_unitary(rng) for _ in range(n)]; gates=[(j,(j+1)%n) for j in range(n)] if topology=='ring' else [tuple(rng.choice(n,2,replace=False)) for _ in range(2*n)]; a=expectations(s,v,gates); b=dense(s,v,gates);rows.append(dict(n=n,topology=topology,sample=sample,max_abs_error=np.max(abs(a-b))))
 df=pd.DataFrame(rows);df.to_csv(Path(sys.argv[1])/'local_readout_checks.csv',index=False);print(df.groupby(['n','topology']).max_abs_error.max());print('global',df.max_abs_error.max())
