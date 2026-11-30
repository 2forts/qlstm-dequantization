"""Test full reconstructed classifier forward, backward and optimizer trajectories."""
import sys,os
os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
import numpy as np,torch,pandas as pd
from torch import nn
from torch.nn import functional as F
from pathlib import Path
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
class Net(nn.Module):
 def __init__(self,n,quantum):
  super().__init__(); self.n=n; self.quantum=quantum; self.enc=nn.Linear(1024,n); self.theta=nn.Parameter(torch.empty(3,n).uniform_(-.2,.2)); self.out=nn.Linear(n,1)
  ids=torch.arange(2**n); perm=ids.clone()
  for i in range(n): perm=perm^(((perm>>i)&1)<<((i+1)%n))
  self.register_buffer('inverse',torch.argsort(perm)); self.register_buffer('sign',1.-2.*((ids[:,None]>>torch.arange(n))&1))
 def fn(self,x,j):
  a=x+self.theta[j]
  if not self.quantum:
   c=a.cos(); return torch.cat([c[...,1:].prod(-1,keepdim=True),c.cumprod(-1)[...,1:]],-1)
  # Product state from successive explicit RX applications, then CNOT permutation.
  state=torch.ones((len(x),1),dtype=torch.complex128)
  for k in range(self.n):
   u=x[:,k]/2; v=self.theta[j,k]/2
   # Two independent RX matrices acting on |0>.
   R=lambda q:torch.stack([torch.stack([q.cos(),-1j*q.sin()],-1),torch.stack([-1j*q.sin(),q.cos()],-1)],-2)
   q=(R(v)@R(u))[...,0]; state=(q[:,:,None]*state[:,None,:]).reshape(len(x),-1)
  return state[:,self.inverse].abs().square()@self.sign
 def forward(self,x):
  a=self.enc(x); i=self.fn(a,0).sigmoid(); c=i*self.fn(a,1).tanh(); o=self.fn(a,2).sigmoid(); return self.out(self.fn(o*c.tanh(),2))
rows=[]; d=np.load(Path(sys.argv[1])/'BACE_data.npz'); X=torch.tensor(d['X'][:128],dtype=torch.float64); Y=torch.tensor(d['Y'][:128],dtype=torch.float64)
for n in [2,4,8]:
 torch.manual_seed(567); a=Net(n,False); b=Net(n,True); b.load_state_dict(a.state_dict()); oa=torch.optim.RMSprop(a.parameters(),lr=.0005); ob=torch.optim.RMSprop(b.parameters(),lr=.0005)
 for step in range(20):
  ix=torch.randperm(len(X))[:32]; x,y=X[ix],Y[ix]; pa,pb=a(x),b(x); la=F.binary_cross_entropy_with_logits(pa,y); lb=F.binary_cross_entropy_with_logits(pb,y); oa.zero_grad(); ob.zero_grad(); la.backward(); lb.backward(); ge=max(float((p.grad-q.grad).abs().max()) for p,q in zip(a.parameters(),b.parameters())); oa.step(); ob.step(); pe=max(float((p-q).detach().abs().max()) for p,q in zip(a.parameters(),b.parameters())); rows.append(dict(n=n,step=step,logit_error=float((pa-pb).detach().abs().max()),loss_error=float((la-lb).detach().abs()),gradient_error=ge,parameter_error=pe))
pd.DataFrame(rows).to_csv(Path(sys.argv[2])/'full_model_equivalence.csv',index=False); print(pd.DataFrame(rows).groupby('n').max())
