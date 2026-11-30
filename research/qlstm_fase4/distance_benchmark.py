"""Five disjoint scaffold + similarity folds; input: extracted phase3 directory, output directory."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='1'
import sys,pathlib,time
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
SRC=pathlib.Path(sys.argv[1]); OUT=pathlib.Path(sys.argv[2]); OUT.mkdir(exist_ok=True,parents=True)
MODELS=['ring','no_cnot','adaptive','block4','mlp','svm','logistic']; WIDTH=64; THRESH=.6

def kernel(a,b):
 d=a@b.T; den=a.sum(1)[:,None]+b.sum(1)[None,:]-d; return np.divide(d,den,out=np.zeros_like(d),where=den>0)
class Model(nn.Module):
 def __init__(self,k,w,t):
  super().__init__(); self.k=k; self.enc=nn.Linear(1024,w); self.out=nn.Linear(w,t)
  if k!='mlp': self.theta=nn.Parameter(torch.empty(3,w).uniform_(-.2,.2))
  if k=='adaptive': self.logit=nn.Parameter(torch.zeros(3,w))
 def fn(self,x,j):
  a=torch.cos(x+self.theta[j])
  if self.k=='ring': return torch.cat([a[...,1:].prod(-1,keepdim=True),a.cumprod(-1)[...,1:]],-1)
  if self.k=='block4':
   b=a.reshape(a.shape[0],-1,4); return torch.cat([b[...,1:].prod(-1,keepdim=True),b.cumprod(-1)[...,1:]],-1).reshape_as(a)
  if self.k=='adaptive':
   alpha=self.logit[j].sigmoid(); return a*(1-alpha+alpha*torch.roll(a,-1,-1))
  return a
 def forward(self,x):
  a=self.enc(x)
  if self.k=='mlp': return self.out(a.tanh())
  i=torch.sigmoid(self.fn(a,0)); c=i*torch.tanh(self.fn(a,1)); o=torch.sigmoid(self.fn(a,2)); return self.out(self.fn(o*torch.tanh(c),2))
def valid(y,ix): return [j for j in range(y.shape[1]) if len(np.unique(y[ix,j][np.isfinite(y[ix,j])]))==2]
def metrics(y,p,tasks):
 return np.array([(roc_auc_score(y[m,j],p[m,j]),average_precision_score(y[m,j],p[m,j])) for j in tasks for m in [np.isfinite(y[:,j])]])
def work(name,fs):
 torch.set_num_threads(1); d=np.load(SRC/f'{name}_data.npz'); X,Y,G=d['X'],d['Y'],d['G']; K=kernel(X,X)
 n,groups=connected_components(csr_matrix((K>=THRESH)|(G[:,None]==G[None,:])),directed=False)
 folds=[test for _,test in GroupKFold(n_splits=5).split(X,Y,groups)]
 assert len(np.unique(np.concatenate(folds)))==len(X)
 for f in fs:
  te=folds[f]; va=folds[(f+1)%5]; tr=np.concatenate([folds[j] for j in range(5) if j not in [f,(f+1)%5]])
  maxsim=float(K[np.ix_(te,tr)].max()); maxval=float(K[np.ix_(va,tr)].max()); maxvt=float(K[np.ix_(va,te)].max()); assert max(maxsim,maxval,maxvt)<THRESH
  assert not (set(G[tr])&set(G[te]) or set(G[tr])&set(G[va]) or set(G[va])&set(G[te]))
  tv=sorted(set(valid(Y,tr))&set(valid(Y,va))); tt=sorted(set(valid(Y,tr))&set(valid(Y,te))); assert tv and tt
  rows=[]; tasks=[]; pred={}; splitrow=dict(dataset=name,fold=f,n_groups=n,train=len(tr),val=len(va),test=len(te),max_test_train=maxsim,max_val_train=maxval,max_test_val=maxvt,median_test_nearest=float(np.median(K[np.ix_(te,tr)].max(1))),tasks=len(tt))
  xt,yt=torch.tensor(X[tr]),torch.tensor(Y[tr]); xv=torch.tensor(X[va]); xe=torch.tensor(X[te]); seed=2026+f
  def record(k,p,elapsed,params,ep,val):
   a=metrics(Y[te],p,tt); rows.append(dict(dataset=name,fold=f,model=k,auc=a[:,0].mean(),ap=a[:,1].mean(),time_s=elapsed,params=params,epoch=ep,val_auc=val,tasks=len(tt)))
   tasks.extend(dict(dataset=name,fold=f,model=k,task=j,auc=aa,ap=ap) for j,(aa,ap) in zip(tt,a)); pred[k]=p
  for k in MODELS[:5]:
   start=time.perf_counter(); torch.manual_seed(seed); m=Model(k,WIDTH,Y.shape[1]); opt=torch.optim.RMSprop(m.parameters(),lr=.002 if name=='SIDER' else .0005); gen=torch.Generator().manual_seed(seed); best=-1
   for ep in range(1,81):
    for ids in torch.randperm(len(tr),generator=gen).split(256):
     y=yt[ids]; mask=y.isfinite(); p=m(xt[ids]); l=F.binary_cross_entropy_with_logits(p[mask],y[mask]); opt.zero_grad(); l.backward(); opt.step()
    if ep%10==0:
     with torch.no_grad(): score=metrics(Y[va],m(xv).numpy(),tv)[:,0].mean()
     if score>best: best=score; bestep=ep; beststate={a:b.detach().clone() for a,b in m.state_dict().items()}
   m.load_state_dict(beststate)
   with torch.no_grad(): p=m(xe).numpy()
   record(k,p,time.perf_counter()-start,sum(q.numel() for q in m.parameters()),bestep,best)
  for k in MODELS[5:]:
   start=time.perf_counter(); p=np.full((len(te),Y.shape[1]),np.nan); vals=[]
   for j in valid(Y,tr):
    mask=np.isfinite(Y[tr,j]); ids=tr[mask]; vmask=np.isfinite(Y[va,j]); y=Y[ids,j]; best=-1
    for c in ([.1,1,10] if j in tv else [1]):
     if k=='svm': m=SVC(C=c,kernel='precomputed').fit(K[np.ix_(ids,ids)],y); pv=m.decision_function(K[np.ix_(va,ids)]); pe=m.decision_function(K[np.ix_(te,ids)])
     else: m=LogisticRegression(C=c,solver='liblinear',max_iter=1000).fit(X[ids],y); pv=m.decision_function(X[va]); pe=m.decision_function(X[te])
     score=roc_auc_score(Y[va,j][vmask],pv[vmask]) if j in tv else 0
     if score>best: best=score; bestp=pe
    p[:,j]=bestp
    if j in tv: vals.append(best)
   record(k,p,time.perf_counter()-start,None,None,np.mean(vals))
  pd.DataFrame(rows).to_csv(OUT/f'{name}_{f}_metrics.csv',index=False); pd.DataFrame(tasks).to_csv(OUT/f'{name}_{f}_tasks.csv',index=False); pd.DataFrame([splitrow]).to_csv(OUT/f'{name}_{f}_splits.csv',index=False)
  np.savez_compressed(OUT/f'{name}_{f}_pred.npz',train=tr,val=va,test=te,labels=Y[te],groups=groups[te],**pred)
  print(name,f,'done',flush=True)
if __name__=='__main__': work(sys.argv[3],list(map(int,sys.argv[4:])))
