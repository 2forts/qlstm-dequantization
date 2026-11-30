import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys,time,pathlib,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from rdkit import Chem,RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
ROOT=pathlib.Path(sys.argv[1]);OUT=pathlib.Path(sys.argv[2]);name=sys.argv[3];mode=sys.argv[4];fs=list(map(int,sys.argv[5:]));new=name in ['ClinTox','Tox21']
base=ROOT/('qlstm_fase6' if new else 'qlstm_fase4');d=np.load((base if new else base/'data')/f'{name}_data.npz');X,Y,keys=d['X'],d['Y'],d['keys']
def valid(ids,j):return len(np.unique(Y[ids,j][np.isfinite(Y[ids,j])]))==2
def scores(ids,p):return [(j,roc_auc_score(Y[ids,j][m],p[m,j]),average_precision_score(Y[ids,j][m],p[m,j])) for j in range(Y.shape[1]) for m in [np.isfinite(Y[ids,j])&np.isfinite(p[:,j])] if len(np.unique(Y[ids,j][m]))==2]
def kernel(a,b):
 out=np.empty((len(a),len(b)),dtype=np.result_type(a,b)); bs=b.sum(1)[None,:]
 for start in range(0,len(a),256):
  aa=a[start:start+256];dot=aa@b.T;den=aa.sum(1)[:,None]+bs-dot;out[start:start+len(aa)]=np.divide(dot,den,out=np.zeros_like(dot),where=den>0)
 return out
if mode=='fp':
 import torch
 from torch import nn
 from torch.nn import functional as F
 torch.set_num_threads(1)
 class Model(nn.Module):
  def __init__(self,k,D,T):
   super().__init__();self.k=k;self.enc=nn.Linear(D,64);self.out=nn.Linear(64,T);self.theta=nn.Parameter(torch.empty(3,64).uniform_(-.2,.2))
  def fn(self,x,j):
   a=torch.cos(x+self.theta[j]);b=self.k
   if b==1:return a
   a=a.reshape(len(a),-1,b);return torch.cat([a[...,1:].prod(-1,keepdim=True),a.cumprod(-1)[...,1:]],-1).reshape(len(a),64)
  def forward(self,x):
   a=self.enc(x);c=torch.sigmoid(self.fn(a,0))*torch.tanh(self.fn(a,1));o=torch.sigmoid(self.fn(a,2));return self.out(self.fn(o*torch.tanh(c),2))
 mols=[Chem.MolFromSmiles(k) for k in keys];fps={}
 for r,D in [(2,1024),(3,1024),(6,2048)]:
  g=rdFingerprintGenerator.GetMorganGenerator(radius=r,fpSize=D);fps[r,D]=np.array([g.GetFingerprintAsNumPy(m) for m in mols],dtype=np.float32)
if mode=='fp_svm':
 from sklearn.svm import SVC
 mols=[Chem.MolFromSmiles(k) for k in keys];fps={}
 for r,D in [(2,1024),(3,1024),(6,2048)]:
  g=rdFingerprintGenerator.GetMorganGenerator(radius=r,fpSize=D);fps[r,D]=np.array([g.GetFingerprintAsNumPy(m) for m in mols],dtype=np.float32)
for f in fs:
 old=np.load(base/f'{name}_{f}_pred.npz');tr,va,te=[old[k] for k in ['train','val','test']];assert np.array_equal(Y[te],old['labels'],equal_nan=True);assert not set(tr)&set(te) and not set(va)&set(te)
 rows=[];pred={};tasks=[]
 def record(k,p,elapsed,**kwargs):
  a=scores(te,p);rows.append(dict(dataset=name,fold=f,model=k,auc=np.mean([v[1] for v in a]),ap=np.mean([v[2] for v in a]),tasks=len(a),time_s=elapsed,**kwargs));tasks.extend(dict(dataset=name,fold=f,model=k,task=j,auc=auc,ap=ap) for j,auc,ap in a);pred[k]=p
 if mode=='trees':
  for k in ['RF','XGB']:
   start=time.perf_counter();p=np.full((len(te),Y.shape[1]),np.nan);configs=[]
   for j in range(Y.shape[1]):
    if not valid(tr,j):continue
    ids=tr[np.isfinite(Y[tr,j])];vm=np.isfinite(Y[va,j]);best=-1
    for opt in ([4,12] if k=='RF' else [3,6]):
     if k=='RF':m=RandomForestClassifier(n_estimators=100,max_depth=opt,max_features='sqrt',random_state=2026+f,n_jobs=1)
     else:m=XGBClassifier(n_estimators=100,max_depth=opt,learning_rate=.05,subsample=.8,colsample_bytree=.8,tree_method='hist',n_jobs=1,random_state=2026+f,eval_metric='logloss')
     m.fit(X[ids],Y[ids,j]);pv=m.predict_proba(X[va])[:,1];s=roc_auc_score(Y[va,j][vm],pv[vm]) if valid(va,j) else 0
     if s>best:best=s;bestp=m.predict_proba(X[te])[:,1];bestopt=opt
    p[:,j]=bestp;configs.append(f'{j}:{bestopt}')
   record(k,p,time.perf_counter()-start,selected=';'.join(configs))
 if mode=='fp':
  for (r,D),x in fps.items():
   xt,yt,xv,xe=map(torch.tensor,[x[tr],Y[tr],x[va],x[te]])
   for b in [4,64]:
    start=time.perf_counter();seed=2026+f;torch.manual_seed(seed);m=Model(b,D,Y.shape[1]);opt=torch.optim.RMSprop(m.parameters(),lr=.0005 if name in ['BACE','BBBP'] else .002);gen=torch.Generator().manual_seed(seed);best=-1
    for ep in range(1,81):
     for ids in torch.randperm(len(tr),generator=gen).split(256):
      y=yt[ids];mask=y.isfinite();p=m(xt[ids]);l=F.binary_cross_entropy_with_logits(p[mask],y[mask]);opt.zero_grad();l.backward();opt.step()
     if ep%10==0:
      with torch.no_grad():pv=m(xv).numpy();s=np.mean([v[1] for v in scores(va,pv) if valid(tr,v[0])])
      if s>best:best=s;beststate={k:v.detach().clone() for k,v in m.state_dict().items()};be=ep
    m.load_state_dict(beststate)
    with torch.no_grad():p=m(xe).numpy();p[:,[j for j in range(Y.shape[1]) if not valid(tr,j)]]=np.nan
    record(f'r{r}_d{D}_b{b}',p,time.perf_counter()-start,epoch=be,val_auc=best,radius=r,bits=D,block=b)
 if mode=='fp_svm':
  for (r,D),x in fps.items():
   start=time.perf_counter();K=kernel(x,x);p=np.full((len(te),Y.shape[1]),np.nan);configs=[]
   for j in range(Y.shape[1]):
    if not valid(tr,j):continue
    ids=tr[np.isfinite(Y[tr,j])];vm=np.isfinite(Y[va,j]);best=-1
    for C in [.1,1,10]:
     m=SVC(C=C,kernel='precomputed').fit(K[np.ix_(ids,ids)],Y[ids,j]);pv=m.decision_function(K[np.ix_(va,ids)]);s=roc_auc_score(Y[va,j][vm],pv[vm]) if valid(va,j) else 0
     if s>best:best=s;bestp=m.decision_function(K[np.ix_(te,ids)]);bestC=C
    p[:,j]=bestp;configs.append(f'{j}:{bestC}')
   record(f'r{r}_d{D}_svm',p,time.perf_counter()-start,selected=';'.join(configs),radius=r,bits=D)
 if mode=='distance':
  K=kernel(X[te],X[tr]);bins=[0,.2,.4,.600001]
  for j in range(Y.shape[1]):
   if not valid(tr,j):continue
   nearest=K[:,np.isfinite(Y[tr,j])].max(1)
   for k in ['ring','block4','no_cnot','svm']:
    p=old[k][:,j]
    for lo,hi in zip(bins[:-1],bins[1:]):
     mask=(nearest>=lo)&(nearest<hi)&np.isfinite(Y[te,j])&np.isfinite(p);y=Y[te,j][mask];s=p[mask];n=len(y);pos=int(y.sum());ok=0<pos<n
     rows.append(dict(dataset=name,fold=f,model=k,task=j,lo=lo,hi=min(hi,.6),n=n,positive=pos,auc=roc_auc_score(y,s) if ok else np.nan,ap=average_precision_score(y,s) if ok else np.nan))
 pd.DataFrame(rows).to_csv(OUT/f'{name}_{f}_{mode}.csv',index=False)
 if pred:
  pd.DataFrame(tasks).to_csv(OUT/f'{name}_{f}_{mode}_tasks.csv',index=False);np.savez_compressed(OUT/f'{name}_{f}_{mode}_pred.npz',test=te,**pred)
 print(name,f,mode,'complete',flush=True)
