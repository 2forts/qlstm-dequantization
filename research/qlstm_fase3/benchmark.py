"""Independent exploratory benchmark. Run: python benchmark.py /path/to/datasets"""
import sys,pathlib,time,json,hashlib,platform
import numpy as np,pandas as pd,torch,sklearn
from torch import nn
from torch.nn import functional as F
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import train_test_split,GroupShuffleSplit
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
P=pathlib.Path(__file__).resolve().parent; D=pathlib.Path(sys.argv[1]); torch.set_num_threads(1); RDLogger.DisableLog('rdApp.*')
class Model(nn.Module):
 def __init__(self,k,t):
  super().__init__(); self.k=k; self.enc=nn.Linear(1024,8); self.out=nn.Linear(8,t)
  if k=='mlp': self.layer=nn.Linear(8,8)
  else: self.theta=nn.Parameter(torch.empty(3,8).uniform_(-.2,.2))
 def fn(self,x,t):
  a=torch.cos(x+t)
  if self.k=='ring': return torch.cat([a[...,1:].prod(-1,keepdim=True),a.cumprod(-1)[...,1:]],-1)
  if self.k=='local': return a*(1+torch.roll(a,-1,-1))/2
  return a
 def forward(self,x):
  a=self.enc(x)
  if self.k=='mlp': h=torch.tanh(self.layer(a))
  else:
   i=torch.sigmoid(self.fn(a,self.theta[0])); c=i*torch.tanh(self.fn(a,self.theta[1])); o=torch.sigmoid(self.fn(a,self.theta[2])); h=self.fn(o*torch.tanh(c),self.theta[2])
  return self.out(h)
def load(fn,sm,cols):
 d=pd.read_csv(D/fn); cols=cols or [c for c in d if c!=sm]; fp=rdFingerprintGenerator.GetMorganGenerator(radius=6,fpSize=1024); groups={}; bad=0
 for i,s in enumerate(d[sm]):
  m=Chem.MolFromSmiles(str(s))
  if m is None: bad+=1; continue
  groups.setdefault(Chem.MolToSmiles(m,isomericSmiles=False),[]).append(i)
 X=[]; Y=[]; G=[]; keys=[]; conflict=0; drop=0
 for key,ids in groups.items():
  y=[]
  for v in d.loc[ids,cols].to_numpy(float).T:
   u=np.unique(v[np.isfinite(v)]); conflict+=len(u)>1; y.append(u[0] if len(u)==1 else np.nan)
  if not np.isfinite(y).any(): drop+=1; continue
  m=Chem.MolFromSmiles(key); X.append(fp.GetFingerprintAsNumPy(m)); Y.append(y); G.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m)); keys.append(key)
 X=np.array(X,np.float32); Y=np.array(Y,np.float32); G=np.array(G)
 meta=dict(raw=len(d),invalid=bad,duplicate_rows=len(d)-bad-len(groups),conflicts=conflict,removed_no_labels=drop,clean=len(X),scaffolds=len(set(G)),acyclic=int((G=='').sum()),tasks=cols,positives=np.nansum(Y,0).astype(int).tolist(),missing=np.isnan(Y).sum(0).tolist(),sha256=hashlib.sha256((D/fn).read_bytes()).hexdigest())
 return X,Y,G,keys,meta
def kernel(a,b):
 dot=a@b.T; den=a.sum(1)[:,None]+b.sum(1)[None,:]-dot; return np.divide(dot,den,out=np.zeros_like(dot),where=den>0)
def main():
 rows=[]; details=[]; splits=[]; preds=[]; meta={}; epochs=30
 for name,fn,sm,cols in [('BACE','bace.csv','mol',['Class']),('BBBP','BBBP.csv','smiles',['p_np']),('SIDER','sider.csv.gz','smiles',None)]:
  X,Y,G,keys,m=load(fn,sm,cols); meta[name]=m; (P/'metadata.json').write_text(json.dumps(dict(datasets=meta,versions=dict(torch=torch.__version__,rdkit=rdBase.rdkitVersion,sklearn=sklearn.__version__,numpy=np.__version__,python=platform.python_version()),epochs=epochs,width=8,lr=.003,optimizer='Adam',seeds=[0,1,2]),indent=2)); print('DATA',name,{k:v for k,v in m.items() if k not in ['tasks','positives','missing','sha256']},flush=True)
  for split in ['random','scaffold']:
   for seed in range(3):
    if split=='random': tr,te=train_test_split(np.arange(len(X)),test_size=.2,random_state=seed,stratify=Y[:,0] if Y.shape[1]==1 else None)
    else: tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(X,Y,G))
    overlap=len(set(G[tr])&set(G[te])); fp_overlap=len(set(map(bytes,X[tr].astype('uint8')))&set(map(bytes,X[te].astype('uint8')))); assert split!='scaffold' or overlap==0
    splits.extend(dict(dataset=name,split=split,seed=seed,smiles=keys[i],partition=part,scaffold=G[i]) for part,ix in [('train',tr),('test',te)] for i in ix)
    valid=[j for j in range(Y.shape[1]) if len(np.unique(Y[tr,j][np.isfinite(Y[tr,j])]))==2 and len(np.unique(Y[te,j][np.isfinite(Y[te,j])]))==2]
    K=kernel(X[tr],X[tr]); KT=kernel(X[te],X[tr])
    for kind in ['ring','no_cnot','local','mlp','logistic','tanimoto_svm']:
     start=time.perf_counter(); torch.manual_seed(seed); params=None
     if kind in ['ring','no_cnot','local','mlp']:
      model=Model(kind,Y.shape[1]); params=sum(p.numel() for p in model.parameters()); opt=torch.optim.Adam(model.parameters(),lr=.003); xt=torch.tensor(X[tr]); yt=torch.tensor(Y[tr]); gen=torch.Generator().manual_seed(seed)
      for ep in range(epochs):
       for ix in torch.randperm(len(tr),generator=gen).split(256):
        y=yt[ix]; mask=y.isfinite(); logits=model(xt[ix]); loss=F.binary_cross_entropy_with_logits(logits[mask],y[mask]); opt.zero_grad(); loss.backward(); opt.step()
      with torch.no_grad(): pred=model(torch.tensor(X[te])).numpy()
     else:
      pred=np.full((len(te),Y.shape[1]),np.nan)
      for j in valid:
       mask=np.isfinite(Y[tr,j]); y=Y[tr,j][mask]
       if kind=='logistic':
        model=LogisticRegression(solver='liblinear',C=1,max_iter=1000).fit(X[tr][mask],y); pred[:,j]=model.decision_function(X[te]); params=1025*len(valid)
       else:
        model=SVC(kernel='precomputed',C=1).fit(K[np.ix_(mask,mask)],y); pred[:,j]=model.decision_function(KT[:,mask])
     aucs=[]; aps=[]
     for j in valid:
      mask=np.isfinite(Y[te,j]); y=Y[te,j][mask]; p=pred[:,j][mask]; auc=roc_auc_score(y,p); ap=average_precision_score(y,p); aucs.append(auc); aps.append(ap)
      details.append(dict(dataset=name,split=split,seed=seed,model=kind,task=m['tasks'][j],auc=auc,ap=ap,n=len(y),positive=int(y.sum())))
      preds.extend(dict(dataset=name,split=split,seed=seed,model=kind,task=m['tasks'][j],smiles=keys[i],label=int(yy),score=float(pp)) for i,yy,pp in zip(te[mask],y,p))
     row=dict(dataset=name,split=split,seed=seed,model=kind,train=len(tr),test=len(te),scaffold_overlap=overlap,fingerprint_overlap=fp_overlap,tasks=len(valid),auc=np.mean(aucs),ap=np.mean(aps),params=params,seconds=time.perf_counter()-start); rows.append(row); print(name,split,seed,kind,round(row['auc'],4),round(row['ap'],4),round(row['seconds'],2),flush=True)
     pd.DataFrame(rows).to_csv(P/'results.csv',index=False)
  pd.DataFrame(details).to_csv(P/'per_task.csv',index=False); pd.DataFrame(splits).to_csv(P/'splits.csv',index=False); pd.DataFrame(preds).to_csv(P/'predictions.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})
if __name__=='__main__': main()
