"""Paired conditional group bootstrap; no retraining or model-selection uncertainty."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='1'
import pathlib,numpy as np,pandas as pd
P=pathlib.Path(__file__).resolve().parent; R=1000; rng=np.random.default_rng(417)
def boot_auc(y,p,w):
 order=np.argsort(p,kind='stable'); p=p[order]; y=y[order]; w=w[:,order]; neg=w*(1-y); pos=w*y; cn=np.cumsum(neg,axis=1); starts=np.r_[0,1+np.flatnonzero(np.diff(p))]; ends=np.r_[starts[1:]-1,len(p)-1]; lens=ends-starts+1
 prev=np.c_[np.zeros(len(w)),cn][:,starts]; same=cn[:,ends]-prev; u=np.sum(pos*np.repeat(prev+same/2,lens,axis=1),axis=1); den=pos.sum(1)*neg.sum(1); return np.divide(u,den,out=np.full(len(w),np.nan),where=den>0)
rows=[]
for name in ['ClinTox','Tox21']:
 selected=pd.read_csv(P/'validation_selected.csv'); B=[]; obs=[]; groupcounts=[]
 for f in range(5):
  d=np.load(P/f'{name}_{f}_pred.npz'); Y=d['labels']; G=d['groups']; _,g=np.unique(G,return_inverse=True); n=g.max()+1; groupcounts.append(n); W=rng.multinomial(n,np.full(n,1/n),size=R)[:,g]; fold={}; tt=pd.read_csv(P/f'{name}_{f}_tasks.csv').query("model=='ring'").task.to_list(); m=pd.read_csv(P/f'{name}_{f}_metrics.csv').set_index('model'); ksel=selected[(selected.dataset==name)&(selected.fold==f)].chosen_model.iloc[0]; od={}
  for k in ['ring','block4','no_cnot','validation_selected','svm','logistic']:
   a=[]; key=ksel if k=='validation_selected' else k
   for j in tt:
    mask=np.isfinite(Y[:,j]); a.append(boot_auc(Y[mask,j],d[key][mask,j],W[:,mask]))
   fold[k]=np.nanmean(a,axis=0); od[k]=m.loc[key,'auc']
  B.append(fold); obs.append(od)
 for k in ['block4','no_cnot','validation_selected','svm','logistic']:
  diff=np.mean([b[k]-b['ring'] for b in B],axis=0); delta=np.array([b[k]-b['ring'] for b in obs]); lo,hi=np.nanquantile(diff,[.025,.975]); rows.append(dict(dataset=name,contrast=k+' - ring',mean_delta=delta.mean(),lo=lo,hi=hi,wins=int((delta>0).sum()),folds=5,replicates=R,min_test_groups=min(groupcounts),test_groups=';'.join(map(str,groupcounts))))
pd.DataFrame(rows).to_csv(P/'conditional_bootstrap.csv',index=False); print(pd.DataFrame(rows).round(4).to_string(index=False))
