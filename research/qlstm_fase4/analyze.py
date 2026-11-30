"""Conditional paired cluster bootstrap of mean within-fold macro ROC-AUC.
Does not capture retraining or model-selection uncertainty. No hypothesis tests."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='1'
import sys,pathlib,numpy as np,pandas as pd
P=pathlib.Path(sys.argv[1]); R=1000; rng=np.random.default_rng(417); MODELS=['ring','block4','adaptive','no_cnot','svm']

def boot_auc(y,p,w):
 order=np.argsort(p,kind='stable'); p=p[order]; y=y[order]; w=w[:,order]; neg=w*(1-y); pos=w*y; cn=np.cumsum(neg,axis=1); starts=np.r_[0,1+np.flatnonzero(np.diff(p))]; ends=np.r_[starts[1:]-1,len(p)-1]; lens=ends-starts+1
 prev=np.c_[np.zeros(len(w)),cn][:,starts]; same=cn[:,ends]-prev; u=np.sum(pos*np.repeat(prev+same/2,lens,axis=1),axis=1); den=pos.sum(1)*neg.sum(1); return np.divide(u,den,out=np.full(len(w),np.nan),where=den>0)
rows=[]; contrasts=[]
for name in ['BACE','BBBP','SIDER']:
 B=[]
 for f in range(5):
  d=np.load(P/f'{name}_{f}_pred.npz'); Y=d['labels']; G=d['groups']; _,g=np.unique(G,return_inverse=True); n=g.max()+1; W=rng.multinomial(n,np.full(n,1/n),size=R)[:,g]; fold={}
  tt=pd.read_csv(P/f'{name}_{f}_tasks.csv').query("model=='ring'").task.to_list()
  for k in MODELS:
   a=[]
   for j in tt:
    mask=np.isfinite(Y[:,j]); a.append(boot_auc(Y[mask,j],d[k][mask,j],W[:,mask]))
   fold[k]=np.nanmean(a,axis=0)
  B.append(fold)
 data=pd.concat([pd.read_csv(P/f'{name}_{f}_metrics.csv') for f in range(5)])
 for k in MODELS[1:]:
  diff=np.mean([b[k]-b['ring'] for b in B],axis=0); observed=data.pivot(index='fold',columns='model',values='auc'); delta=observed[k]-observed['ring']; lo,hi=np.quantile(diff,[.025,.975]); contrasts.append(dict(dataset=name,contrast=k+' - ring',mean_delta=delta.mean(),lo=lo,hi=hi,wins=int((delta>0).sum()),folds=5,replicates=R))
 for k in MODELS:
  dist=np.mean([b[k] for b in B],axis=0); lo,hi=np.quantile(dist,[.025,.975]); rows.append(dict(dataset=name,model=k,lo=lo,hi=hi))
pd.DataFrame(rows).to_csv(P/'conditional_intervals.csv',index=False); df=pd.DataFrame(contrasts); df.to_csv(P/'paired_cluster_bootstrap.csv',index=False); print(df.round(4).to_string(index=False))
# Aggregate results, no pooled cross-fold scores (different model calibrations).
for typ in ['metrics','tasks','splits']:
 pd.concat([pd.read_csv(P/f'{name}_{f}_{typ}.csv') for name in ['BACE','BBBP','SIDER'] for f in range(5)],ignore_index=True).to_csv(P/f'all_{typ}.csv',index=False)
d=pd.read_csv(P/'all_metrics.csv'); d.groupby(['dataset','model']).agg(n=('auc','size'),auc_mean=('auc','mean'),auc_sd=('auc','std'),ap_mean=('ap','mean'),ap_sd=('ap','std')).reset_index().to_csv(P/'summary.csv',index=False)
