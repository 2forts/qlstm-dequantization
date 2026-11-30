import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import argparse,pathlib,zipfile
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
from scipy.special import expit
p=argparse.ArgumentParser();p.add_argument('root',type=pathlib.Path);p.add_argument('archive',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args();rows=[];cal=[]
with zipfile.ZipFile(a.archive) as z:
 for ds in ['BACE','BBBP','SIDER','ClinTox','Tox21']:
  base=a.root/('qlstm_fase6' if ds in ['ClinTox','Tox21'] else 'qlstm_fase4'); d=np.load((base if ds in ['ClinTox','Tox21'] else base/'data')/f'{ds}_data.npz'); X,Y,keys=d['X'],d['Y'],d['keys']
  for f in range(5):
   old=np.load(base/f'{ds}_{f}_pred.npz');tr,te=old['train'],old['test'];pred=pd.read_csv(z.open(f'{ds}/{f}/predictions.csv'));truth=pd.read_csv(z.open(f'{ds}/{f}/model/test.csv')); cols=[c for c in pred if c.startswith('task_')];assert np.array_equal(pred.smiles.to_numpy(),keys[te]);assert np.array_equal(truth[cols].to_numpy(),Y[te],equal_nan=True)
   dot=X[te].astype('float32')@X[tr].astype('float32').T;den=X[te].sum(1)[:,None]+X[tr].sum(1)[None,:]-dot; K=np.divide(dot,den,out=np.zeros_like(dot),where=den>0)
   for j,c in enumerate(cols):
    y=Y[te,j]; pr=pred[c].to_numpy(); valid=np.isfinite(Y[tr,j]);
    if len(np.unique(Y[tr,j][valid]))<2:continue
    near=K[:,valid].max(1)
    for lo,hi in [(0,.2),(.2,.4),(.4,.600001)]:
     m=(near>=lo)&(near<hi)&np.isfinite(y)&np.isfinite(pr);n=int(m.sum());pos=int(y[m].sum());ok=0<pos<n
     rows.append(dict(dataset=ds,fold=f,model='Chemprop',task=j,lo=lo,hi=min(hi,.6),n=n,positive=pos,auc=roc_auc_score(y[m],pr[m]) if ok else np.nan,ap=average_precision_score(y[m],pr[m]) if ok else np.nan))
    m=np.isfinite(y);yy=y[m];
    if len(np.unique(yy))<2:continue
    prevalence=Y[tr,j][valid].mean()
    for k,prob in [('Chemprop',pr),('ring',expit(old['ring'][:,j])),('block4',expit(old['block4'][:,j])),('no_cnot',expit(old['no_cnot'][:,j])),('train_prevalence',np.full(len(y),prevalence))]:
     if not np.isfinite(prob[m]).all():continue
     pp=prob[m];cal.append(dict(dataset=ds,fold=f,task=j,model=k,n=len(yy),brier=brier_score_loss(yy,pp),logloss=log_loss(yy,np.clip(pp,1e-7,1-1e-7),labels=[0,1])))
for name,frame in [('chemprop_distance',pd.DataFrame(rows)),('probability_scores',pd.DataFrame(cal))]:frame.to_csv(a.out/f'{name}.csv',index=False)
