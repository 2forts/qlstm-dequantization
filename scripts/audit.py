from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import numpy as np,pandas as pd,hashlib,json
from sklearn.metrics import roc_auc_score, average_precision_score
import sys
root=Path(sys.argv[1]); out=Path(__file__).parent
rows=[]; splits=[]; tasks=[]
for ds in ['BACE','BBBP','SIDER','ClinTox','Tox21']:
 phases=[4,5] if ds in ['BACE','BBBP','SIDER'] else [6]
 d=np.load(root/(f'qlstm_fase4/data/{ds}_data.npz' if phases[0]==4 else f'qlstm_fase6/{ds}_data.npz')); X,Y,G=d['X'],d['Y'],d['G']; counts=np.zeros(len(Y),int)
 for f in range(5):
  reference=None
  for ph in phases:
   p=root/f'qlstm_fase{ph}'; a=np.load(p/f'{ds}_{f}_pred.npz'); m=pd.read_csv(p/f'{ds}_{f}_metrics.csv'); t=pd.read_csv(p/f'{ds}_{f}_tasks.csv'); tr,va,te=[a[k] for k in ['train','val','test']]
   assert np.array_equal(Y[te],a['labels'],equal_nan=True)
   if reference is None:
    reference=(tr,va,te); counts[te]+=1; assert len(np.unique(np.r_[tr,va,te]))==len(Y)==len(tr)+len(va)+len(te)
    maxs=[]
    for l,r in [(tr,va),(tr,te),(va,te)]:
     assert not set(G[l])&set(G[r]); best=0
     for block in np.array_split(l,max(1,len(l)//256)):
      dot=X[block]@X[r].T; den=X[block].sum(1)[:,None]+X[r].sum(1)[None,:]-dot; v=np.divide(dot,den,out=np.zeros_like(dot),where=den>0); best=max(best,float(v.max()))
     assert best<.60; maxs.append(best)
    splits.append(dict(dataset=ds,fold=f,train=len(tr),validation=len(va),test=len(te),test_groups=len(np.unique(a['groups'])),max_train_val=maxs[0],max_train_test=maxs[1],max_val_test=maxs[2]))
   else: assert all(np.array_equal(x,y) for x,y in zip(reference,(tr,va,te)))
   eligible=[j for j in range(Y.shape[1]) if all(len(np.unique(Y[ix,j][np.isfinite(Y[ix,j])]))==2 for ix in [tr,te])]
   for _,r in m.iterrows():
    scores=[]; pred=a[r.model]
    for j in eligible:
     mask=np.isfinite(Y[te,j]); yy=Y[te,j][mask]; pp=pred[mask,j]; assert np.isfinite(pp).all(); auc=roc_auc_score(yy,pp); ap=average_precision_score(yy,pp); old=t[(t.model==r.model)&(t.task==j)].iloc[0]; err=max(abs(auc-old.auc),abs(ap-old.ap)); tasks.append(dict(dataset=ds,fold=f,model=r.model,task=j,auc=auc,ap=ap,error=err)); scores.append((auc,ap))
    assert len(scores)==r.tasks
    auc,ap=np.mean(scores,axis=0); rows.append(dict(dataset=ds,fold=f,model=r.model,phase=ph,auc=auc,ap=ap,val_auc=r.val_auc,error=max(abs(auc-r.auc),abs(ap-r.ap))))
 assert (counts==1).all()
r=pd.DataFrame(rows); t=pd.DataFrame(tasks); s=pd.DataFrame(splits); assert r.error.max()<1e-12 and t.error.max()<1e-12
r.to_csv(out/'audited_metrics.csv',index=False); t.to_csv(out/'audited_tasks.csv',index=False); s.to_csv(out/'audited_splits.csv',index=False)
order=['no_cnot','block2','block4','block8','block16','block32','ring']; selected=r[r.model.isin(order)].assign(order=lambda x:x.model.map({k:i for i,k in enumerate(order)})).sort_values(['dataset','fold','val_auc','order'],ascending=[True,True,False,True]).groupby(['dataset','fold']).head(1).copy(); selected.to_csv(out/'selected_sizes.csv',index=False)
for ds,ph in [('BACE',5),('BBBP',5),('SIDER',5),('ClinTox',6),('Tox21',6)]:
 old=pd.read_csv(root/f'qlstm_fase{ph}/validation_selected.csv'); old=old[old.dataset==ds]; print(ds,old.columns.tolist()); assert np.allclose(old.sort_values('fold').auc,selected[selected.dataset==ds].sort_values('fold').auc)
print('metrics',len(r),'tasks',len(t),'max errors',r.error.max(),t.error.max(),'splits',len(s),'max similarity',s.filter(like='max_').max().max()); print(r.groupby(['dataset','model']).auc.mean().unstack().round(4));print(s.to_string(index=False))
