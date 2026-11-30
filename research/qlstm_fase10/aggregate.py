"""Audit phase-8/10 added model predictions; aggregate only complete five-fold groups."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import argparse,pathlib, numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
p=argparse.ArgumentParser();p.add_argument('root',type=pathlib.Path);p.add_argument('phase8',type=pathlib.Path);p.add_argument('original_metrics',type=pathlib.Path);p.add_argument('chemprop_metrics',type=pathlib.Path);p.add_argument('--out',type=pathlib.Path,default=pathlib.Path(__file__).parent);a=p.parse_args();out=a.out
for mode in ['trees','fp','fp_svm']:
 rows=[];tasks=[]
 for folder in [a.phase8,out]:
  for path in sorted(folder.glob(f'*_{mode}.csv')):
   ds,fold,_=path.stem.split('_',2);f=int(fold);base=a.root/('qlstm_fase6' if ds in ['ClinTox','Tox21'] else 'qlstm_fase4'); old=np.load(base/f'{ds}_{f}_pred.npz'); pr=np.load(path.with_name(path.stem+'_pred.npz'));assert np.array_equal(old['test'],pr['test']);Y=old['labels']; original=pd.read_csv(path);saved=pd.read_csv(path.with_name(path.stem+'_tasks.csv'))
   for r in original.itertuples(index=False):
    pp=pr[r.model];assert pp.shape==Y.shape;res=[]
    for j in range(Y.shape[1]):
     m=np.isfinite(Y[:,j])&np.isfinite(pp[:,j]);y=Y[m,j];q=pp[m,j]
     if len(np.unique(y))!=2:continue
     auc=roc_auc_score(y,q);ap=average_precision_score(y,q);s=saved[(saved.model==r.model)&(saved.task==j)].iloc[0];err=max(abs(s.auc-auc),abs(s.ap-ap));assert err<1e-12;res.append((auc,ap));tasks.append(dict(dataset=ds,fold=f,model=r.model,task=j,auc=auc,ap=ap,error=err))
    assert len(res)==r.tasks;au,ap=np.mean(res,axis=0);err=max(abs(au-r.auc),abs(ap-r.ap));assert err<1e-12;rows.append(dict(dataset=ds,fold=f,model=r.model,auc=au,ap=ap,tasks=len(res),error=err,time_s=r.time_s))
 d=pd.DataFrame(rows);t=pd.DataFrame(tasks);assert not d.duplicated(['dataset','fold','model']).any();d.to_csv(out/f'{mode}_audited.csv',index=False);t.to_csv(out/f'{mode}_audited_tasks.csv',index=False);s=d.groupby(['dataset','model']).agg(auc=('auc','mean'),sd=('auc','std'),ap=('ap','mean'),ap_sd=('ap','std'),n=('fold','count')).reset_index();s.to_csv(out/f'{mode}_coverage.csv',index=False);s[s.n==5].to_csv(out/f'{mode}_summary.csv',index=False);print(mode,len(d),len(t),max(d.error.max(),t.error.max()),'complete groups',sum(s.n==5))
orig=pd.read_csv(a.original_metrics)[['dataset','fold','model','auc','ap']];chem=pd.read_csv(a.chemprop_metrics).assign(model='Chemprop')[['dataset','fold','model','auc','ap']];trees=pd.read_csv(out/'trees_audited.csv')[['dataset','fold','model','auc','ap']];d=pd.concat([orig,chem,trees]);assert not d.duplicated(['dataset','fold','model']).any();d.to_csv(out/'combined_metrics.csv',index=False);d.groupby(['dataset','model']).agg(auc=('auc','mean'),sd=('auc','std'),ap=('ap','mean'),ap_sd=('ap','std'),n=('fold','count')).reset_index().to_csv(out/'combined_summary.csv',index=False)
# Original distance results, plus newly aligned Chemprop results; aggregation by eligible fold/task, not pooled.
d=pd.concat([pd.read_csv(a.phase8/'distance_all.csv'),pd.read_csv(out/'chemprop_distance.csv')]);d.to_csv(out/'distance_all.csv',index=False);d.groupby(['dataset','lo','hi','model']).agg(auc=('auc','mean'),ap=('ap','mean'),n=('n','sum'),positives=('positive','sum'),eligible_fold_tasks=('auc','count')).reset_index().to_csv(out/'distance_summary.csv',index=False)
d=pd.read_csv(out/'probability_scores.csv');d.groupby(['dataset','model']).agg(brier=('brier','mean'),logloss=('logloss','mean'),n=('n','sum'),fold_tasks=('task','count')).reset_index().to_csv(out/'probability_summary.csv',index=False)
