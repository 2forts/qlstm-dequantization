import pathlib,sys,zipfile,io
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
P=pathlib.Path(__file__).resolve().parent
models=['no_cnot','block2','block4','block8','block16','block32','ring']
old=set()
if len(sys.argv)>1:
 with zipfile.ZipFile(sys.argv[1]) as z:
  for n in ['BACE','BBBP','SIDER']: old.update(np.load(io.BytesIO(z.read(n+'_data.npz')))['keys'])
summary=[]; selected=[]; sensitivity=[]; comparison=[]; allmetrics=[]; alltasks=[]; allsplits=[]
for n in ['ClinTox','Tox21']:
 files=sorted(P.glob(f'{n}_*_metrics.csv'))
 if not files: continue
 d=pd.concat([pd.read_csv(p) for p in files],ignore_index=True); allmetrics.append(d)
 data=np.load(P/f'{n}_data.npz'); keys=data['keys']; novel=np.array([k not in old for k in keys]); ds=[]
 for f in sorted(d.fold.unique()):
  x=d[d.fold==f]; choices=x[x.model.isin(models)].copy(); choices['order']=choices.model.map({m:i for i,m in enumerate(models)}); best=choices.sort_values(['val_auc','order'],ascending=[False,True]).iloc[0].to_dict(); best['chosen_model']=best['model']; best['model']='validation_selected'; selected.append(best); ds.append(best)
  a=np.load(P/f'{n}_{f}_pred.npz'); tasks=pd.read_csv(P/f'{n}_{f}_tasks.csv'); alltasks.append(tasks); allsplits.append(pd.read_csv(P/f'{n}_{f}_splits.csv')); tt=tasks.query("model=='ring'").task.to_list(); y=a['labels']; keep=novel[a['test']];
  for k in ['ring','block4','no_cnot','svm','logistic','validation_selected']:
   p=a[best['chosen_model'] if k=='validation_selected' else k]; u=[]; ap=[]
   for j in tt:
    m=keep & np.isfinite(y[:,j]);
    if len(np.unique(y[m,j]))==2: u.append(roc_auc_score(y[m,j],p[m,j])); ap.append(average_precision_score(y[m,j],p[m,j]))
   sensitivity.append(dict(dataset=n,fold=f,model=k,n_new=int(keep.sum()),tasks=len(u),auc=np.mean(u) if u else np.nan,ap=np.mean(ap) if ap else np.nan))
 d=pd.concat([d,pd.DataFrame(ds)],ignore_index=True); w=d.pivot(index='fold',columns='model',values='auc')
 for k in ['block4','no_cnot','validation_selected','svm','logistic']:
  delta=w[k]-w.ring; comparison.append(dict(dataset=n,contrast=k+' - ring',mean_delta=delta.mean(),wins=int((delta>0).sum()),n=len(delta),min_delta=delta.min(),max_delta=delta.max()))
 summary.append(d.groupby(['dataset','model']).agg(n=('auc','size'),auc_mean=('auc','mean'),auc_sd=('auc','std'),ap_mean=('ap','mean'),ap_sd=('ap','std')).reset_index())
for filename,frames in [('summary.csv',summary),('all_metrics.csv',allmetrics),('all_tasks.csv',alltasks),('all_splits.csv',allsplits)]:
 if frames: pd.concat(frames,ignore_index=True).to_csv(P/filename,index=False)
for filename,rows in [('validation_selected.csv',selected),('paired_differences.csv',comparison),('novel_test_sensitivity.csv',sensitivity)]: pd.DataFrame(rows).to_csv(P/filename,index=False)
if sensitivity: pd.DataFrame(sensitivity).groupby(['dataset','model']).agg(n=('auc','count'),auc_mean=('auc','mean'),ap_mean=('ap','mean')).reset_index().to_csv(P/'novel_test_summary.csv',index=False)
print(pd.concat(summary,ignore_index=True).round(4).to_string(index=False)); print(pd.DataFrame(comparison).round(4).to_string(index=False))
