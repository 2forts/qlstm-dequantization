import argparse, json, zipfile, pathlib
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
p=argparse.ArgumentParser(); p.add_argument('--archive',default='/mnt/data/Chemprop_resultados.zip'); p.add_argument('--inputs',default='/mnt/data/JCIM_Chemprop_Linux/inputs'); p.add_argument('--previous',default='/mnt/data/JCIM_project/audited_metrics.csv'); p.add_argument('--out',default=str(pathlib.Path(__file__).parent)); a=p.parse_args(); out=pathlib.Path(a.out); out.mkdir(exist_ok=True,parents=True)
rows=[]; checks=[]
with zipfile.ZipFile(a.archive) as z:
 assert z.testzip() is None
 def read(n): return pd.read_csv(z.open(n))
 for ds in ['BACE','BBBP','SIDER','ClinTox','Tox21']:
  for f in range(5):
   pre=f'{ds}/{f}/'; original=pd.read_csv(pathlib.Path(a.inputs)/ds/str(f)/'input.csv'); pred=read(pre+'predictions.csv'); targets=[c for c in original if c.startswith('task_')]; saved=read(pre+'metrics.csv'); complete=json.loads(z.read(pre+'complete.json')); assert complete['epochs_requested']==80 and not complete['smoke']; assert complete['seed']==2026+f
   for split in ['train','val','test']:
    source=original[original.split==split].reset_index(drop=True); actual=read(pre+'model/'+split+'.csv'); pd.testing.assert_frame_equal(source[actual.columns],actual,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
   truth=original[original.split=='test'].reset_index(drop=True); assert pred.smiles.equals(truth.smiles); assert pred.smiles.is_unique
   history=read(pre+'model/model_0/trainer_logs/version_0/metrics.csv'); assert history.epoch.max()==79 and history.epoch.nunique()==80
   for t in targets:
    y=truth[t].to_numpy(); pr=pred[t].to_numpy(); assert np.isfinite(pr).all() and ((pr>=0)&(pr<=1)).all(); m=np.isfinite(y); y=y[m]; pr=pr[m]
    if len(np.unique(y))<2: continue
    auc=roc_auc_score(y,pr); ap=average_precision_score(y,pr); s=saved[saved.task==t].iloc[0]; assert int(s.n)==len(y); rows.append(dict(dataset=ds,fold=f,task=t,n=len(y),positives=int(y.sum()),auc=auc,ap=ap,brier=brier_score_loss(y,pr),auc_error=abs(auc-s.roc_auc),ap_error=abs(ap-s.ap)))
   assert len([r for r in rows if r['dataset']==ds and r['fold']==f])==len(saved)
   checks.append(dict(dataset=ds,fold=f,train_n=int((original.split=='train').sum()),val_n=int((original.split=='val').sum()),test_n=len(truth),epochs=int(history.epoch.nunique()),train_seconds=json.loads(z.read(pre+'timing.json'))['train_wall_seconds']))
 tab=pd.DataFrame(rows); folds=tab.groupby(['dataset','fold'])[['auc','ap','brier']].mean().reset_index(); checks=pd.DataFrame(checks); orig=read('fold_summary.csv'); merged=folds.merge(orig,on=['dataset','fold']); assert np.allclose(merged.auc,merged.roc_auc,atol=1e-12) and np.allclose(merged.ap_x,merged.ap_y,atol=1e-12)
 print('tasks',len(tab),'max diff',tab[['auc_error','ap_error']].max().to_dict()); print(checks.groupby('dataset').train_seconds.agg(['sum','mean','min','max'])); print('total',checks.train_seconds.sum()); print(folds.groupby('dataset')[['auc','ap','brier']].agg(['mean','std']).to_string());
 prev=pd.read_csv(a.previous); comp=pd.concat([prev[['dataset','fold','model','auc','ap']],folds.assign(model='Chemprop')[['dataset','fold','model','auc','ap']]],ignore_index=True); print(comp.groupby(['dataset','model']).auc.mean().unstack().to_string()); print('paired wins',comp.pivot(index=['dataset','fold'],columns='model',values='auc').assign(d=lambda x:x.Chemprop-x.svm if 'svm' in x else np.nan).to_string());
 for name,frame in [('task_metrics',tab),('fold_metrics',folds),('checks',checks),('combined_comparison',comp),('summary',comp.groupby(['dataset','model'])[['auc','ap']].agg(['mean','std']).reset_index())]: frame.to_csv(out/(name+'.csv'),index=False)
