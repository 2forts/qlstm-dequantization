import hashlib,io,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
import os
R=Path(os.environ.get('JCIM_ROOT','/mnt/data')); O=Path(__file__).parent; src=R/'JCIM_revision_mayor_linux'; A=zipfile.ZipFile(R/'revision_results.zip'); B=zipfile.ZipFile(R/'revision_results2.zip')
key=['dataset','fold','seed_index','model']; names=['BACE','BBBP','SIDER','ClinTox','Tox21']; models=['no_cnot','block4','ring','mlp','tanh_gate']
assert A.testzip() is None and B.testzip() is None
ma={n for n in A.namelist() if '/' in n}; mb={n for n in B.namelist() if '/' in n}; assert ma<=mb; changed=[n for n in ma if A.read(n)!=B.read(n)]; assert not changed, changed
assert A.read('environment.json')==B.read('environment.json'); env=json.loads(B.read('environment.json')); assert env['script_sha256']==hashlib.sha256((src/'run.py').read_bytes()).hexdigest()
manifest=json.loads((src/'data/manifest.json').read_text()); data={}
for n in names:
 p=src/'data'/f'{n}.npz'; assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest[n]['sha256']; data[n]=dict(np.load(p))
read=lambda n:pd.read_csv(io.BytesIO(B.read(n)))
M=read('all_metrics.csv'); T=read('all_tasks.csv'); D=read('all_diagnostics.csv'); G=read('all_gradients.csv'); expected={(n,f,s,k) for n in names for f in range(5) for s in range(5) for k in models}; assert set(map(tuple,M[key].to_numpy()))==expected and len(M)==625
assert (M.epochs==80).all() and (M.seed==2026+M.fold+1000*M.seed_index).all(); assert (M.device=='cuda').all(); Tidx=T.set_index(key+['task']); assert Tidx.index.is_unique; rows=[]; err=0.; taskerr=0.; olderr=0.; taskcount=0
for r in M.itertuples(index=False):
 n,f,s,k=r.dataset,r.fold,r.seed_index,r.model; p=f'{n}/{f}/seed_{s}/{k}/'; d=data[n]; Y=d['Y']; tr,va,te=[d[f'{a}_{f}'] for a in ['train','val','test']]; pred=np.load(io.BytesIO(B.read(p+'predictions.npz'))); assert np.array_equal(pred['test'],te) and np.array_equal(pred['labels'],Y[te],equal_nan=True); logits=pred['logits']; assert logits.shape==Y[te].shape and np.isfinite(logits).all(); hist=read(p+'history.csv'); assert list(hist.epoch)==list(range(10,81,10)); best=hist.iloc[hist.val_auc.argmax()]; assert best.epoch==r.epoch and abs(best.val_auc-r.val_auc)<1e-14; done=json.loads(B.read(p+'done.json')); assert done['epoch']==r.epoch and abs(done['auc']-r.auc)<1e-14; auc=[];ap=[]
 for j in range(Y.shape[1]):
  a=Y[tr,j]; b=Y[te,j]; m=np.isfinite(b)
  if len(np.unique(a[np.isfinite(a)]))!=2 or len(np.unique(b[m]))!=2: continue
  u=roc_auc_score(b[m],logits[m,j]); v=average_precision_score(b[m],logits[m,j]); t=Tidx.loc[(n,f,s,k,j)]; assert t.positives==sum(b==1) and t.negatives==sum(b==0); taskerr=max(taskerr,abs(t.auc-u),abs(t.ap-v)); auc.append(u);ap.append(v);taskcount+=1
 err=max(err,abs(np.mean(auc)-r.auc),abs(np.mean(ap)-r.ap)); rows.append(dict(dataset=n,fold=f,seed_index=s,model=k,auc=np.mean(auc),ap=np.mean(ap)))
 if s==0 and f'old_{k}_{f}' in d:
  olderr=max(olderr,abs(np.max(np.abs(logits-d[f'old_{k}_{f}']))-r.old_prediction_max_abs))
assert taskcount==len(T) and err<1e-12 and taskerr<1e-12 and olderr<1e-12
# cross-check phases/diagnostics and gradient coverage
phases={'initial','epoch_10','epoch_40','epoch_80','selected'}
assert len(G)==625*5 and not G.duplicated(key+['phase']).any() and set(G.phase)==phases
assert len(D)==125*5*4*(1+3+63+1) # b4 orders 2,3,4; ring 2..64
assert not D.duplicated(key+['phase','stage','order']).any()
assert np.isfinite(D.select_dtypes('number')).all().all()
assert (D.jacobian_row_norm_sq>=0).all()
M=pd.DataFrame(rows).merge(M.drop(columns=['auc','ap']),on=key); M.to_csv(O/'audited_metrics.csv',index=False)
T.to_csv(O/'audited_tasks.csv',index=False)
F=M.groupby(['dataset','model','fold'])[['auc','ap']].mean(); S=M.groupby(['dataset','model','fold'])[['auc','ap']].std(); out=F.groupby(level=[0,1]).mean().add_suffix('_mean').join(F.groupby(level=[0,1]).std().add_suffix('_fold_sd')).join(S.groupby(level=[0,1]).mean().add_suffix('_within_fold_seed_sd'));out.to_csv(O/'seed_summary.csv'); print(out.round(4).to_string())
wide=M.pivot(index=['dataset','fold','seed_index'],columns='model',values=['auc','ap']); contrasts=[]; foldrows=[]
for metric in ['auc','ap']:
 for ref in ['ring','no_cnot','mlp','tanh_gate']:
  d=(wide[metric]['block4']-wide[metric][ref]).rename('delta').reset_index()
  for n,a in d.groupby('dataset'):
   f=a.groupby('fold').delta.mean(); contrasts.append(dict(dataset=n,metric=metric,reference=ref,mean=a.delta.mean(),fold_sd=f.std(),within_fold_seed_sd=a.groupby('fold').delta.std().mean(),wins=int((a.delta>0).sum()),ties=int((a.delta==0).sum()),n=25,fold_wins=int((f>0).sum())))
   for fold,v in f.items():foldrows.append(dict(dataset=n,metric=metric,reference=ref,fold=fold,delta=v))
pd.DataFrame(contrasts).to_csv(O/'paired_contrasts.csv',index=False);pd.DataFrame(foldrows).to_csv(O/'paired_by_fold.csv',index=False);print(pd.DataFrame(contrasts).query('metric=="auc"').round(4).to_string(index=False))
# row-count weighted diagnostics per fit; then aggregate equally across folds/seeds
cols=['z_second_moment','z_between_molecule_var','jacobian_row_norm_sq']; gkey=key+['phase','stage']; weighted=D.copy();
for c in cols: weighted[c]*=weighted.rows
q=weighted.groupby(gkey)[cols+['rows']].sum();q[cols]=q[cols].div(q.rows,axis=0);q=q.reset_index();q.groupby(['dataset','model','phase','stage'])[cols].mean().to_csv(O/'diagnostics_weighted.csv'); D.groupby(['dataset','model','phase','stage','order'])[cols+['angle_sd']].mean().to_csv(O/'diagnostics_by_order.csv'); G.groupby(['dataset','model','phase'])[G.select_dtypes('number').columns.difference(['fold','seed','seed_index']).tolist()].median().to_csv(O/'gradient_medians.csv');
print('initial final angle min,max',D.query('phase=="initial" and stage=="final" and model in ["no_cnot","block4","ring"]').angle_min.min(),D.query('phase=="initial" and stage=="final" and model in ["no_cnot","block4","ring"]').angle_max.max()); print('time',M.seconds.sum(),M.groupby('model').seconds.mean().to_dict()); print('seed0 auc diff', (M.auc-M.old_auc).abs().max(),M.old_prediction_max_abs.max());
print('diagnostics',len(D),'gradients',len(G)); summary=dict(fits=len(M),task_metrics=taskcount,diagnostics=len(D),gradients=len(G),max_aggregate_error=err,max_task_error=taskerr,old_prediction_diff_audit_error=olderr,shared_files=len(ma),shared_files_changed=len(changed),training_seconds=float(M.seconds.sum()),environment=env);(O/'audit_summary.json').write_text(json.dumps(summary,indent=2)); print(summary)
