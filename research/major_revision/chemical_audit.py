import io,zipfile,sys,json
from pathlib import Path
import numpy as np,pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse import csr_matrix,vstack
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
import os
R=Path(os.environ.get('JCIM_ROOT','/mnt/data')); O=Path(__file__).parent; src=R/'JCIM_revision_mayor_linux'; RDLogger.DisableLog('rdApp.*')
D={}
for n in ['BACE','BBBP','SIDER','ClinTox','Tox21']:
 z=zipfile.ZipFile(R/('qlstm_fase4_reproducible.zip' if n in ['BACE','BBBP','SIDER'] else 'qlstm_fase6_reproducible.zip')); p=next(x for x in z.namelist() if x.endswith(f'{n}_data.npz')); d=dict(np.load(io.BytesIO(z.read(p)))); a=dict(np.load(src/'data'/f'{n}.npz')); assert np.array_equal(d['X'],a['X']) and np.array_equal(d['Y'],a['Y'],equal_nan=True); D[n]=(d,a)
old=set(np.concatenate([D[n][0]['keys'] for n in ['BACE','BBBP','SIDER']]))
prev=[]; overlap=[]; counts=[]; curation=[]; group_rows=[]; sim=[]
for n,(d,a) in D.items():
 Y=d['Y']; mols=[Chem.MolFromSmiles(x) for x in d['keys']]; assert all(m is not None for m in mols)
 raw=pd.read_csv(R/({'BACE':'bace.csv','BBBP':'BBBP.csv','SIDER':'sider.csv.gz','ClinTox':'clintox.csv.gz','Tox21':'tox21.csv.gz'}[n])); smilescol='mol' if n=='BACE' else 'smiles'; labelcols=({'BACE':['Class'],'BBBP':['p_np']}[n] if n in ['BACE','BBBP'] else [c for c in raw if c not in ['smiles','mol_id']]); assert len(labelcols)==Y.shape[1]; rawY=raw[labelcols].to_numpy(float); groups={}; bad=0
 for j,s in enumerate(raw[smilescol]):
  m=Chem.MolFromSmiles(str(s));
  if m is None:bad+=1;continue
  k=Chem.MolToSmiles(m,isomericSmiles=False);groups.setdefault(k,[]).append((j,Chem.MolToSmiles(m,isomericSmiles=True)))
 conflict=stereoconflict=drop=0
 for k,p in groups.items():
  vals=rawY[[i for i,_ in p]]; v=[]
  for col in vals.T:
   u=np.unique(col[np.isfinite(col)]);conflict+=int(len(u)>1);stereoconflict+=int(len(u)>1 and len(set(t for _,t in p))>1);v.append(u[0] if len(u)==1 else np.nan)
  drop+=int(not np.isfinite(v).any())
 curation.append(dict(dataset=n,raw=len(raw),invalid=bad,duplicate_rows=len(raw)-bad-len(groups),conflicting_endpoint_groups=conflict,conflicting_endpoint_groups_with_distinct_isomeric_smiles=stereoconflict,no_label_removed=drop,retained=len(Y),multifragment_retained=sum(len(Chem.GetMolFrags(m))>1 for m in mols),acyclic=sum(m.GetRingInfo().NumRings()==0 for m in mols)))
 new=np.array([k not in old for k in d['keys']]);
 for f in range(5):
  for part in ['train','val','test']:
   ix=a[f'{part}_{f}'];
   for j,t in enumerate(labelcols):
    z=Y[ix,j];prev.append(dict(dataset=n,fold=f,partition=part,task=j,endpoint=t,positive=int(sum(z==1)),negative=int(sum(z==0)),missing=int(sum(~np.isfinite(z)))))
    if n in ['ClinTox','Tox21'] and part=='test':
     v=z[new[ix]];overlap.append(dict(dataset=n,fold=f,task=j,endpoint=t,positive=int(sum(v==1)),negative=int(sum(v==0)),missing=int(sum(~np.isfinite(v)))))
 # same raw molecular structures, alternative fingerprints; nearest cross-subset similarity per molecule, then quantiles
 for radius,bits in [(2,1024),(3,1024),(6,1024),(6,2048)]:
  fp=rdFingerprintGenerator.GetMorganGenerator(radius=radius,fpSize=bits); X=np.asarray([fp.GetFingerprintAsNumPy(m) for m in mols],dtype=np.float32); s=X.sum(1); N=len(X)
  if radius==6 and bits==1024:assert np.array_equal(X,d['X'])
  K=np.empty((N,N),np.float32)
  for lo in range(0,N,256):
   dot=X[lo:lo+256]@X.T; den=s[lo:lo+256,None]+s[None,:]-dot; K[lo:lo+256]=np.divide(dot,den,out=np.zeros_like(dot),where=den>0)
  for f in range(5):
   for p,q in [('train','val'),('train','test'),('val','test')]:
    ii=a[f'{p}_{f}'];jj=a[f'{q}_{f}']; v=K[np.ix_(ii,jj)]; u=np.r_[v.max(0),v.max(1)];sim.append(dict(dataset=n,radius=radius,bits=bits,fold=f,pair=f'{p}-{q}',max=float(u.max()),q50=np.quantile(u,.5),q90=np.quantile(u,.9),q95=np.quantile(u,.95),q99=np.quantile(u,.99),fraction_ge_06=(u>=.6).mean()))
  if n=='Tox21' and radius==6 and bits==1024:
   # sensitivity defined exclusively by structure: omit empty scaffold equality, retain all similarity edges
   A=vstack([csr_matrix(K[lo:lo+256]>=.6) for lo in range(0,N,256)],format='csr'); nc,comp=connected_components(A,directed=False); parent=np.arange(nc)
   def root(x):
    while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
    return x
   first={}
   for i,g in enumerate(d['G']):
    if not g:continue
    if g in first:parent[root(comp[i])]=root(comp[first[g]])
    else:first[g]=i
   newgrp=np.unique([root(c) for c in comp],return_inverse=True)[1];newfold=np.empty(N,int)
   for f,(_,te) in enumerate(GroupKFold(n_splits=5).split(X,Y,newgrp)):newfold[te]=f
   for scheme,gg,ff in [('original',d['groups'],d['folds']),('nonempty_scaffold',newgrp,newfold)]:
    for i in np.unique(gg):
     ix=np.flatnonzero(gg==i);assert len(np.unique(ff[ix]))==1;group_rows.append(dict(scheme=scheme,component=int(i),fold=int(ff[ix[0]]),size=len(ix),acyclic=int((d['G'][ix]=='').sum())))
   new={'X':X,'Y':Y};
   for f in range(5):
    ix=[np.where(newfold!=f)[0],np.where(newfold==((f+1)%5))[0],np.where(newfold==f)[0]];tr=np.where((newfold!=f)&(newfold!=(f+1)%5))[0];new.update({f'train_{f}':tr,f'val_{f}':ix[1],f'test_{f}':ix[2]}); assert K[np.ix_(ix[2],ix[0])].max()<.6
   np.savez_compressed(O/'Tox21_alternative_private.npz',**new); print('Tox21 new components',len(set(newgrp)), 'max',np.bincount(newgrp).max(),'fold sizes',np.bincount(newfold),flush=True)
  del K
 print(n,'done',flush=True)
for name,rows in [('prevalence_by_split',prev),('novel_test_prevalence',overlap),('curation',curation),('alternate_similarity',sim),('tox21_components',group_rows)]:pd.DataFrame(rows).to_csv(O/f'{name}.csv',index=False)
q=pd.read_csv(R/'qlstm_fase10/distance_all.csv'); q=q[q.model=='ring'].copy();q['negative']=q.n-q.positive; q.groupby(['dataset','lo','hi']).agg(n=('n','sum'),positive=('positive','sum'),negative=('negative','sum'),eligible_pairs=('auc','count')).reset_index().to_csv(O/'similarity_stratum_coverage.csv',index=False)
print(pd.DataFrame(curation).to_string(index=False));print(pd.DataFrame(sim).groupby(['dataset','radius','bits'])['max'].max().to_string())
