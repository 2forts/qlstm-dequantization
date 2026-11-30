import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='1'
import sys, pathlib,json,hashlib,platform
import numpy as np,pandas as pd,sklearn
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.sparse import csr_matrix,vstack
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
P=pathlib.Path(__file__).resolve().parent; D=pathlib.Path(sys.argv[1]); RDLogger.DisableLog('rdApp.*')
for name in ['ClinTox','Tox21']:
 fn=D/(name.lower()+'.csv.gz'); d=pd.read_csv(fn); cols=[c for c in d if c not in ['smiles','mol_id']]; fp=rdFingerprintGenerator.GetMorganGenerator(radius=6,fpSize=1024); groups={}; bad=0
 for i,s in enumerate(d.smiles):
  m=Chem.MolFromSmiles(str(s))
  if m is None: bad+=1; continue
  groups.setdefault(Chem.MolToSmiles(m,isomericSmiles=False),[]).append(i)
 X=[]; Y=[]; G=[]; keys=[]; conflict=0; drop=0; yy=d[cols].to_numpy(float)
 for key,ids in groups.items():
  y=[]
  for v in yy[ids].T:
   u=np.unique(v[np.isfinite(v)]); conflict+=len(u)>1; y.append(u[0] if len(u)==1 else np.nan)
  if not np.isfinite(y).any(): drop+=1; continue
  m=Chem.MolFromSmiles(key); X.append(fp.GetFingerprintAsNumPy(m)); Y.append(y); G.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m)); keys.append(key)
 X=np.array(X,np.float32); Y=np.array(Y,np.float32); G=np.array(G); s=X.sum(1); N=len(X)
 K=np.lib.format.open_memmap(P/f'{name}_kernel.npy',mode='w+',dtype=np.float32,shape=(N,N)); adj=[]
 for lo in range(0,N,256):
  hi=min(lo+256,N); dot=X[lo:hi]@X.T; den=s[lo:hi,None]+s[None,:]-dot; k=np.divide(dot,den,out=np.zeros_like(dot),where=den>0); K[lo:hi]=k
  adj.append(csr_matrix(k>=.6))
 A=vstack(adj,format='csr'); del adj
 n,comp=connected_components(A,directed=False); del A
 parent=np.arange(n)
 def root(a):
  while parent[a]!=a: parent[a]=parent[parent[a]]; a=parent[a]
  return a
 first={}
 for i,g in enumerate(G):
  if g in first: parent[root(comp[i])]=root(comp[first[g]])
  else: first[g]=i
 groups2=np.array([root(c) for c in comp]); groups2=np.unique(groups2,return_inverse=True)[1]; n=len(set(groups2)); folds=np.empty(N,dtype=int)
 for f,(_,te) in enumerate(GroupKFold(n_splits=5).split(X,Y,groups2)): folds[te]=f
 meta=dict(raw=len(d),invalid=bad,duplicate_rows=len(d)-bad-len(groups),conflicts=conflict,removed_no_labels=drop,clean=N,scaffolds=len(set(G)),acyclic=int((G=='').sum()),tasks=cols,positives=np.nansum(Y,0).astype(int).tolist(),missing=np.isnan(Y).sum(0).tolist(),sha256=hashlib.sha256(fn.read_bytes()).hexdigest(),components=n,fold_sizes=np.bincount(folds).tolist(),versions=dict(python=platform.python_version(),rdkit=rdBase.rdkitVersion,sklearn=sklearn.__version__,numpy=np.__version__))
 (P/f'{name}_metadata.json').write_text(json.dumps(meta,indent=2)); np.savez_compressed(P/f'{name}_data.npz',X=X,Y=Y,G=G,keys=np.array(keys),groups=groups2,folds=folds); K.flush(); del K
 print(name,meta,flush=True)
