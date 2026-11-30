"""Prepare identical molecular splits and optionally launch Chemprop 2.3.1.
This script's data export is tested; actual Chemprop training is not tested here.
Usage: python chemprop_pending.py ROOT OUT [--run]
ROOT is the extracted QLSTM_evidencia_local_NO_SUBIR.zip directory.
"""
import sys,pathlib,subprocess,shutil
import numpy as np,pandas as pd
root=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
run='--run' in sys.argv
if run and not shutil.which('chemprop'):raise SystemExit('Install chemprop==2.3.1 in a supported Python environment first.')
for name in ['BACE','BBBP','SIDER','ClinTox','Tox21']:
 new=name in ['ClinTox','Tox21'];base=root/('qlstm_fase6' if new else 'qlstm_fase4');d=np.load((base if new else base/'data')/f'{name}_data.npz');Y=d['Y'];keys=d['keys'];targets=[f'task_{i}' for i in range(Y.shape[1])]
 for f in range(5):
  p=np.load(base/f'{name}_{f}_pred.npz');split=np.full(len(Y),'',dtype='<U5')
  for k in ['train','val','test']:split[p[k]]=k
  assert (split!='').all() and np.array_equal(Y[p['test']],p['labels'],equal_nan=True)
  df=pd.DataFrame(Y,columns=targets);df.insert(0,'smiles',keys);df['split']=split
  dest=out/name/str(f);dest.mkdir(parents=True,exist_ok=True);csv=dest/'input.csv';df.to_csv(csv,index=False)
  cmd=['chemprop','train','--data-path',str(csv),'--task-type','classification','--smiles-columns','smiles','--target-columns',*targets,'--splits-column','split','--output-dir',str(dest/'model'),'--epochs','80','--data-seed',str(2026+f)]
  (dest/'command.txt').write_text(' '.join(cmd)+'\n')
  if run:subprocess.run(cmd,check=True)
print('Prepared 25 original train/validation/test partitions. Training only if --run was supplied.')
