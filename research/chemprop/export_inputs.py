import sys,pathlib,hashlib,json,numpy as np,pandas as pd
root=pathlib.Path(sys.argv[1]); dest=pathlib.Path(__file__).resolve().parent
for name in ['BACE','BBBP','SIDER','ClinTox','Tox21']:
 new=name in ['ClinTox','Tox21'];base=root/('qlstm_fase6' if new else 'qlstm_fase4');d=np.load((base if new else base/'data')/f'{name}_data.npz');Y=d['Y'];keys=d['keys'];targets=[f'task_{i}' for i in range(Y.shape[1])]
 for f in range(5):
  p=np.load(base/f'{name}_{f}_pred.npz');split=np.full(len(Y),'',dtype='<U5')
  for k in ['train','val','test']:split[p[k]]=k
  assert (split!='').all() and np.array_equal(Y[p['test']],p['labels'],equal_nan=True)
  df=pd.DataFrame(Y,columns=targets);df.insert(0,'smiles',keys);df['split']=split
  path=dest/'inputs'/name/str(f);path.mkdir(parents=True,exist_ok=True);df.to_csv(path/'input.csv',index=False);df[df.split=='test'].drop(columns='split').to_csv(path/'test.csv',index=False)
expected=json.loads((dest/'input_sha256.json').read_text())
for name,h in expected.items():assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==h,name
print('Verified all 50 input checksums')
