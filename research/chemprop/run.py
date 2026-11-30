#!/usr/bin/env python3
"""Run the existing JCIM Chemprop benchmark on Linux, without Jupyter."""
import argparse, hashlib, json, os, platform, shutil, subprocess, sys, time, zipfile
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parent
DATASETS=['BACE','BBBP','SIDER','ClinTox','Tox21']

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=str)+'\n')

def verify():
    manifest=json.loads((ROOT/'input_sha256.json').read_text())
    for name,expected in manifest.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f'Input checksum mismatch: {name}')
    print(f'Verified {len(manifest)} input files (25 original folds).',flush=True)

def launch(cmd,dest):
    dump(dest.with_suffix('.command.json'),cmd)
    print('Running:', ' '.join(cmd),flush=True)
    # Inherit terminal so Lightning can show epoch progress. Chemprop writes its own log.
    subprocess.run(cmd+['--logfile',str(dest)],check=True,env={**os.environ,'PYTHONUNBUFFERED':'1'})

def package(out):
    import pandas as pd
    files=sorted(p for p in out.glob('*/*/metrics.csv') if (p.parent/'complete.json').exists())
    if not files: return
    table=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    table.to_csv(out/'all_metrics.csv',index=False)
    summary=table.groupby(['dataset','fold'])[['roc_auc','ap']].mean().reset_index()
    summary.to_csv(out/'fold_summary.csv',index=False)
    print(summary.to_string(index=False),flush=True)
    archive=ROOT/('Chemprop_smoke_results.zip' if out.name=='smoke_results' else 'Chemprop_resultados.zip')
    temp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in [out/'all_metrics.csv',out/'fold_summary.csv',out/'environment.json']:
            if p.exists(): z.write(p,p.relative_to(out))
        for f in files:
            for p in f.parent.iterdir():
                if p.is_file(): z.write(p,p.relative_to(out))
            # Include training configuration and validation logs, not large checkpoint files.
            for p in (f.parent/'model').rglob('*'):
                if p.is_file() and p.suffix in ('.csv','.json','.yaml','.yml','.toml','.log'):
                    z.write(p,p.relative_to(out))
    temp.replace(archive)
    print(f'Exported {len(files)} completed folds: {archive}',flush=True)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--dataset',choices=DATASETS+['all'],default='BACE'); a.add_argument('--fold',choices=['0','1','2','3','4','all'],default='0')
    a.add_argument('--device',choices=['auto','cpu','gpu'],default='auto'); a.add_argument('--workers',type=int,default=0)
    a.add_argument('--threads',type=int,default=min(4,os.cpu_count() or 1)); a.add_argument('--smoke',action='store_true',help='3 epochs, separate output, not paper results')
    a.add_argument('--verify-only',action='store_true'); a.add_argument('--export-only',action='store_true'); args=a.parse_args()
    verify()
    if args.verify_only:return
    if args.threads<1 or args.workers<0:a.error('Invalid worker/thread count')
    os.environ['OMP_NUM_THREADS']=str(args.threads); os.environ['MKL_NUM_THREADS']=str(args.threads); os.environ['OPENBLAS_NUM_THREADS']=str(args.threads)
    import numpy as np, pandas as pd, torch, sklearn, importlib.metadata as im
    from sklearn.metrics import roc_auc_score,average_precision_score
    out=ROOT/('smoke_results' if args.smoke else 'chemprop_results'); out.mkdir(exist_ok=True)
    if args.export_only:package(out);return
    exe=shutil.which('chemprop'); assert exe,'Activate .venv after setup.sh'
    version=im.version('chemprop'); assert version=='2.3.1',f'Expected Chemprop 2.3.1, got {version}'
    device=('gpu' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='gpu' and not torch.cuda.is_available():a.error('CUDA unavailable to PyTorch; check driver/install or use --device cpu')
    env={'python':sys.version,'platform':platform.platform(),'chemprop':version,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if device=='gpu' else None,'accelerator':device,'scikit-learn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'workers':args.workers,'threads':args.threads}
    dump(out/'environment.json',env); print(env,flush=True)
    epochs=3 if args.smoke else 80
    for name in DATASETS if args.dataset=='all' else [args.dataset]:
      for f in range(5) if args.fold=='all' else [int(args.fold)]:
        inp=ROOT/'inputs'/name/str(f); dest=out/name/str(f)
        if (dest/'complete.json').exists() and (dest/'metrics.csv').exists():
            print('Already completed:',name,f,flush=True);continue
        if dest.exists():
            old=dest.with_name(f'{f}.interrupted.{datetime.now():%Y%m%d%H%M%S%f}');dest.rename(old);print('Preserved interrupted attempt:',old,flush=True)
        dest.mkdir(parents=True); dump(dest/'environment.json',env)
        truth=pd.read_csv(inp/'test.csv'); targets=[c for c in truth if c.startswith('task_')]
        model=dest/'model'; seed=str(2026+f)
        # Same model/training arguments as notebook. Tracking metric intentionally left at Chemprop default.
        common=['--accelerator',device,'--devices','1','--num-workers',str(args.workers)]
        cmd=[exe,'train','--data-path',str(inp/'input.csv'),'--task-type','classification','--smiles-columns','smiles','--target-columns',*targets,'--splits-column','split','--output-dir',str(model),'--epochs',str(epochs),'--metrics','roc','--data-seed',seed,'--pytorch-seed',seed,*common,'--save-data-splits']
        start=time.perf_counter();launch(cmd,dest/'training.log');duration=time.perf_counter()-start
        models=list(model.rglob('*.pt'))
        if len(models)!=1:raise RuntimeError(f'Expected exactly one .pt model; found {models}')
        pred=dest/'predictions.csv'
        launch([exe,'predict','--test-path',str(inp/'test.csv'),'--model-paths',str(models[0]),'--preds-path',str(pred),'--smiles-columns','smiles',*common],dest/'prediction.log')
        P=pd.read_csv(pred)
        assert len(P)==len(truth) and P.smiles.equals(truth.smiles),'Prediction order mismatch'
        rows=[]
        for target in targets:
            y=truth[target].to_numpy();p=P[target].to_numpy();mask=np.isfinite(y)
            assert np.isfinite(p[mask]).all() and ((p[mask]>=0)&(p[mask]<=1)).all()
            if len(np.unique(y[mask]))<2:continue
            rows.append({'dataset':name,'fold':f,'task':target,'n':int(mask.sum()),'roc_auc':roc_auc_score(y[mask],p[mask]),'ap':average_precision_score(y[mask],p[mask])})
        assert rows,'No eligible endpoints'
        pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False);dump(dest/'timing.json',{'train_wall_seconds':duration});dump(dest/'complete.json',{'epochs_requested':epochs,'seed':int(seed),'smoke':args.smoke})
        package(out)
if __name__=='__main__':main()
