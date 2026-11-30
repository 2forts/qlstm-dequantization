"""Stage and reproduce the major-revision experiments without modifying published results."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys, zipfile
ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'research/major_revision'
RESULTS=ROOT/'results/major_revision'
NAMES=['BACE','BBBP','SIDER','ClinTox','Tox21']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def run(p,*args,env=None): subprocess.run([sys.executable,str(p),*map(str,args)],env=env,check=True)
def stage(w):
    src=w/'JCIM_revision_mayor_linux'; (src/'data').mkdir(parents=True,exist_ok=True)
    shutil.copy2(CODE/'run.py',src/'run.py')
    out=w/'major_audit';out.mkdir(exist_ok=True)
    for n in ('audit.py','check_extensions.py','chemical_audit.py','tox21_sensitivity.py'):shutil.copy2(CODE/n,out/n)
    return src,out

def import_inputs(src,p):
    manifest=json.loads((RESULTS/'original_input_manifest.json').read_text())
    with zipfile.ZipFile(p) as z:
        for n in NAMES:
            data=z.read(f'JCIM_revision_mayor_linux/data/{n}.npz')
            if hashlib.sha256(data).hexdigest()!=manifest[n]['sha256']:raise ValueError(f'Original input hash mismatch: {n}')
            (src/'data'/f'{n}.npz').write_bytes(data)
    (src/'data/manifest.json').write_text(json.dumps(manifest,indent=2))

def regenerate(src,old):
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.model_selection import GroupKFold
    manifest={}
    for n in NAMES:
        initial=n in NAMES[:3]; phase=old/('qlstm_fase4' if initial else 'qlstm_fase6')
        p=phase/'data'/f'{n}_data.npz' if initial else phase/f'{n}_data.npz'
        with np.load(p) as d:
            X,Y=d['X'],d['Y']; data={'X':X,'Y':Y}
            if initial:
                G=d['G']; dot=X@X.T; s=X.sum(1); den=s[:,None]+s[None,:]-dot
                K=np.divide(dot,den,out=np.zeros_like(dot),where=den>0)
                _,grp=connected_components(csr_matrix((K>=.6)|(G[:,None]==G[None,:])),directed=False)
                folds=[te for _,te in GroupKFold(n_splits=5).split(X,Y,grp)]
            else: folds=[np.flatnonzero(d['folds']==f) for f in range(5)]
            for f in range(5):
                te=folds[f]; va=folds[(f+1)%5];tr=np.concatenate([folds[j] for j in range(5) if j not in [f,(f+1)%5]])
                # Preserve index order, not merely set equality. Optional archived predictions for replay diagnostics.
                for part,ids in [('train',tr),('val',va),('test',te)]:data[f'{part}_{f}']=ids
                pred=phase/f'{n}_{f}_pred.npz'
                if pred.exists():
                    with np.load(pred) as a:
                        for part in ('train','val','test'):np.testing.assert_array_equal(a[part],data[f'{part}_{f}'])
                        for k in ('ring','block4','no_cnot','mlp'):
                            if k in a:data[f'old_{k}_{f}']=a[k]
            dest=src/'data'/f'{n}.npz';np.savez_compressed(dest,**data)
            manifest[n]=dict(sha256=sha(dest),records=len(Y),tasks=Y.shape[1])
    (src/'data/manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Regenerated inputs. Byte hashes may differ from original archive; use original ZIP for the historical audit.')

def copy_evidence(w,ev,names):
    for n in names:
        p=ev/n
        if not p.is_file():raise FileNotFoundError(p)
        q=w/n
        if p.resolve()!=q.resolve():shutil.copy2(p,q)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','train','theory','figures','audit','chemical','tox21'])
    p.add_argument('--work',type=Path,default=ROOT/'work/major_revision')
    p.add_argument('--input-zip',type=Path,help='Original private JCIM_revision_mayor_Linux.zip')
    p.add_argument('--prepared-work',type=Path,help='Original work/ after scripts/reproduce.py prepare (optionally train)')
    p.add_argument('--evidence-dir',type=Path,help='Directory containing original private archives and raw files')
    p.add_argument('--dataset',choices=['all']+NAMES,default='all');p.add_argument('--fold',choices=['all','0','1','2','3','4'],default='all')
    p.add_argument('--seeds',type=int,choices=range(1,6),default=5);p.add_argument('--models',choices=['all','main','controls'],default='all');p.add_argument('--device',choices=['cpu','cuda','auto'],default='auto');p.add_argument('--smoke',action='store_true')
    a=p.parse_args();w=a.work.resolve();w.mkdir(parents=True,exist_ok=True);src,out=stage(w);env=dict(os.environ,JCIM_ROOT=str(w))
    if a.command=='prepare':
        if bool(a.input_zip)==bool(a.prepared_work):p.error('choose exactly one of --input-zip or --prepared-work')
        if a.input_zip:import_inputs(src,a.input_zip)
        else:regenerate(src,a.prepared_work.resolve())
    elif a.command=='train':
        run(src/'run.py','--dataset',a.dataset,'--fold',a.fold,'--seeds',a.seeds,'--models',a.models,'--device',a.device,*(['--smoke'] if a.smoke else []))
    elif a.command=='theory':run(out/'check_extensions.py',env=env)
    elif a.command=='figures':run(CODE/'figures.py',RESULTS,w/'figures_build')
    elif a.command=='audit':
        if not a.evidence_dir:p.error('audit requires --evidence-dir with the two historical result ZIPs')
        copy_evidence(w,a.evidence_dir,['revision_results.zip','revision_results2.zip']);run(out/'audit.py',env=env)
    elif a.command=='chemical':
        if not a.evidence_dir:p.error('chemical requires --evidence-dir with phase 4/6 ZIPs and five raw files')
        copy_evidence(w,a.evidence_dir,['qlstm_fase4_reproducible.zip','qlstm_fase6_reproducible.zip','bace.csv','BBBP.csv','sider.csv.gz','clintox.csv.gz','tox21.csv.gz'])
        from download_data import verify
        verify(w);d=w/'qlstm_fase10';d.mkdir(exist_ok=True);shutil.copy2(RESULTS/'distance_by_fold_endpoint.csv',d/'distance_all.csv');run(out/'chemical_audit.py',env=env)
    elif a.command=='tox21':run(out/'tox21_sensitivity.py',env=env)
if __name__=='__main__':main()
