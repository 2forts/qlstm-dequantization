"""Paired seed sensitivity and mechanistic diagnostics; uses the archived splits."""
import argparse, hashlib, json, os, platform, time, zipfile
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
import sklearn
ROOT=Path(__file__).resolve().parent
NAMES=['BACE','BBBP','SIDER','ClinTox','Tox21']
MODELS=['no_cnot','block4','ring','mlp','tanh_gate']
class Model(nn.Module):
    def __init__(self,k,t):
        super().__init__(); self.k=k; self.enc=nn.Linear(1024,64); self.out=nn.Linear(64,t)
        if k!='mlp': self.theta=nn.Parameter(torch.empty(3,64).uniform_(-.2,.2))
    def fn(self,x,j,stage,trace):
        u=x+self.theta[j]; a=u.tanh() if self.k=='tanh_gate' else u.cos()
        b={'ring':64,'block4':4}.get(self.k,1)
        if b>1:
            v=a.reshape(a.shape[0],-1,b); z=torch.cat([v[...,1:].prod(-1,keepdim=True),v.cumprod(-1)[...,1:]],-1).reshape_as(a)
        else: z=a
        if trace is not None: trace[stage]=(u,z)
        return z
    def forward(self,x,trace=None):
        a=self.enc(x)
        if trace is not None: trace['latent']=a
        if self.k=='mlp': return self.out(a.tanh())
        i=self.fn(a,0,'input',trace).sigmoid(); c=i*self.fn(a,1,'candidate',trace).tanh(); o=self.fn(a,2,'output_gate',trace).sigmoid()
        return self.out(self.fn(o*c.tanh(),2,'final',trace))
def valid(Y,ix): return {j for j in range(Y.shape[1]) if len(np.unique(Y[ix,j][np.isfinite(Y[ix,j])]))==2}
def scores(Y,p,tasks):
    return np.array([(roc_auc_score(Y[m,j],p[m,j]),average_precision_score(Y[m,j],p[m,j])) for j in tasks for m in [np.isfinite(Y[:,j])]])
def predict(model,x):
    with torch.no_grad(): return torch.cat([model(v).cpu() for v in x.split(256)]).numpy()
def row_jac2(u,b,tanh=False):
    a=np.tanh(u) if tanh else np.cos(u); d2=(1-a*a)**2 if tanh else np.sin(u)**2
    if b==1: return d2, np.ones(64,int)
    a=a.reshape(-1,64//b,b); d2=d2.reshape(a.shape); p=np.ones(a.shape[:2]); q=np.zeros_like(p); result=np.empty_like(a)
    for j in range(b):
        q=a[:,:,j]**2*q+d2[:,:,j]*p*p; p=p*a[:,:,j]; result[:,:,j]=q
    p=np.ones_like(p); q=np.zeros_like(p)
    for j in range(1,b):
        q=a[:,:,j]**2*q+d2[:,:,j]*p*p; p=p*a[:,:,j]
    result[:,:,0]=q
    return result.reshape(-1,64),np.tile(np.r_[b-1,np.arange(2,b+1)],64//b)
def diag(model,xv,xt,yt,meta,phase):
    # Validation features only for distributions; same fixed labeled train probe for loss gradients.
    trace={}; rows=[]; b={'ring':64,'block4':4}.get(model.k,1)
    with torch.no_grad(): model(xv,trace)
    for stage,uz in trace.items():
        if stage=='latent': continue
        u,z=[v.cpu().numpy().astype(np.float64) for v in uz]; q,orders=row_jac2(u,b,model.k=='tanh_gate')
        for order in np.unique(orders):
            v=orders==order; uu=u[:,v]; zz=z[:,v]
            rows.append(dict(**meta,phase=phase,stage=stage,order=int(order),rows=int(v.sum()),molecules=len(u),angle_mean=uu.mean(),angle_sd=uu.std(),angle_min=uu.min(),angle_max=uu.max(),z_second_moment=(zz**2).mean(),z_between_molecule_var=zz.var(axis=0).mean(),jacobian_row_norm_sq=q[:,v].mean()))
    trace={}; model.zero_grad(set_to_none=True); x=xt[:256]; y=yt[:256]; mask=y.isfinite(); pred=model(x,trace)
    loss=F.binary_cross_entropy_with_logits(pred[mask],y[mask]); named=[('latent',trace['latent'])]
    for stage,uz in trace.items():
        if stage!='latent': named.extend([(stage+'_angle',uz[0]),(stage+'_readout',uz[1])])
    tensors=[v for _,v in named]+[model.enc.weight]; grads=torch.autograd.grad(loss,tensors,allow_unused=True)
    grow=dict(**meta,phase=phase,probe='first_256_training_records',labeled=int(mask.sum()),loss=float(loss.detach().cpu()))
    for (name,_),g in zip(named+[('encoder_weight',model.enc.weight)],grads):
        if g is not None: grow[name+'_grad_l2']=float(g.detach().norm().cpu())
    return rows,grow

def run_one(d,name,f,k,sidx,args,device,root):
    seed=2026+f+1000*sidx; epochs=3 if args.smoke else 80; dest=root/name/str(f)/f'seed_{sidx}'/k
    if (dest/'done.json').exists():
        old=json.loads((dest/'done.json').read_text()); assert old['device']==str(device) and old['torch']==torch.__version__, 'Existing run has another device/version; use a different --output.'
        print('SKIP',name,f,k,sidx,flush=True);return
    dest.mkdir(parents=True,exist_ok=True); X,Y=d['X'],d['Y']; tr,va,te=[d[f'{p}_{f}'] for p in ['train','val','test']]; tv=sorted(valid(Y,tr)&valid(Y,va)); tt=sorted(valid(Y,tr)&valid(Y,te)); assert tv and tt
    xt,yt,xv,xe=[torch.from_numpy(a).to(device) for a in [X[tr],Y[tr],X[va],X[te]]]
    torch.manual_seed(seed); model=Model(k,Y.shape[1]).to(device); gen=torch.Generator().manual_seed(seed)
    lr=.0005 if name in ['BACE','BBBP'] else .002; opt=torch.optim.RMSprop(model.parameters(),lr=lr); best=-1.; history=[]; diagrows=[]; grows=[]; start=time.perf_counter()
    meta=dict(dataset=name,fold=f,seed_index=sidx,seed=seed,model=k)
    def inspect(phase):
        r,g=diag(model,xv,xt,yt,meta,phase); diagrows.extend(r); grows.append(g)
    inspect('initial')
    for ep in range(1,epochs+1):
        model.train()
        for ids in torch.randperm(len(tr),generator=gen).split(256):
            ids=ids.to(device); y=yt[ids]; mask=y.isfinite(); p=model(xt[ids]);
            if not mask.any():continue
            l=F.binary_cross_entropy_with_logits(p[mask],y[mask]); opt.zero_grad();l.backward();opt.step()
        if ep%10==0 or ep==epochs:
            model.eval(); val=scores(Y[va],predict(model,xv),tv)[:,0].mean(); history.append(dict(epoch=ep,val_auc=val))
            if val>best: best=val;bestep=ep;state={a:b.detach().cpu().clone() for a,b in model.state_dict().items()}
            if ep in [10,40,80]: inspect(f'epoch_{ep}')
    model.load_state_dict(state);model.eval();inspect('selected');p=predict(model,xe);a=scores(Y[te],p,tt)
    rows=[dict(**meta,task=j,auc=float(au),ap=float(ap),positives=int(np.sum(Y[te,j]==1)),negatives=int(np.sum(Y[te,j]==0))) for j,(au,ap) in zip(tt,a)]
    summary=dict(**meta,auc=float(a[:,0].mean()),ap=float(a[:,1].mean()),epoch=bestep,val_auc=float(best),params=sum(v.numel() for v in model.parameters()),seconds=time.perf_counter()-start,device=str(device),torch=torch.__version__,gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else '',epochs=epochs)
    oldkey=f'old_{k}_{f}'
    if sidx==0 and oldkey in d and not args.smoke: summary.update(old_prediction_max_abs=float(np.max(np.abs(p-d[oldkey]))),old_auc=float(scores(Y[te],d[oldkey],tt)[:,0].mean()))
    pd.DataFrame([summary]).to_csv(dest/'metrics.csv',index=False);pd.DataFrame(rows).to_csv(dest/'tasks.csv',index=False);pd.DataFrame(history).to_csv(dest/'history.csv',index=False);pd.DataFrame(diagrows).to_csv(dest/'diagnostics.csv',index=False);pd.DataFrame(grows).to_csv(dest/'gradients.csv',index=False)
    np.savez_compressed(dest/'predictions.npz',test=te,labels=Y[te],logits=p);torch.save(state,dest/'weights.pt');(dest/'done.json').write_text(json.dumps(summary,indent=2));print(name,f,k,sidx,'AUC',round(summary['auc'],4),'epoch',bestep,flush=True)

def archive(root):
    completed=[p.parent for p in root.rglob('done.json')];
    if not completed:return
    for key in ['metrics','tasks','diagnostics','gradients']:
        files=[pd.read_csv(p/f'{key}.csv') for p in completed if (p/f'{key}.csv').stat().st_size>1];
        if files:pd.concat(files,ignore_index=True).to_csv(root/f'all_{key}.csv',index=False)
    target=root.with_suffix('.zip');tmp=target.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in root.glob('*'):
            if p.is_file():z.write(p,p.relative_to(root))
        for folder in completed:
            for p in folder.iterdir():
                if p.is_file() and p.name!='weights.pt':z.write(p,p.relative_to(root))
    tmp.replace(target);print('Archive:',target,flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['all']+NAMES,default='all');ap.add_argument('--fold',choices=['all','0','1','2','3','4'],default='all');ap.add_argument('--seeds',type=int,choices=range(1,6),default=5);ap.add_argument('--models',choices=['all','main','controls'],default='all');ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');ap.add_argument('--threads',type=int,default=1);ap.add_argument('--smoke',action='store_true');ap.add_argument('--output');args=ap.parse_args()
    torch.set_num_threads(args.threads);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True);device=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else 'cpu' if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA not available. Check your PyTorch installation.')
    root=Path(args.output or ROOT/('smoke_results' if args.smoke else 'revision_results')).resolve();root.mkdir(parents=True,exist_ok=True)
    config={'device':str(device),'torch':torch.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,'pandas':pd.__version__,'python':platform.python_version(),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else '', 'cuda':torch.version.cuda,'threads':args.threads,'smoke':args.smoke,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    cfg=root/'environment.json';
    if cfg.exists(): assert json.loads(cfg.read_text())==config,'Environment differs; choose another --output.'
    else:cfg.write_text(json.dumps(config,indent=2))
    manifest=json.loads((ROOT/'data/manifest.json').read_text());names=NAMES if args.dataset=='all' else [args.dataset];folds=range(5) if args.fold=='all' else [int(args.fold)];models=MODELS if args.models=='all' else MODELS[:3] if args.models=='main' else MODELS[3:]
    try:
        for name in names:
            path=ROOT/'data'/f'{name}.npz';assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest[name]['sha256']
            with np.load(path) as raw:d={k:raw[k] for k in raw.files}
            for f in folds:
                for s in range(args.seeds):
                    for k in models:run_one(d,name,f,k,s,args,device,root)
    finally:archive(root)
if __name__=='__main__':main()
