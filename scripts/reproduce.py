"""Portable orchestration. Generated files go into work/, never the published snapshot."""
import argparse, shutil, subprocess, sys, zipfile
from pathlib import Path
from download_data import verify
ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"

def run(script, *args):
    subprocess.run([sys.executable, str(script), *map(str,args)], check=True)

def stage(p, work):
    d=work/f"qlstm_fase{p}"; d.mkdir(parents=True,exist_ok=True)
    for f in (RESEARCH/d.name).iterdir():
        if f.is_file() and f.suffix in (".py", ".csv", ".json", ".md") and not (d/f.name).exists(): shutil.copy2(f,d/f.name)
    return d

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare","train","audit","figures","theory","statistics"])
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--data",type=Path,default=ROOT/"data/raw")
    p.add_argument("--dataset",choices=["BACE","BBBP","SIDER","ClinTox","Tox21"])
    p.add_argument("--folds",nargs="+",type=int,choices=range(5),default=list(range(5)))
    a=p.parse_args(); w=a.work.resolve(); w.mkdir(parents=True,exist_ok=True)
    if a.command=="figures":
        out=w/"figures_build"; out.mkdir(exist_ok=True)
        for f in [ROOT/"scripts/figures.py",ROOT/"results/audited_metrics.csv",ROOT/"results/selected_sizes.csv"]: shutil.copy2(f,out/f.name)
        run(out/"figures.py",RESEARCH); return
    if a.command=="audit":
        out=w/"audit";out.mkdir(exist_ok=True);shutil.copy2(ROOT/"scripts/audit.py",out/"audit.py")
        run(out/"audit.py",w)
        import pandas as pd
        old=pd.read_csv(ROOT/"results/audited_metrics.csv"); new=pd.read_csv(out/"audited_metrics.csv")
        joined=old.merge(new,on=["dataset","fold","model","phase"],suffixes=("_reference","_replayed"),validate="one_to_one")
        if len(joined)!=len(old) or len(joined)!=len(new): raise ValueError("Benchmark row mismatch")
        for metric in ("auc","ap"): joined[metric+"_delta"]=joined[metric+"_replayed"]-joined[metric+"_reference"]
        joined.to_csv(out/"reference_comparison.csv",index=False)
        print("Maximum absolute metric differences against original snapshot:",joined[["auc_delta","ap_delta"]].abs().max().to_dict())
        return
    d3,d4,d5,d6=[stage(x,w) for x in (3,4,5,6)]
    if a.command=="prepare":
        verify(a.data.resolve());run(ROOT/"scripts/prepare_initial.py",a.data.resolve(),d4/"data");run(d6/"prepare.py",a.data.resolve());return
    if a.command=="theory":
        run(d3/"theory_tests.py");run(d3/"adaptive_check.py");run(d4/"jacobian.py",d4);run(d5/"local_readout.py",d5);run(d6/"shot_noise.py")
        if (d4/"data/BACE_data.npz").exists(): run(d4/"equivalence.py",d4/"data",d4)
        return
    if a.command=="statistics":
        run(d4/"analyze.py",d4)
        import pandas as pd
        frames=[pd.read_csv(d/f"{ds}_{f}_metrics.csv") for ds in ("BACE","BBBP","SIDER") for f in range(5) for d in (d4,d5)]
        rows=pd.concat(frames,ignore_index=True)
        order=["no_cnot","block2","block4","block8","block16","block32","ring"]
        candidates=rows[rows.model.isin(order)].assign(order=lambda x:x.model.map({k:i for i,k in enumerate(order)}))
        candidates.sort_values(["dataset","fold","val_auc","order"],ascending=[True,True,False,True]).groupby(["dataset","fold"]).head(1).drop(columns="order").to_csv(d5/"validation_selected.csv",index=False)
        with zipfile.ZipFile(w/"initial_data_local.zip","w",zipfile.ZIP_DEFLATED) as z:
            for ds in ("BACE","BBBP","SIDER"):
                f=d4/"data"/f"{ds}_data.npz";z.write(f,f.name)
        run(d6/"summarize.py",w/"initial_data_local.zip");run(d6/"bootstrap.py");return
    for ds in ([a.dataset] if a.dataset else ["BACE","BBBP","SIDER","ClinTox","Tox21"]):
        if ds in ("BACE","BBBP","SIDER"):
            run(d4/"distance_benchmark.py",d4/"data",d4,ds,*a.folds);run(d5/"block_sweep.py",d4/"data",d5,ds,*a.folds)
        else: run(d6/"evaluate.py",d6,d6,ds,*a.folds)

if __name__=="__main__":main()
