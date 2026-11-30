"""Regenerate the initial three cleaned datasets using the archived phase-3 loader."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
raw = Path(sys.argv[1]).resolve(); out = Path(sys.argv[2]).resolve(); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "research/qlstm_fase3"))
sys.argv[1] = str(raw)  # archived loader reads this argument at import
from benchmark import load
meta = {}
for name, fn, sm, cols in [("BACE", "bace.csv", "mol", ["Class"]), ("BBBP", "BBBP.csv", "smiles", ["p_np"]), ("SIDER", "sider.csv.gz", "smiles", None)]:
    X,Y,G,keys,m = load(fn,sm,cols); meta[name] = m
    np.savez_compressed(out / f"{name}_data.npz", X=X,Y=Y,G=G,keys=np.array(keys))
    print(name, len(X))
(out / "metadata.json").write_text(json.dumps(meta,indent=2))
