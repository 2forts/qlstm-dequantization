"""Download exact raw inputs; fail closed on hash mismatch."""
from pathlib import Path
import hashlib, json, urllib.request, argparse
ROOT = Path(__file__).resolve().parents[1]
BASE = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/"

def verify(folder, download=False):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    for spec in json.loads((ROOT / "results/raw_hashes.json").read_text()).values():
        target = folder / spec["file"]
        if not target.exists():
            if not download: raise FileNotFoundError(target)
            tmp = target.with_suffix(target.suffix + ".part")
            try:
                with urllib.request.urlopen(BASE + target.name, timeout=90) as response:
                    tmp.write_bytes(response.read())
                if hashlib.sha256(tmp.read_bytes()).hexdigest() != spec["sha256"]:
                    raise ValueError(f"SHA-256 mismatch: {target.name}; obtain the exact input version")
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)
        if hashlib.sha256(target.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {target.name}; existing file left untouched")
        print(f"Verified {target.name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(); verify(args.data, not args.verify_only)
