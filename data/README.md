# Data access

No raw datasets, molecule-level labels, SMILES, fingerprints or prediction arrays are distributed in this repository. Obtain the original datasets from the public DeepChem distribution (see `../results/raw_hashes.json` for the exact SHA-256 hashes). Run `python scripts/download_data.py` from the repository root, or manually place the five files into `data/raw/`. The downloader refuses mismatching files; a different release is not an exact reproduction. Check applicable upstream dataset terms before redistribution. See [MoleculeNet](https://doi.org/10.1039/C7SC02664A) for dataset provenance and task descriptions. The code licensing decision does not grant any rights to third-party data.

The optional local evidence archive supplied to the research team contains molecule-level derived arrays and predictions. Keep it outside the public repository unless redistribution rights have been reviewed. The code can regenerate these arrays locally from the original inputs.
