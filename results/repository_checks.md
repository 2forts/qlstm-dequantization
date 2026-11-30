# Repository packaging verification

Performed in the existing Python 3.13.5 / CPU PyTorch 2.10.0+cpu environment (not an independent platform).

| Check | Result |
|---|---|
| Four automated unit/snapshot tests | Passed |
| All five original input SHA-256 hashes | Matched |
| All five figures regenerated from aggregate snapshot | Passed |
| Local evidence audit (255 model rows, 2,225 per-task metrics, 25 folds) | Passed; max AUC/AP difference against saved audit snapshot: 0 |
| Initial dataset preprocessing (BACE, BBBP, SIDER) | All fingerprints, labels, scaffolds and keys exactly matched stored arrays |
| BACE fold 0 re-training through portable wrapper (phase 4: seven models; phase 5: four sizes) | Maximum absolute prediction difference: 0 in both phases |

The full five-dataset pipeline was not rerun end-to-end during packaging. Remote download, GitHub Actions execution, other operating systems, and data redistribution permission are not independently verified. The CI workflow is provided but will first run after upload. The optional evidence archive is intentionally separate from the repository.
