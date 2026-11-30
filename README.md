# QLSTM dequantization and interaction-order scaling

Research code and aggregate results accompanying the manuscript *Exact Classical Evaluation of Quantum LSTM Circuits for Molecular Property Prediction* (review draft, not peer reviewed). This is an independent reconstruction of circuit templates in [Zhang et al. (2026)](https://doi.org/10.1140/epjqt/s40507-026-00467-1), not a reproduction of their unavailable implementation or data splits. No quantum hardware was used.

## Major revision (five paired seeds and analytical extensions)

The latest author-review manuscript extends the original results with a ring-specific bond-dimension-four MPS sampling construction, a product-form finite-shot estimator for ideal full-register samples, and 625 GPU model–fold–seed fits (five datasets, five folds, five shared seeds, five models). The estimators have different relative RMS shot requirements under the stated assumptions; the direct parity estimator scales exponentially with order, whereas the product-form estimator scales linearly. This is not a general quantum-hardware lower bound. Established simulation and Monte Carlo techniques underpin these specializations.

Mean ROC-AUC for the **separate five-seed study**:

| Benchmark | Global ring | Block 4 | No CNOT | MLP | Gated tanh |
|---|---:|---:|---:|---:|---:|
| BACE | 0.7414 | 0.7495 | 0.7256 | 0.6849 | 0.7030 |
| BBBP | 0.7586 | 0.8406 | 0.8382 | 0.8230 | 0.8409 |
| SIDER | 0.5459 | 0.5642 | 0.5668 | 0.5698 | 0.5663 |
| ClinTox | 0.5893 | 0.6918 | 0.7124 | 0.6928 | 0.6315 |
| Tox21 | 0.5866 | 0.6602 | 0.6780 | 0.6794 | 0.6776 |

Block 4 exceeds the global ring in mean ROC-AUC on all five datasets, and shows lower mean within-fold seed SD; the no-CNOT model exceeds block 4 on SIDER, ClinTox and Tox21. The global ring has larger measured encoder-gradient norms, not smaller ones, so uniform-angle Jacobian theory alone does not explain the predictive differences. The original classical baselines remain separate; no general advantage is claimed. A one-seed sensitivity experiment on 15 alternative Tox21 fits retains both contrast signs. See the [major-revision protocol](research/major_revision/README.md), [results](results/major_revision/README.md) and [data contract](DATA_CONTRACT.md).

Quick data-independent commands:

```bash
python scripts/major_revision.py theory
python scripts/major_revision.py figures
```

The original tables below are preserved for provenance. The repository does not include raw molecular data, individual predictions, weights, institutional bibliographic exports or manuscript source. This remains an author-review candidate, not an accepted or independently reproduced publication.

## Main findings (original one-seed study)

The ordered RX/CNOT ring admits exact classical local expectation evaluation with linear cost in circuit width. Under independent uniform angles, the expected squared Jacobian per output falls asymptotically as `3/(2n)`; fixed-size blocks preserve a width-independent value. These results concern circuit observables, not a universal loss-gradient or quantum-advantage claim.

Mean ROC-AUC across five chemical-group folds (64-dimensional gated models):

| Benchmark | Global ring | Block 4 | Validation-selected size | Tanimoto SVM |
|---|---:|---:|---:|---:|
| BACE | 0.7286 | 0.7485 | 0.7294 | 0.7584 |
| BBBP | 0.7354 | 0.8441 | 0.8443 | 0.8533 |
| SIDER | 0.5633 | 0.5608 | 0.5725 | 0.5917 |
| ClinTox | 0.5690 | 0.6712 | 0.6456 | 0.8068 |
| Tox21 | 0.5909 | 0.6592 | 0.6843 | 0.6989 |

The block-4 model improves on the global ring in four of five datasets; the original SVM-Tanimoto comparator is competitive. The expanded JCIM snapshot also includes random forest, XGBoost and Chemprop in all five datasets. Chemprop has the highest original-representation mean ROC-AUC in ClinTox and Tox21; RF and XGBoost are near-tied with SVM in BACE and SIDER. No general predictive superiority is established. Fold SDs are descriptive, and bootstrap intervals are conditional on fitted models. ClinTox and Tox21 are additional benchmarks with overlapping chemical structures; this is not prospective clinical validation.

![Mean test ROC-AUC by block size](figures/block_order.png)

![Expected normalized squared Jacobian](figures/jacobian.png)

## Repository layout

- `research/qlstm_fase3/`: archived molecular loader, noise and gradient checks.
- `research/qlstm_fase4/`: chemical-group benchmark, Jacobian, full-model equivalence and bootstrap.
- `research/qlstm_fase5/`: block-size sweep, general local readout check.
- `research/qlstm_fase6/`: additional benchmarks, shot-noise analysis, protocol and sensitivity analysis.
- `results/`: audited aggregate and per-task metrics, split summaries, raw file hashes, replay check.
- `figures/`: final vector PDF and PNG figures from the review draft.
- `scripts/`: portable data download, orchestration, audit, figure generation.
- `tests/`: data-independent circuit checks and snapshot consistency checks.

## Quick start (CPU)

The recorded environment was Python 3.13.5 and CPU PyTorch 2.10.0+cpu; other platforms may differ. Linux is recommended for full replay. Use a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/reproduce.py figures
```

The smoke tests do not need molecular datasets. Figure generation reads the published snapshot and writes fresh figures to `work/figures_build/figures/`. GitHub Actions runs these lightweight checks, not full model training.

## Reproduce from raw data

See [data instructions](data/README.md). Download and verify exact input hashes (or place files manually into `data/raw` and use `--verify-only`). Prepare all five datasets and train the original research scripts:

```bash
python scripts/download_data.py
python scripts/reproduce.py prepare
python scripts/reproduce.py train --dataset BACE --folds 0
# Full benchmark: all five datasets and five folds
python scripts/reproduce.py train
python scripts/reproduce.py theory
python scripts/reproduce.py statistics
python scripts/reproduce.py audit
```

Full training is compute-intensive, particularly Tox21's precomputed kernel and per-task SVMs. `--dataset` and `--folds` can be used to run in chunks. `prepare` writes cleaned arrays and kernel matrices to `work/`; `train` writes predictions and metrics there. `statistics` requires all folds and regenerates validation selections. `audit` checks saved metrics and selections for internal consistency, then writes `work/audit/reference_comparison.csv` to compare the results against the original snapshot. A different numerical environment may lead to nonzero replay differences. It does not reconstruct unarchived validation predictions. Use `--work /path/to/new_work` to isolate alternate experiments. `figures` always uses the original aggregate snapshot rather than newly trained results; compare new audit outputs explicitly before replacing publication figures.

## Audit existing results (optional local evidence)

The research team has a separate local evidence archive containing derived arrays and predictions. Do **not** upload it publicly without confirming redistribution rights. Extract its contents into `work/` (preserve `qlstm_fase4/`, `qlstm_fase5/`, `qlstm_fase6/`) and run `python scripts/reproduce.py audit`. This recalculates test AUC/AP, split disjointness and fingerprint-similarity constraints from saved predictions. It is not a fresh re-training. A complete independent-environment replay remains pending; nine models in one ClinTox fold were previously replayed in the same environment.

## Citation, licensing, and release status

This repository is a private-review release candidate. See `RELEASE_CHECKLIST.md`. The CFF and MIT templates require approved author and copyright information before activation. Do not cite the 2026 Zhang et al. DOI as the DOI of this software. Cite the manuscript and version-specific repository archive once available. Raw benchmark data originate from MoleculeNet/DeepChem, with separate terms. See [MoleculeNet (Wu et al., 2018)](https://doi.org/10.1039/C7SC02664A). No clinical or therapeutic recommendations are made.

## JCIM extended experiments (phases 8–10)

See `results/jcim/combined_summary.csv` for the expanded comparison and `research/qlstm_fase10/README.md` for reproduction and audit instructions. The original `scripts/reproduce.py figures` recreates the original snapshot, not the expanded JCIM plots. The extended code requires `xgboost==3.1.3` in addition to the pinned CPU environment. For Chemprop use its separate Python environment and run `python research/chemprop/export_inputs.py ROOT` to regenerate and verify the 50 private split files (tested); then `bash research/chemprop/setup.sh` and run `research/chemprop/run.py` in that environment. Chemprop training was performed by the human researcher, not by CI. Retain prediction archives privately. No author metadata, license, public URL or DOI is asserted yet.

![Extended benchmark](figures/benchmark.png)
