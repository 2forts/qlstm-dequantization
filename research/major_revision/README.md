# Major revision: paired seeds, mechanism diagnostics and theory

This directory adds the exact training script used for the 625 GPU model–fold–seed fits and the subsequent audit scripts. The original `run.py` bytes are retained (SHA-256 recorded in `results/major_revision/training_environment.json`). The primary one-seed CPU experiments remain a separate historical snapshot. All newly generated files go under `work/major_revision/` by default, not into committed results.

## Reproduction
From the repository root, use the existing virtual environment; install the pinned base dependencies for CPU (`requirements.txt`), and use a working CUDA PyTorch environment for GPU. The actual GPU software/hardware versions are recorded in `results/major_revision/training_environment.json`; this is provenance, not a claim that the same versions are necessary or available on every platform. Do not mix devices or environments in the same run directory.

**Exact historical inputs (research team):** use the original privately retained Linux ZIP; no processed data are distributed here.

```bash
python scripts/major_revision.py prepare --input-zip /path/to/JCIM_revision_mayor_Linux.zip
python scripts/major_revision.py train --dataset BACE --fold 0 --seeds 1 --smoke --device cpu
python scripts/major_revision.py train --device cuda --models all
```

**From source datasets:** obtain the exact raw input versions using `scripts/download_data.py`; then regenerate the original inputs using the original code:

```bash
python scripts/download_data.py
python scripts/reproduce.py prepare
python scripts/major_revision.py prepare --prepared-work work
python scripts/major_revision.py train --device cpu --models all
```

The latter regenerates partitions using the recorded versions and algorithm. Prior predictions are optional and used only for the historical seed-zero replay comparison (not used for training); run the original training first to regenerate them. Regenerated NPZ byte hashes may differ from the original private archive. Hardware/software differences may affect predictions and scores. The training command skips completed runs, retains checkpoints locally and archives predictions and diagnostics without weights. Smoke results are separate and must not be used as evidence. To choose another private output location, pass `--work /path/to/local/work` consistently. `--models main` and `--models controls` may be run separately.

**Numerical theory and figure regeneration:**

```bash
python scripts/major_revision.py theory
python scripts/major_revision.py figures
```

The first reruns 180 dense-vs-MPS checks and seven orders of both shot estimators (4,096 replicates, 1,024 shots). The second plots the committed aggregate data and writes PDFs under `work/major_revision/figures_build/figures/`; it does not overwrite the published figures or recompute them from new training runs. Exact equivalence means ideal-circuit mathematical equivalence up to numerical precision. Shot scaling refers to the specified estimators, relative RMS criterion and ideal full-register product-input model, not a general lower bound on quantum sampling.

**Historical audit (optional private evidence):** first import exact original inputs as above. Keep the two original result ZIPs (`revision_results.zip`, `revision_results2.zip`) in one local directory. Run:

```bash
python scripts/major_revision.py audit --evidence-dir /path/to/private/evidence
```

This recalculates metrics from all 625 archived fits (5,375 eligible task rows), checks archive overlap, labels, index order and checkpoint selection, and summarizes diagnostics. It does not retrain or independently reproduce the gradient logs; the result ZIPs omit weights. The exact historical audit expects the reported CUDA metadata and script hash and is not an auditor for new CPU outputs.

For the original chemical audit, the same private directory must also contain `qlstm_fase4_reproducible.zip`, `qlstm_fase6_reproducible.zip` and the five raw files with matching hashes. Then:

```bash
python scripts/major_revision.py chemical --evidence-dir /path/to/private/evidence
python scripts/major_revision.py tox21
```

The chemical script checks alternative fingerprints and constructs a Tox21 sensitivity partition by omitting empty-scaffold equality edges while retaining original-fingerprint similarity edges. The subsequent CPU experiment trains three models on five alternative folds with **one seed**; it is not part of the 625-run study. The chemical script uses the historical fold/endpoint-level similarity table (no individual predictions) to summarize coverage. It can require substantial RAM. Do not redistribute private data, molecular arrays, model weights, archives or logs without permission. For the curation rules see the root `DATA_CONTRACT.md`.

## Frozen protocol
5 datasets, 5 folds, 5 seed indices (seed = 2026 + fold + 1000 × seed index). Width 64, radius-6 1024-bit fingerprint, RMSprop, learning rate 0.0005 BACE/BBBP and 0.002 otherwise, 80 epochs, batch size 256, unweighted BCE on finite labels. Checkpoint by validation ROC-AUC every 10 epochs; first checkpoint in ties. Eligible tasks have both classes in training and evaluation. Three original gated models (no CNOT, block 4, global ring) and two controls (tanh MLP, one-step gated tanh with equal shifts/parameter count to no-CNOT). No retuning. Diagnostics measure validation readout distributions and row Jacobians, and batch-mean loss gradients on a fixed first-256-record training probe, at initialization, epochs 10/40/80 and selected checkpoint. They are descriptive and not model-selection criteria. Average seeds within fold; fold SD and within-fold seed SD are descriptive; paired comparisons are not independent replicates.
