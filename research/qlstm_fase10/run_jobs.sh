#!/bin/bash
set -eu
ROOT=${1:?evidence root}; OUT=$(cd "$(dirname "$0")" && pwd)
# Sequential default avoids exhausting memory in Tox21. Completed folds are skipped.
for spec in 'SIDER trees' 'Tox21 trees' 'SIDER fp' 'ClinTox fp' 'Tox21 fp' 'SIDER fp_svm' 'ClinTox fp_svm' 'Tox21 fp_svm'; do
 read -r ds mode <<< "$spec"
 for f in 0 1 2 3 4; do
  if [[ ! -s "$OUT/${ds}_${f}_${mode}_pred.npz" || ! -s "$OUT/${ds}_${f}_${mode}.csv" || ! -s "$OUT/${ds}_${f}_${mode}_tasks.csv" ]]; then
   python "$OUT/extra.py" "$ROOT" "$OUT" "$ds" "$mode" "$f"
  fi
 done
done
