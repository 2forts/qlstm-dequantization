#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
"$PYTHON" -c 'import sys; assert (3,11)<=sys.version_info[:2]<(3,15), "Use Python 3.11 or 3.12"'
"$PYTHON" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'chemprop==2.3.1'
python -m pip freeze > installed_requirements.txt
python -c 'import torch; print("Torch:",torch.__version__,"CUDA:",torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")'
