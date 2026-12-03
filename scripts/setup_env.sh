#!/usr/bin/env bash
# Create the evaluation environment (CUDA 12.8 wheels; tested on NVIDIA RTX PRO 6000 Blackwell, driver 580).
#   bash scripts/setup_env.sh [env_name]
set -euo pipefail
ENV=${1:-timetraveler}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
eval "$(conda shell.bash hook)"
conda create -y -n "${ENV}" python=3.11
conda activate "${ENV}"
PIP="python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -c ${REPO}/constraints.txt"
${PIP} -r "${REPO}/requirements.txt"
${PIP} -e "${REPO}/third_party/lmms-eval"
${PIP} -e "${REPO}"
python -c "import vllm, torch, torchcodec, lmms_eval, timetraveler; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
