#!/usr/bin/env bash
# Download the released TimeTraveler artifacts (Time Dictionary, rankings, plans, gate decisions)
# to ./assets (or $TT_ASSETS).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TT_ASSETS=${TT_ASSETS:-${REPO}/assets}
HF_REPO=${TT_HF_REPO:-Geppa/TimeTraveler}
PYTHON=${PYTHON:-python}
"${PYTHON}" -c "from huggingface_hub import snapshot_download; snapshot_download('${HF_REPO}', repo_type='dataset', local_dir='${TT_ASSETS}')"
for f in "${TT_ASSETS}"/*/dictionary.json.gz; do [ -e "$f" ] && gunzip -kf "$f"; done
ls -R "${TT_ASSETS}" | head -30
