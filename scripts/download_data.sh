#!/usr/bin/env bash
# Download OVO-Bench and StreamingBench videos/annotations into $TT_DATA.
#   bash scripts/download_data.sh [ovo|sb|all]
# Layout produced:
#   $TT_DATA/ovobench/chunked_videos/{id}.mp4, {id}_{round}.mp4
#   $TT_DATA/streamingbench/videos/<Category>/[<Subcategory>/]sample_N/video.mp4
#   $TT_DATA/streamingbench/{streaming_bench_mcq.jsonl, streaming_bench_all.jsonl, Proactive_Output.csv}
set -euo pipefail
WHAT=${1:-all}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TT_DATA=${TT_DATA:-${REPO}/data}
PYTHON=${PYTHON:-python}
mkdir -p "${TT_DATA}"

if [ "${WHAT}" = "ovo" ] || [ "${WHAT}" = "all" ]; then
  # https://huggingface.co/datasets/JoeLeelyf/OVO-Bench (video clips pre-cut at every query time)
  RAW="${TT_DATA}/ovobench/raw"
  "${PYTHON}" -c "from huggingface_hub import snapshot_download; snapshot_download('JoeLeelyf/OVO-Bench', repo_type='dataset', local_dir='${RAW}', allow_patterns=['chunked_videos.tar.part*'])"
  cat "${RAW}"/chunked_videos.tar.part* | tar -x -C "${TT_DATA}/ovobench"
  ls "${TT_DATA}/ovobench/chunked_videos" | head -3
  echo "OVO-Bench clips: $(ls "${TT_DATA}/ovobench/chunked_videos" | wc -l) (expected 3035). You may delete ${RAW}."
fi

if [ "${WHAT}" = "sb" ] || [ "${WHAT}" = "all" ]; then
  # https://huggingface.co/datasets/mjuicem/StreamingBench
  RAW="${TT_DATA}/streamingbench/raw"
  "${PYTHON}" -c "from huggingface_hub import snapshot_download; snapshot_download('mjuicem/StreamingBench', repo_type='dataset', local_dir='${RAW}')"
  "${PYTHON}" "${REPO}/scripts/prepare_streamingbench.py" --raw "${RAW}" --out "${TT_DATA}/streamingbench"
fi
