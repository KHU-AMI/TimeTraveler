#!/usr/bin/env bash
# Evaluate TimeTraveler on OVO-Bench / StreamingBench.
#
#   bash scripts/eval.sh <model> <benchmark> [output_dir]
#
#   model     : qwen3vl | internvl   (answer model)
#   benchmark : ovo | sb | sb_proactive
#
# Environment:
#   TT_DATA    data root (default: <repo>/data), see README "Data"
#   TT_ASSETS  released artifacts (default: <repo>/assets): Time Dictionary,
#              similarity rankings and planner outputs per benchmark
#   GPUS       comma-separated GPU ids; work is split evenly across them (default: 0)
#   TT_SUBSET  optional JSON {task: [row indices]} to evaluate a subset
#   PYTHON     python interpreter (default: python)
set -euo pipefail

MODEL_NAME=${1:?model: qwen3vl|internvl}
BENCH=${2:?benchmark: ovo|sb|sb_proactive}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT=${3:-${REPO}/outputs/${MODEL_NAME}_${BENCH}_$(date +%Y%m%d_%H%M%S)}

export TT_DATA=${TT_DATA:-${REPO}/data}
TT_ASSETS=${TT_ASSETS:-${REPO}/assets}
PYTHON=${PYTHON:-python}
GPUS=${GPUS:-0}
IFS=',' read -ra GPU_LIST <<< "${GPUS}"
LMMS_DIR="${REPO}/third_party/lmms-eval"
export PYTHONPATH="${LMMS_DIR}:${REPO}${PYTHONPATH:+:${PYTHONPATH}}"

# ---------------------------------------------------------------- video I/O --
export FORCE_QWENVL_VIDEO_READER=torchcodec
export TORCHCODEC_DEVICE=${TORCHCODEC_DEVICE:-cuda}
export TORCHCODEC_CUDA_BACKEND=beta
export TORCHCODEC_FRAME_SAMPLING=linspace
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LMMS_VIDEO_CACHE_ENABLE=${LMMS_VIDEO_CACHE_ENABLE:-1}
export LMMS_VIDEO_CACHE_DEVICE=cpu
export LMMS_VIDEO_CACHE_MODE=resized

case "${MODEL_NAME}" in
  qwen3vl)
    # Decode once per video on GPU, resize in chunks, reuse the resized frames.
    export TORCHCODEC_NUM_THREADS=16
    export TORCHCODEC_RESIZE_CHUNK=64
    export TORCHCODEC_POST_RESIZE_DEVICE=auto
    MODEL_ARGS="model=Qwen/Qwen3-VL-8B-Instruct,max_model_len=128000,fps=1,max_pixels=401408,min_image_pixels=100352"
    case "${BENCH}" in
      ovo)          MODEL_ARGS+=",gpu_memory_utilization=0.8,max_frame_num=512"; BATCH=1; export LMMS_VIDEO_CACHE_MAX_ITEMS=5 ;;
      sb)           MODEL_ARGS+=",gpu_memory_utilization=0.73,max_frame_num=512,total_pixels=19267584"; BATCH=8; export LMMS_VIDEO_CACHE_MAX_ITEMS=8 ;;
      sb_proactive) MODEL_ARGS+=",gpu_memory_utilization=0.6,max_frame_num=512"; BATCH=1; export LMMS_VIDEO_CACHE_MAX_ITEMS=5 ;;
    esac
    ;;
  internvl)
    # InternVL3.5's 40,960-token context: 128 uniformly sampled frames.
    export TORCHCODEC_NUM_THREADS=8
    export LMMS_VIDEO_CACHE_MAX_ITEMS=5
    MODEL_ARGS="model=OpenGVLab/InternVL3_5-8B,gpu_memory_utilization=0.7,max_model_len=40960,nframes=128,max_pixels=401408,min_image_pixels=100352"
    BATCH=1
    ;;
  *) echo "unknown model ${MODEL_NAME}"; exit 2 ;;
esac

case "${BENCH}" in
  ovo)          TASKS=(ovo_backward ovo_realtime ovo_forward); ASSET=ovobench ;;
  sb)           TASKS=(streaming_bench_sharded_strided);        ASSET=streamingbench ;;
  sb_proactive) TASKS=(streaming_bench_proactive_gt);           ASSET=streamingbench
                # ask the question itself after the respond-or-wait query, so that the
                # answer is available whenever the gate decides to respond
                export STREAMING_BENCH_GT_ALWAYS_REAL_Q=1 ;;
  *) echo "unknown benchmark ${BENCH}"; exit 2 ;;
esac

MODEL_ARGS+="${EXTRA_MODEL_ARGS:+,${EXTRA_MODEL_ARGS}}"   # optional overrides, e.g. EXTRA_MODEL_ARGS=tt_horizon=-1

A="${TT_ASSETS}/${ASSET}"
for f in dictionary.json rankings.jsonl plans.json; do
  [ -f "${A}/${f}" ] || { echo "missing ${A}/${f} (run scripts/download_assets.sh)"; exit 2; }
done
MODEL_ARGS+=",tt_dictionary=${A}/dictionary.json,tt_rankings=${A}/rankings.jsonl,tt_plans=${A}/plans.json"

mkdir -p "${OUT}"
echo "model_args: ${MODEL_ARGS}" | tee "${OUT}/config.txt"
echo "tasks: ${TASKS[*]}  gpus: ${GPUS}  subset: ${TT_SUBSET:-<full>}" | tee -a "${OUT}/config.txt"

pids=()
for i in "${!GPU_LIST[@]}"; do
  gpu=${GPU_LIST[$i]}
  (
    export CUDA_VISIBLE_DEVICES=${gpu}
    export STREAMING_BENCH_SHARD_IDX=${i} STREAMING_BENCH_SHARD_TOTAL=${#GPU_LIST[@]} STREAMING_BENCH_CACHE_SIZE=${LMMS_VIDEO_CACHE_MAX_ITEMS}
    export TT_SHARD_IDX=${i} TT_SHARD_TOTAL=${#GPU_LIST[@]}
    cd "${LMMS_DIR}"
    for task in "${TASKS[@]}"; do
      "${PYTHON}" -m lmms_eval --model vllm_generate --model_args "${MODEL_ARGS}" \
        --tasks "${task}" --batch_size "${BATCH}" --log_samples \
        --output_path "${OUT}/shard${i}/${task}"
    done
  ) > "${OUT}/shard${i}.log" 2>&1 &
  pids+=($!)
  echo "[gpu ${gpu}] shard ${i}/${#GPU_LIST[@]} -> ${OUT}/shard${i}.log"
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
[ ${status} -eq 0 ] || { echo "some shards failed, see ${OUT}/shard*.log"; exit 1; }
echo "done -> ${OUT}"
echo "score with: python scripts/score.py ${OUT}"
