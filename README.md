<div align="center">

# TimeTraveler

### Temporal Strategy Planning with Time Dictionary for Streaming Video Understanding

[Minkuk Kim](https://www.linkedin.com/in/minkuk-kim/)<sup>1</sup>, [Junho Kim](https://jhkim0911.github.io/)<sup>2†</sup>, [Seong Tae Kim](https://www.linkedin.com/in/seong-tae-kim-b2b04086/)<sup>1†</sup>

<sup>1</sup>Kyung Hee University &nbsp;&nbsp; <sup>2</sup>University of Illinois Urbana-Champaign &nbsp;&nbsp; <sup>†</sup>Corresponding authors

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-68448B)](https://neurips.cc/Conferences/2026)
[![Project Page](https://img.shields.io/badge/Project-Page-A40F16)](https://geppa.github.io/TimeTraveler/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.10337-b31b1b)](https://arxiv.org/abs/2611.10337)
[![Artifacts](https://img.shields.io/badge/%F0%9F%A4%97%20Artifacts-HF-FFD21E)](https://huggingface.co/datasets/Geppa/TimeTraveler)

</div>

<p align="center">
  <img src="docs/demo.gif" width="90%" alt="TimeTraveler on a live stream: a question about the past is answered by looking back through the Time Dictionary">
</p>

## News

- **[2026.12]** Code, evaluation scripts and precomputed artifacts are released.
- **[2026.09]** TimeTraveler is accepted to NeurIPS 2026.

## Overview

<p align="center">
  <img src="https://geppa.github.io/TimeTraveler/static/images/teaser.jpg" width="90%" alt="TimeTraveler overview">
</p>

TimeTraveler is a training-free framework for streaming video question answering.

While the video plays, a small captioner writes every second into a **Time Dictionary**, a set of structured,
timestamped captions that keep details such as on-screen text, object attributes, and spatial layout. When a question
arrives, the **Temporal Strategy Planner** decides where the evidence is: in the **past**, in the **current** scene, or
in the **future**. TimeTraveler then looks back through the dictionary (probabilistic lookback), reads the current
caption, or keeps observing until a lightweight gate decides to respond, and a frozen MLLM answers once.

| Component | Model |
|---|---|
| Dictionary captioner, planner, gate | Qwen3-VL-2B-Instruct-FP8 (frozen) |
| Retrieval handle | Qwen3-Embedding-0.6B (frozen) |
| Answer model | Qwen3-VL-8B-Instruct / InternVL3.5-8B (frozen) |

---

## Contents

1. [Installation](#1-installation)
2. [Data](#2-data)
3. [Released artifacts](#3-released-artifacts)
4. [Reproducing the main results](#4-reproducing-the-main-results)
5. [Building the artifacts from scratch](#5-building-the-artifacts-from-scratch)
6. [Repository layout](#6-repository-layout)

## 1. Installation

Tested with Python 3.11, CUDA 12.8 wheels (driver ≥ 570), and a single NVIDIA RTX PRO 6000 (96 GB) per process.
All package versions of the paper environment are pinned in `constraints.txt`.

```bash
git clone https://github.com/KHU-AMI/TimeTraveler.git TimeTraveler && cd TimeTraveler
bash scripts/setup_env.sh timetraveler      # creates a conda env and installs everything
conda activate timetraveler
```

<details><summary>Manual installation</summary>

```bash
conda create -n timetraveler python=3.11 -y && conda activate timetraveler
PIP="pip install --extra-index-url https://download.pytorch.org/whl/cu128 -c constraints.txt"
$PIP -r requirements.txt
$PIP -e third_party/lmms-eval
$PIP -e .
```
`third_party/lmms-eval` is a trimmed copy of [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) (commit
`2c08ee55`) containing only the OVO-Bench / StreamingBench tasks and the vLLM backend used in the paper.
Videos are decoded on the GPU with `torchcodec` (CUDA build); set `TORCHCODEC_DEVICE=cpu` if NVDEC is unavailable
(results may then differ slightly).
</details>

## 2. Data

```bash
export TT_DATA=$PWD/data          # any location with ~400 GB free
bash scripts/download_data.sh all # OVO-Bench (JoeLeelyf/OVO-Bench) + StreamingBench (mjuicem/StreamingBench)
```

This produces

```
$TT_DATA/ovobench/chunked_videos/            # OVO-Bench clips, one per query time ({id}.mp4, {id}_{round}.mp4)
$TT_DATA/streamingbench/videos/...           # <Category>/[<Subcategory>/]sample_N/video.mp4
$TT_DATA/streamingbench/streaming_bench_mcq.jsonl
$TT_DATA/streamingbench/Proactive_Output.csv
```

OVO-Bench annotations are included in `third_party/lmms-eval/lmms_eval/tasks/ovobench/ovobench_data`.
In the StreamingBench release, `Proactive_Output/sample_{45,48,50}` contain no `video.mp4`; as in the paper, their
questions have no video and are counted as incorrect for every method.

## 3. Released artifacts

Building the Time Dictionary for both benchmarks takes about 2.5 GPU-days, so we release everything the answer model
consumes:

| File (per benchmark) | Content |
|---|---|
| `dictionary.json` | Time Dictionary: one 8-field structured caption per second of every video |
| `rankings.jsonl` | caption ranking of every query (Qwen3-Embedding-0.6B cosine similarity) |
| `plans.json` | Temporal Strategy Planner output (`past` / `current` / `future`) for every query |
| `gate_decisions.jsonl` | gate decisions for StreamingBench Proactive Output (future-planned queries) |

```bash
bash scripts/download_assets.sh   # -> ./assets/{ovobench,streamingbench}/
```

## 4. Reproducing the main results

`scripts/eval.sh <model> <benchmark> [output_dir]` runs lmms-eval with the settings of the paper
(`model ∈ {qwen3vl, internvl}`, `benchmark ∈ {ovo, sb, sb_proactive}`).
Work is split across the GPUs listed in `GPUS`.

```bash
export TT_DATA=$PWD/data TT_ASSETS=$PWD/assets GPUS=0,1,2,3,4,5,6,7

# Table 1 (OVO-Bench)
bash scripts/eval.sh qwen3vl ovo outputs/qwen3vl_tt_ovo
python scripts/score.py outputs/qwen3vl_tt_ovo

# Table 2 (StreamingBench): multiple-choice tasks + Proactive Output
bash scripts/eval.sh qwen3vl sb           outputs/qwen3vl_tt_sb
bash scripts/eval.sh qwen3vl sb_proactive outputs/qwen3vl_tt_sb
python scripts/score.py outputs/qwen3vl_tt_sb --gate $TT_ASSETS/streamingbench/gate_decisions.jsonl
```

Replace `qwen3vl` with `internvl` for InternVL3.5-8B. Approximate cost of a full run with Qwen3-VL-8B:
OVO-Bench ≈ 7 GPU-hours, StreamingBench ≈ 10 GPU-hours.

**Quick run on a subset.** `subsets/verify.json` holds a small stratified subset (10 questions per OVO-Bench task,
2 Forward videos per task, 5 questions per StreamingBench task, 20 Proactive Output questions) for checking the setup:

```bash
TT_SUBSET=subsets/verify.json bash scripts/eval.sh qwen3vl ovo outputs/subset_tt_ovo
python scripts/score.py outputs/subset_tt_ovo
```

## 5. Building the artifacts from scratch

```bash
# 1) Time Dictionary: one 8-field structured caption per second (Qwen3-VL-2B-Instruct-FP8).
#    --shard i/N splits the videos across processes (one GPU each).
python -m timetraveler.time_dictionary caption --benchmark ovobench \
    --video-dir $TT_DATA/ovobench/chunked_videos --out-dir work/captions/ovobench
python -m timetraveler.time_dictionary merge --captions-dir work/captions/ovobench --output assets/ovobench/dictionary.json

# 2) retrieval rankings (Qwen3-Embedding-0.6B)
python -m timetraveler.index --benchmark ovobench \
    --dictionary assets/ovobench/dictionary.json --output assets/ovobench/rankings.jsonl

# 3) Temporal Strategy Planner
python -m timetraveler.planner --benchmark ovobench \
    --dictionary assets/ovobench/dictionary.json --output assets/ovobench/plans.json
```

For StreamingBench use `--benchmark streamingbench --questions $TT_DATA/streamingbench/streaming_bench_all.jsonl`
(instead of `--video-dir`) and write to `assets/streamingbench/`. The observe-or-respond gate for Proactive Output:

```bash
python -m timetraveler.gate --questions $TT_DATA/streamingbench/streaming_bench_all.jsonl \
    --dictionary assets/streamingbench/dictionary.json --plans assets/streamingbench/plans.json \
    --output assets/streamingbench/gate_decisions.jsonl
```

See `python -m timetraveler.<module> -h` for all options.

The captioner and the gate run Qwen3-VL-2B-Instruct-FP8 with vLLM, whose outputs are not bitwise reproducible across
runs and machines (a rebuilt Time Dictionary differs in wording from the released one). Use the released artifacts
to reproduce the results of the paper.

## 6. Repository layout

```
timetraveler/            core method
  prompts.py             captioner / planner / gate prompts (Appendix B)
  time_dictionary.py     1-fps structured captioning (Time Dictionary)
  index.py               caption embeddings and similarity ranking
  planner.py             Temporal Strategy Planner
  memory.py              evidence acquisition: past lookback, current caption
  gate.py                observe-or-respond gate for future queries
third_party/lmms-eval/   evaluation harness (OVO-Bench, StreamingBench; vLLM backend with TimeTraveler evidence)
scripts/                 setup, data, evaluation and scoring scripts
```

## Citation

The BibTeX entry will be added once the NeurIPS 2026 proceedings are published.

## Acknowledgements

The evaluation harness is built on [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval); we use
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [Qwen3-Embedding](https://github.com/QwenLM/Qwen3-Embedding),
[InternVL3.5](https://github.com/OpenGVLab/InternVL) and [vLLM](https://github.com/vllm-project/vllm), and evaluate on
[OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench) and [StreamingBench](https://github.com/THUNLP-MT/StreamingBench).

## Contact

For questions, please open an issue.
