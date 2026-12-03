"""StreamingBench task utilities.

Data flow:
  streaming_bench_mcq.jsonl (scripts/prepare_streamingbench.py)
  -> doc_to_messages: video + question + options
  -> the model reads frames up to doc["time_stamp"] (vllm_generate passes video_end)
  -> process_results: extract the option letter and compare with the answer
  -> aggregate_results: accuracy overall / per category / per task type
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from typing import Optional

from loguru import logger as eval_logger

# task types of the multiple-choice questions
TASK_TYPES = [
    "Object Perception",
    "Attribute Recognition",
    "Action Recognition",
    "Object Recognition",
    "Causal Reasoning",
    "Temporal Reasoning",
    "Spatial Reasoning",
    "Counterfactual Reasoning",
    "Misleading Context Recognition",
    "Anomaly Context Understanding",
    "Emotion Recognition",
    "Scene Understanding",
    "Source Discrimination",
    "Multimodal Alignment",
    "Sequential Question Answering",
]

CATEGORIES = [
    "Real_Time_Visual_Understanding",
    "Sequential_Question_Answering",
    "Contextual_Understanding",
    "Omni_Source_Understanding",
]

LETTER_PATTERN = re.compile(r"^\s*[\(\[]?([A-D])[\)\]\.\s]")

# ── Timestamp & video clipping ────────────────────────────────────────────────

def _parse_timestamp(ts: str) -> Optional[int]:
    """Parse 'HH:MM:SS' or 'MM:SS' to seconds."""
    if not ts:
        return None
    parts = ts.strip().split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
    except (ValueError, TypeError):
        return None
    return None






def _get_video_path(doc: dict) -> str:
    """Get original video path. Timestamp limiting is handled by vllm_generate via video_end."""
    return doc["video_path"]






def process_docs_sharded(dataset):
    """Shard dataset for balanced data-parallel evaluation.

    Environment variables:
      STREAMING_BENCH_SHARD_IDX   : 0-based shard index (default: 0)
      STREAMING_BENCH_SHARD_TOTAL : total number of shards (default: 1)
    """
    shard_idx = int(os.getenv("STREAMING_BENCH_SHARD_IDX", "0"))
    shard_total = int(os.getenv("STREAMING_BENCH_SHARD_TOTAL", "1"))

    if shard_total > 1:
        n = len(dataset)
        per_shard = (n + shard_total - 1) // shard_total
        start = shard_idx * per_shard
        end = min(start + per_shard, n)
        eval_logger.info(
            f"[StreamingBench] Shard {shard_idx}/{shard_total}: "
            f"rows {start}–{end-1} ({end - start} samples)"
        )
        dataset = dataset.select(range(start, end))

    return dataset


def _strided_indices(video_paths: list, cache_size: int) -> list:
    """
    Compute strided reorder indices for maximum video cache efficiency.

    Strategy: group unique videos into blocks of cache_size.
    Within each block, interleave all questions so batch i of each block
    accesses the same set of videos → cache is hot after the first batch.

    Example (cache_size=2, videos A(3q), B(3q), C(2q)):
      Block 0 [A,B]: [A0,B0, A1,B1, A2,B2]  ← B0 always hits A's cached video? No.
                      batch0:[A0,B0] decode A,B → cache
                      batch1:[A1,B1] A hit ✓ B hit ✓
                      batch2:[A2,B2] A hit ✓ B hit ✓
      Block 1 [C]:   [C0, C1]
    """
    from collections import OrderedDict
    groups: OrderedDict = OrderedDict()
    for i, vp in enumerate(video_paths):
        if vp not in groups:
            groups[vp] = []
        groups[vp].append(i)

    unique_videos = list(groups.keys())
    n_videos = len(unique_videos)
    new_indices = []

    # Process in blocks of cache_size videos
    for block_start in range(0, n_videos, cache_size):
        block_videos = unique_videos[block_start: block_start + cache_size]
        block_groups = [groups[vp] for vp in block_videos]
        max_q = max(len(g) for g in block_groups)
        for q_idx in range(max_q):
            for g in block_groups:
                if q_idx < len(g):
                    new_indices.append(g[q_idx])

    return new_indices


def process_docs_sharded_strided(dataset):
    """Shard + strided reorder for maximum video cache hit rate.

    Same sharding as process_docs_sharded, but reorders within the shard so
    that consecutive batches access the same set of videos (one question per
    video per batch). This maximises LRU cache hits:
      batch 0: [videoA_q0, videoB_q0, ...]  → decode all → fill cache
      batch 1: [videoA_q1, videoB_q1, ...]  → all cache hits ✓
      batch 2: [videoA_q2, videoB_q2, ...]  → all cache hits ✓

    Environment variables (in addition to SHARD_IDX/TOTAL):
      STREAMING_BENCH_CACHE_SIZE         : video LRU cache size to align block width
                                           (default: LMMS_VIDEO_CACHE_MAX_ITEMS or 8)
      STREAMING_BENCH_SHARD_INDICES_FILE : path to JSON file mapping shard_idx →
                                           list of row indices (cost-balanced sharding).
                                           When set, overrides sequential splitting.
    """
    shard_idx = int(os.getenv("STREAMING_BENCH_SHARD_IDX", "0"))
    shard_total = int(os.getenv("STREAMING_BENCH_SHARD_TOTAL", "1"))

    # Tag every row with its global index BEFORE .select() reindexes doc_id.
    # Precompute RAG records are keyed by global doc_id; without this the
    # (video_key, local_doc_id) lookup misses 100% on every non-zero shard.
    from lmms_eval.tasks._task_utils.tt_subset import tag_and_select

    dataset = tag_and_select(dataset, "streaming_bench_sharded_strided")

    # Cost-balanced split: SHARD_START / SHARD_END override sequential split
    shard_start = os.getenv("STREAMING_BENCH_SHARD_START", "")
    shard_end   = os.getenv("STREAMING_BENCH_SHARD_END", "")
    if shard_start != "" and shard_end != "":
        start = int(shard_start)
        end   = int(shard_end)
        eval_logger.info(
            f"[StreamingBench] Shard {shard_idx}/{shard_total}: "
            f"cost-balanced rows {start}–{end-1} ({end - start} samples)"
        )
        dataset = dataset.select(range(start, end))
    elif shard_total > 1:
        n = len(dataset)
        per_shard = (n + shard_total - 1) // shard_total
        start = shard_idx * per_shard
        end = min(start + per_shard, n)
        eval_logger.info(
            f"[StreamingBench] Shard {shard_idx}/{shard_total}: "
            f"rows {start}–{end-1} ({end - start} samples)"
        )
        dataset = dataset.select(range(start, end))

    cache_size = int(
        os.getenv(
            "STREAMING_BENCH_CACHE_SIZE",
            os.getenv("LMMS_VIDEO_CACHE_MAX_ITEMS", "8"),
        )
    )

    video_paths = [doc.get("video_path", "") for doc in dataset]
    new_indices = _strided_indices(video_paths, cache_size)

    n_unique = len(set(video_paths))
    eval_logger.info(
        f"[StreamingBench] Strided reorder: {len(dataset)} samples, "
        f"{n_unique} unique videos, cache_block={cache_size}"
    )

    dataset = dataset.select(new_indices)
    return dataset




def streaming_bench_doc_to_visual(doc: dict) -> list[str]:
    """Video path; vllm_generate limits the frames to doc['time_stamp'] (video_end)."""
    return [_get_video_path(doc)]


def streaming_bench_doc_to_messages(doc: dict, lmms_eval_specific_kwargs: dict | None = None) -> list[dict]:
    """
    Multi-modal chat messages (used by chat models such as vllm_generate).
    """
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "\nAnswer with the option letter only.")

    question = doc["question"].strip()
    options = doc["options"]
    options_text = "\n".join(options)
    text = f"{question}\n{options_text}{post_prompt}"

    return [
        {
            "role": "user",
            "content": [
                {"type": "video", "url": _get_video_path(doc)},
                {"type": "text", "text": text},
            ],
        }
    ]


def streaming_bench_doc_to_text(doc: dict, lmms_eval_specific_kwargs: dict | None = None) -> str:
    """Question + options text."""
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "")
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "\nAnswer with the option letter only.")

    question = doc["question"].strip()
    options = doc["options"]  # list[str], each "A. ..."
    options_text = "\n".join(options)

    return f"{pre_prompt}{question}\n{options_text}{post_prompt}"


def _extract_letter(pred: str) -> str:
    """
    Extract the option letter from a model output.
    e.g. "A", "(A)", "A.", "The answer is A.", "(B) answer" -> "A" / "B"
    """
    pred = pred.strip()
    # the output starts with the letter
    m = LETTER_PATTERN.match(pred)
    if m:
        return m.group(1).upper()
    # "The answer is A"
    m = re.search(r"\b([A-D])\b", pred.upper())
    if m:
        return m.group(1)
    # first character
    if pred and pred[0].upper() in "ABCD":
        return pred[0].upper()
    return pred.upper()[:1] if pred else ""


def streaming_bench_process_results(doc: dict, results: list[str]) -> dict:
    """Score one sample."""
    pred_raw = results[0] if results else ""
    pred = _extract_letter(pred_raw)
    gt = doc.get("answer", "").strip().upper()

    correct = int(pred == gt and gt in "ABCD")

    return {
        "streaming_bench_accuracy": {
            "question_id": doc.get("question_id", ""),
            "category": doc.get("category", ""),
            "task_type": doc.get("task_type", ""),
            "pred": pred,
            "gt": gt,
            "correct": correct,
        }
    }


def streaming_bench_aggregate_results(results: list[dict]) -> dict:
    """
    Accuracy overall, per category and per task type.

    Args:
        results: dicts returned by process_results
    Returns:
        {"overall": float, "by_category": {...}, "by_task_type": {...}}
    """
    total_correct = 0
    total_count = 0

    by_category: dict[str, list[int]] = defaultdict(list)
    by_task_type: dict[str, list[int]] = defaultdict(list)

    for r in results:
        c = r["correct"]
        cat = r.get("category", "unknown")
        tt = r.get("task_type", "unknown")

        total_correct += c
        total_count += 1
        by_category[cat].append(c)
        by_task_type[tt].append(c)

    overall = total_correct / total_count if total_count > 0 else 0.0

    cat_acc = {cat: sum(v) / len(v) for cat, v in by_category.items() if v}
    tt_acc = {tt: sum(v) / len(v) for tt, v in by_task_type.items() if v}

    # log
    eval_logger.info(f"\n=== StreamingBench Results ===")
    eval_logger.info(f"Overall Accuracy: {overall:.4f} ({total_correct}/{total_count})")
    eval_logger.info("\n[By Category]")
    for cat, acc in sorted(cat_acc.items()):
        cnt = len(by_category[cat])
        eval_logger.info(f"  {cat}: {acc:.4f} ({sum(by_category[cat])}/{cnt})")
    eval_logger.info("\n[By Task Type]")
    for tt, acc in sorted(tt_acc.items()):
        cnt = len(by_task_type[tt])
        eval_logger.info(f"  {tt}: {acc:.4f} ({sum(by_task_type[tt])}/{cnt})")

    return {
        "overall": overall,
        "by_category": cat_acc,
        "by_task_type": tt_acc,
        "total_correct": total_correct,
        "total_count": total_count,
    }
