"""StreamingBench Proactive Output -- evaluation at the ground-truth moment.

Each question ("When X happens, output Y") is evaluated once, on the clip
[0, gt + 1 s]:
  round 0  respond-or-wait query: "<question> Is it the right time to output "Y"?
           Answer only yes or no."
  round 1  the question itself on the same clip (asked when the answer is yes, or
           always when STREAMING_BENCH_GT_ALWAYS_REAL_Q=1 so that a separate gate
           can make the respond-or-wait decision)
  round 2  summary (meta_response, real_response, is_yes, is_correct)
is_correct = yes AND Y (lower-cased) is a substring of the answer.
"""

import json
import os
import re
from collections import defaultdict

from loguru import logger as eval_logger

VIDEO_ROOT = os.path.join(os.path.expandvars(os.environ.get("TT_DATA", "data")), "streamingbench", "videos", "Proactive_Output")

# Separator used to encode end_sec in the video path string.
# vllm_generate.py parses this to use the full-video cache (decode once, slice per round).
_PROACTIVE_SEP = "|||end="


# ── helpers ──────────────────────────────────────────────────────────────────

def _parse_time_sec(ts: str) -> int:
    """'HH:MM:SS' or 'MM:SS' → seconds."""
    parts = ts.strip().split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + int(parts[1])
    return int(ts)


def _proactive_path(video_path: str, end_sec: int) -> str:
    """Encode end_sec into path string for full-video cache slicing in vllm_generate."""
    return f"{video_path}{_PROACTIVE_SEP}{end_sec}"


def _get_video_path(doc: dict) -> str:
    """Infer video path from question_id field.
    Supports 'Proactive Output_sample_1_1' format (full CSV).
    """
    qid = doc["question_id"]
    m = re.search(r"sample_(\d+)", qid)
    if not m:
        raise ValueError(f"[Proactive] Cannot parse sample number from question_id: {qid!r}")
    return os.path.join(VIDEO_ROOT, f"sample_{m.group(1)}", "video.mp4")




def _is_yes(s) -> bool:
    """True if response is a meta-Q yes."""
    return "yes" in str(s).strip().lower()




# ── process_docs ─────────────────────────────────────────────────────────────

def process_docs_proactive(dataset):
    """Shard support (reuses streaming_bench sharding env vars)."""
    from lmms_eval.tasks._task_utils.tt_subset import tag_and_select
    from lmms_eval.tasks.streaming_bench.utils import process_docs_sharded
    return process_docs_sharded(tag_and_select(dataset, "streaming_bench_proactive_gt"))




# info dict returned to generate_until_multi_round to suppress history accumulation
_NO_HISTORY = {"no_history": True}








# ════════════════════════════════════════════════════════════════════════════
# GT-only mode (no polling) — single meta-Q at clip [0, gt_sec+1]
# ════════════════════════════════════════════════════════════════════════════
# Same prompt scheme as canon-style (meta-Q + optional real-Q if "yes"),
# but evaluation occurs ONLY at GT time. ~22× faster than continuous polling.
#
# Round flow per doc:
#   round 0 (initial):  meta-Q on clip[0, gt_sec+1]  → "yes"|"no"
#   round 1:            if "yes" → real-Q on same clip → cue answer
#                       if "no"  → terminate immediately
#   round 2:            terminate, pack JSON summary
#
# Score:
#   yes_rate    : fraction of docs where meta-Q said "yes"
#   accuracy    : "yes" AND gt_output substring in real-Q response
# ════════════════════════════════════════════════════════════════════════════


def proactive_gt_doc_to_visual(doc: dict, lmms_eval_specific_kwargs=None) -> list:
    """Initial visual: video clipped to [0, gt_sec+1] (GT moment IS observed)."""
    video_path = _get_video_path(doc)
    gt_sec = _parse_time_sec(doc["ground_truth_time_stamp"])
    return [_proactive_path(video_path, gt_sec + 1)]


def proactive_gt_doc_to_text(
    doc,
    lmms_eval_specific_kwargs=None,
    previous_output=None,
    round_idx=None,
):
    """GT-only protocol — single meta-Q at GT clip, optional real-Q if yes.

    If env var STREAMING_BENCH_GT_ALWAYS_REAL_Q=1, real-Q is asked regardless
    of meta yes/no (so cue answers are pre-extracted for post-hoc gating ablations).
    """
    always_real_q = os.getenv("STREAMING_BENCH_GT_ALWAYS_REAL_Q", "0") == "1"

    question = doc["question"]
    gt_output = doc["ground_truth_output"]
    gt_sec = _parse_time_sec(doc["ground_truth_time_stamp"])

    meta_q = (
        f'{question} '
        f'Is it the right time to output "{gt_output}"? Answer only yes or no.'
    )

    # ── Round 0 (initial): meta-Q on clip [0, gt_sec+1] ────────────────────
    if round_idx is None:
        return meta_q

    if not previous_output:
        return None, None, True, [], None

    # ── Round 1: meta response is in previous_output[0] ─────────────────────
    if round_idx == 1:
        meta_resp = str(previous_output[0]).strip()
        if _is_yes(meta_resp) or always_real_q:
            # yes (or always-real-Q mode) → ask real-Q on the same clip [0, gt_sec+1]
            path = _proactive_path(_get_video_path(doc), gt_sec + 1)
            return [path], question, False, list(previous_output), _NO_HISTORY
        else:
            # No → terminate immediately
            summary = json.dumps({
                "meta_response": meta_resp,
                "real_response": "",
                "is_yes": False,
                "is_correct": False,
                "gt_output": gt_output,
            })
            return None, None, True, list(previous_output) + [summary], None

    # ── Round 2: real response is in previous_output[1] ─────────────────────
    if round_idx == 2:
        meta_resp = str(previous_output[0]).strip() if previous_output else ""
        real_resp = str(previous_output[1]).strip() if len(previous_output) > 1 else ""
        is_yes = _is_yes(meta_resp)
        # gt_output substring match (lowercased), guarded against empty/falsy
        is_correct = (
            is_yes
            and bool(gt_output)
            and gt_output.lower() in real_resp.lower()
        )
        summary = json.dumps({
            "meta_response": meta_resp,
            "real_response": real_resp,
            "is_yes": is_yes,
            "is_correct": is_correct,
            "gt_output": gt_output,
        })
        return None, None, True, list(previous_output) + [summary], None

    # Fallback (shouldn't happen)
    return None, None, True, list(previous_output) if previous_output else [], None


def proactive_gt_process_results(doc, results):
    """Decode JSON summary and emit per-doc record."""
    raw = ""
    if results:
        if isinstance(results, list):
            raw = results[-1] if results else ""
        else:
            raw = results
    is_yes = False
    is_correct = False
    real_response = ""
    meta_response = ""
    try:
        if isinstance(raw, str) and raw.strip().startswith("{"):
            summary = json.loads(raw)
            if isinstance(summary, dict):
                is_yes = bool(summary.get("is_yes", False))
                is_correct = bool(summary.get("is_correct", False))
                real_response = str(summary.get("real_response", ""))
                meta_response = str(summary.get("meta_response", ""))
    except (json.JSONDecodeError, TypeError) as e:
        eval_logger.warning(
            f"[Proactive-GT] Failed to parse summary for {doc.get('question_id')}: "
            f"{str(raw)[:120]!r} ({e})"
        )

    return {
        "proactive_gt_accuracy": {
            "question_id": doc.get("question_id", ""),
            "task_type": doc.get("task_type", ""),
            "category": doc.get("category", ""),
            "gt_output": doc.get("ground_truth_output", ""),
            "meta_response": meta_response[:200],
            "real_response": real_response[:200],
            "is_yes": is_yes,
            "is_correct": is_correct,
        }
    }


def proactive_gt_aggregate_results(results, args):
    """Aggregate yes_rate + accuracy."""
    total = len(results)
    if total == 0:
        return {"total": 0, "yes_rate": 0.0, "accuracy": 0.0}

    n_yes = sum(1 for r in results if r.get("is_yes"))
    n_correct = sum(1 for r in results if r.get("is_correct"))

    by_type: dict = defaultdict(lambda: {"yes": 0, "correct": 0, "total": 0})
    for r in results:
        tt = r.get("task_type", "unknown")
        by_type[tt]["total"] += 1
        by_type[tt]["yes"] += int(r.get("is_yes", False))
        by_type[tt]["correct"] += int(r.get("is_correct", False))

    eval_logger.info("\n=== StreamingBench Proactive GT-only Results ===")
    eval_logger.info(f"Total       : {total}")
    eval_logger.info(f"Yes rate    : {100*n_yes/total:.2f}% ({n_yes}/{total})")
    eval_logger.info(f"Accuracy    : {100*n_correct/total:.2f}% ({n_correct}/{total})  (yes AND gt_output ⊂ real)")
    eval_logger.info("\n[By task_type]")
    for tt, c in sorted(by_type.items()):
        eval_logger.info(
            f"  {tt:<35}: yes={100*c['yes']/c['total']:>6.2f}%  acc={100*c['correct']/c['total']:>6.2f}%  ({c['correct']}/{c['total']})"
        )

    return {
        "total": total,
        "yes_rate": 100 * n_yes / total,
        "accuracy": 100 * n_correct / total,
        "by_task_type": {tt: {"yes_rate": 100*c["yes"]/c["total"], "accuracy": 100*c["correct"]/c["total"], "n": c["total"]} for tt,c in by_type.items()},
    }
