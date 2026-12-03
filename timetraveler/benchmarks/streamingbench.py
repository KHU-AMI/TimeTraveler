"""StreamingBench bookkeeping.

Questions are read from ``streaming_bench_all.jsonl`` (4,250 multiple-choice
questions followed by the 250 Proactive Output questions), produced by
``scripts/prepare_streamingbench.py``. Each row carries question_id, category,
subcategory, sample_id, question, options, time_stamp, video_path and, for
Proactive Output, ground_truth_time_stamp / ground_truth_output.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterator, List, Optional

from timetraveler.benchmarks.common import parse_timestamp, read_jsonl

PROACTIVE_CATEGORY = "Proactive_Output"


def load_questions(path: str) -> List[Dict[str, Any]]:
    return read_jsonl(path)


def video_key(doc: Dict[str, Any]) -> str:
    """Dictionary key: "Category[/Subcategory]/sample_N"."""
    category = str(doc.get("category", "")).strip()
    subcategory = str(doc.get("subcategory") or "").strip()
    sample_id = str(doc.get("sample_id", "")).strip()
    if subcategory:
        return f"{category}/{subcategory}/{sample_id}"
    return f"{category}/{sample_id}"


def video_key_from_path(video_path: str) -> str:
    """Dictionary key from a video path ".../<Category>[/<Sub>]/sample_N/video.mp4"."""
    parts = video_path.replace("\\", "/").rstrip("/").split("/")
    categories = {"Real_Time_Visual_Understanding", "Sequential_Question_Answering",
                  "Contextual_Understanding", "Omni_Source_Understanding", "Proactive_Output"}
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].startswith("sample_"):
            for j in range(i - 1, -1, -1):
                if parts[j] in categories:
                    return "/".join(parts[j: i + 1])
            return parts[i]
    stem = parts[-1].rsplit(".", 1)[0]
    return stem


def planner_video_key(question_id: str) -> Optional[str]:
    """Dictionary key used for the planner's current-frame caption.

    Derived from the question id ("<Task Name>_sample_<N>_<k>" ->
    "<Task_Name>/sample_<N>"). For tasks stored under a parent category
    (Contextual and Omni-Source subtasks) this key does not exist in the
    dictionary and the planner sees "(no caption available)".
    """
    parts = question_id.rsplit("_", 1)
    head = parts[0] if len(parts) == 2 else question_id
    m = re.match(r"^(.*?)(_sample_\d+)$", head)
    if not m:
        return None
    cat = m.group(1).replace(" ", "_").replace("-", "_")
    return f"{cat}/{m.group(2)[1:]}"


def retrieval_question(doc: Dict[str, Any]) -> str:
    """Retrieval query text: question followed by its options (one per line)."""
    question = str(doc.get("question", "")).strip()
    options = doc.get("options", [])
    if not isinstance(options, list):
        options = []
    return question + ("\n" + "\n".join(str(o) for o in options) if options else "")


def iter_retrieval_queries(docs: List[Dict[str, Any]]) -> Iterator[Dict[str, Any]]:
    """One retrieval query per question (ranked over the whole video; causality
    is enforced at selection time)."""
    for doc in docs:
        yield {"key": doc["question_id"], "video_key": video_key(doc),
               "question": retrieval_question(doc), "end_time": None}


def planner_queries(docs: List[Dict[str, Any]]) -> Iterator[Dict[str, Any]]:
    for doc in docs:
        yield {"question_id": doc["question_id"],
               "video_key": planner_video_key(doc["question_id"]),
               "t_sec": parse_timestamp(doc.get("time_stamp", "")),
               "question": doc.get("question", ""),
               "missing": "(no caption available)", "empty": "(no caption available)"}


def proactive_questions(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [d for d in docs if d.get("category") == PROACTIVE_CATEGORY]
