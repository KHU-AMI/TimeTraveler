"""OVO-Bench bookkeeping.

OVO-Bench is distributed as clips that are already cut at the query time
(``chunked_videos/{id}.mp4`` for Backward/Real-Time, ``{id}_{round}.mp4`` for
the rounds of Forward Active Responding). Several clips are cut from the same
source video, and each is a prefix of that source stream. To avoid captioning
the same stream many times, only one representative clip is captioned:

* Backward / Real-Time: per (source video, task), the clip with the largest
  query time;
* Forward: per question, the clip of its last round ``{id}_{max_round}``.

The annotation files are the ones shipped with the lmms-eval task
(``third_party/lmms-eval/lmms_eval/tasks/ovobench/ovobench_data``), identical
to OVO-Bench's ``ovo_bench_new.json``.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from timetraveler.benchmarks.common import repo_root

SPLITS = ("backward", "realtime", "forward")
FORWARD_TASKS = {"REC", "CRR", "SSR"}


def default_data_dir() -> str:
    return os.path.join(repo_root(), "third_party", "lmms-eval", "lmms_eval", "tasks", "ovobench", "ovobench_data")


def load_splits(data_dir: Optional[str] = None) -> Dict[str, List[Dict[str, Any]]]:
    data_dir = data_dir or default_data_dir()
    out = {}
    for split in SPLITS:
        with open(os.path.join(data_dir, split, "data.json"), "r", encoding="utf-8") as f:
            out[split] = json.load(f)
    return out


def all_rows(splits: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    return [r for s in SPLITS for r in splits[s]]


def question_id(split: str, row: Dict[str, Any]) -> str:
    """Question ids used by the planner / evaluation: "{split}_{OVO id}"
    (e.g. "backward_12", "realtime_631", "forward_1468")."""
    return f"{split}_{row['id']}"


# --------------------------------------------------------------------------- #
#  Which clips are captioned                                                  #
# --------------------------------------------------------------------------- #


def caption_targets(rows: Iterable[Dict[str, Any]], video_dir: str) -> List[str]:
    """Clip stems to caption (deduplicated, in annotation order)."""
    rows = list(rows)
    br_groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for item in rows:
        if item["task"] in FORWARD_TASKS:
            continue
        rt = item.get("realtime") or 0
        name = str(item["id"])
        if not os.path.isfile(os.path.join(video_dir, f"{name}.mp4")):
            continue
        key = (item["video"], item["task"])
        if key not in br_groups or rt > br_groups[key]["realtime"]:
            br_groups[key] = {"name": name, "realtime": rt}

    files = os.listdir(video_dir)
    fw_names: Dict[Any, str] = {}
    for item in rows:
        if item["task"] not in FORWARD_TASKS or item["id"] in fw_names:
            continue
        pat = re.compile(rf"^{item['id']}_(\d+)\.mp4$")
        rounds = [int(m.group(1)) for fn in files if (m := pat.match(fn))]
        if rounds:
            fw_names[item["id"]] = f"{item['id']}_{max(rounds)}"

    names, seen = [], set()
    for n in [v["name"] for v in br_groups.values()] + list(fw_names.values()):
        if n not in seen:
            seen.add(n)
            names.append(n)
    return names


# --------------------------------------------------------------------------- #
#  Dictionary keys                                                            #
# --------------------------------------------------------------------------- #


def lookback_key_maps(rows: Iterable[Dict[str, Any]], caption_keys: Iterable[str]):
    """Dictionary entry searched by past lookback.

    Returns (br_map, fw_map):
      br_map[(source, task)] -> representative clip stem (Backward / Real-Time)
      fw_map[ovo_id]         -> "{id}_{max_round}" (Forward)
    """
    keys_sorted = sorted(caption_keys)
    br: Dict[Tuple[str, str], Dict[str, Any]] = {}
    fw: Dict[Any, str] = {}
    for row in rows:
        task = row.get("task", "")
        if task in FORWARD_TASKS:
            if row["id"] in fw:
                continue
            chunk = next((k for k in keys_sorted if k.startswith(f"{row['id']}_")), None)
            if chunk is not None:
                fw[row["id"]] = chunk
        else:
            rt = float(row.get("realtime") or 0)
            key = (row["video"], task)
            if key not in br or rt > br[key]["rt"]:
                br[key] = {"vid": str(row["id"]), "rt": rt}
    return {k: v["vid"] for k, v in br.items()}, fw


def options_text(row: Dict[str, Any]) -> str:
    """Retrieval query text: question followed by its options (one per line)."""
    question = str(row.get("question", "")).strip()
    options = row.get("options", [])
    if not isinstance(options, list):
        options = []
    return question + ("\n" + "\n".join(str(o) for o in options) if options else "")


def iter_retrieval_queries(splits, caption_keys) -> Iterator[Dict[str, Any]]:
    """One retrieval query per Backward/Real-Time question and per Forward round.

    Yields {"key", "video_key", "question", "end_time"}; ``key`` matches the
    ranking keys read by the evaluation code.
    """
    br_map, fw_map = lookback_key_maps(all_rows(splits), caption_keys)
    for split in SPLITS:
        for row in splits[split]:
            task = row.get("task", "")
            if task in FORWARD_TASKS:
                video_key = fw_map.get(row["id"]) or str(row["id"])
                for r, info in enumerate(row.get("test_info") or []):
                    if task == "REC":
                        activity = row.get("activity", "")
                        q = f"How many times did they {activity}?" if activity else ""
                    elif task == "SSR":
                        q = info.get("step", "")
                    else:  # CRR
                        q = options_text(row)
                    yield {"key": f"forward_{row['id']}_r{r}", "video_key": video_key, "question": q,
                           "end_time": float(info.get("realtime") or 0)}
            else:
                yield {"key": question_id(split, row),
                       "video_key": br_map.get((row["video"], task), str(row["id"])),
                       "question": options_text(row),
                       "end_time": float(row.get("realtime") or 0)}


def planner_queries(splits, dictionary: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """Planner inputs: question text, dictionary key and time of the current caption.

    Backward / Real-Time: the question text alone, read at the query time on
    the lookback entry. Forward: queries are routed once, at the time they are
    asked, with a declarative phrasing of the request.
    """
    br_map, _ = lookback_key_maps(all_rows(splits), dictionary.keys())
    for split in ("backward", "realtime"):
        for row in splits[split]:
            yield {"question_id": question_id(split, row),
                   "video_key": br_map.get((row["video"], row.get("task", "")), str(row["id"])),
                   "t_sec": float(row.get("realtime") or 0),
                   "question": row["question"],
                   "missing": "(unavailable)", "empty": "(no caption at this time)"}
    for row in splits["forward"]:
        vk = next((k for k in dictionary if k.startswith(f"{row['id']}_")), None)
        t = row.get("ask_time")
        if t is None:
            ti = row.get("test_info") or []
            t = ti[0].get("realtime", 0) if ti else 0
        try:
            t = float(t or 0)
        except (TypeError, ValueError):
            t = 0.0
        yield {"question_id": question_id("forward", row), "video_key": vk, "t_sec": t,
               "question": forward_planner_question(row),
               "missing": "(no caption available)", "empty": "(no caption available)"}


def forward_planner_question(row: Dict[str, Any]) -> str:
    task = row["task"]
    if task == "CRR":
        return row.get("question", "")
    if task == "REC":
        return f"Has the following activity occurred yet in the video: {row.get('activity', '')}?"
    if task == "SSR":
        steps = "; ".join(row.get("all_steps") or [])
        return f"From the tutorial '{row.get('tutorial', '')}' which has steps [{steps}], what step is currently being performed?"
    return row.get("question", "")
