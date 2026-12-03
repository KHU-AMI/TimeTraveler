"""Temporal Strategy Planner: route a query to past / current / future (Sec. 3.2).

A frozen lightweight instruction model (Qwen3-VL-2B-Instruct-FP8, text-only)
reads the question together with the caption of the current frame and outputs
one word. Greedy decoding, at most 16 new tokens; unparsable outputs are kept
as "unknown" and treated as ``current`` downstream.

::

    python -m timetraveler.planner --benchmark ovobench \\
        --dictionary assets/ovobench/dictionary.json --output assets/ovobench/plans.json
    python -m timetraveler.planner --benchmark streamingbench \\
        --questions data/streamingbench/streaming_bench_all.jsonl \\
        --dictionary assets/streamingbench/dictionary.json --output assets/streamingbench/plans.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence

from timetraveler.prompts import PLANNER_PROMPT

PLANNER_MODEL = "Qwen/Qwen3-VL-2B-Instruct-FP8"
MAX_CAPTION_CHARS = 400


def extract_label(text: str) -> str:
    s = (text or "").lower().strip()
    for label in ("current", "past", "future"):
        if re.search(rf"\b{label}\b", s):
            return label
    if s.startswith("c"):
        return "current"
    if s.startswith("p"):
        return "past"
    if s.startswith("f"):
        return "future"
    return "unknown"


def current_caption(frames: Iterable[Dict[str, Any]], t_sec: float, max_chars: int = MAX_CAPTION_CHARS) -> str:
    """Caption of the latest frame not after ``t_sec`` (closest to floor(t_sec)),
    flattened to one line and truncated to ``max_chars``."""
    target = int(t_sec)
    best, best_diff = None, 10 ** 9
    for fr in frames:
        if fr.get("error"):
            continue
        ts = float(fr.get("timestamp_s", -1))
        if ts < 0 or ts > t_sec:
            continue
        diff = abs(ts - target)
        if diff < best_diff:
            best_diff, best = diff, fr
    if best is None:
        return ""
    cap = (best.get("caption") or "").replace("\n", " ").strip()
    if len(cap) > max_chars:
        cap = cap[:max_chars].rstrip() + "..."
    return cap


def planner_text(question: str, caption: str) -> str:
    return PLANNER_PROMPT.replace("{caption}", caption).replace("{question}", question)


class Planner:
    def __init__(self, model: str = PLANNER_MODEL, gpu_memory_utilization: float = 0.7,
                 max_model_len: int = 4096, seed: int = 3407, llm=None, processor=None):
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        self.model = model
        self.processor = processor or AutoProcessor.from_pretrained(model)
        self.llm = llm or LLM(model=model, gpu_memory_utilization=gpu_memory_utilization,
                              max_model_len=max_model_len, trust_remote_code=True, seed=seed)
        self.sampling = SamplingParams(temperature=0.0, max_tokens=16)

    def _prompt(self, question: str, caption: str) -> Dict[str, Any]:
        msgs = [{"role": "user", "content": [{"type": "text", "text": planner_text(question, caption)}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  chat_template_kwargs={"enable_thinking": False})
        return {"prompt": text, "multi_modal_data": {}}

    def plan_many(self, questions: Sequence[str], captions: Sequence[str]) -> List[Dict[str, str]]:
        outs = self.llm.generate([self._prompt(q, c) for q, c in zip(questions, captions)],
                                 sampling_params=self.sampling)
        raws = [o.outputs[0].text for o in outs]
        return [{"strategy": extract_label(r), "raw": r.strip()} for r in raws]

    def plan(self, question: str, caption: str) -> str:
        """past | current | future (anything else is mapped to current)."""
        s = self.plan_many([question], [caption])[0]["strategy"]
        return s if s in ("past", "current", "future") else "current"


def benchmark_inputs(benchmark: str, dictionary: Dict[str, Any], questions: Optional[str] = None,
                     ovo_data_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    if benchmark == "ovobench":
        from timetraveler.benchmarks import ovobench
        items = list(ovobench.planner_queries(ovobench.load_splits(ovo_data_dir), dictionary))
    else:
        from timetraveler.benchmarks import streamingbench
        items = list(streamingbench.planner_queries(streamingbench.load_questions(questions)))
    for it in items:
        vk = it["video_key"]
        if not vk or vk not in dictionary:
            it["caption"] = it["missing"]
            continue
        cap = current_caption(dictionary[vk].get("frames", []), it["t_sec"])
        it["caption"] = cap or it["empty"]
    return items


def main(argv=None) -> None:
    from timetraveler.benchmarks.common import load_dictionary

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", choices=["ovobench", "streamingbench"], required=True)
    ap.add_argument("--dictionary", required=True)
    ap.add_argument("--questions", help="[streamingbench] streaming_bench_all.jsonl")
    ap.add_argument("--ovo-data-dir", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=PLANNER_MODEL)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    args = ap.parse_args(argv)

    dictionary = load_dictionary(args.dictionary)
    items = benchmark_inputs(args.benchmark, dictionary, args.questions, args.ovo_data_dir)
    planner = Planner(args.model, gpu_memory_utilization=args.gpu_memory_utilization)
    res = planner.plan_many([it["question"] for it in items], [it["caption"] for it in items])
    plans = {it["question_id"]: r["strategy"] for it, r in zip(items, res)}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"planner": args.model, "plans": plans}, f, indent=0)
    print(f"{len(plans)} plans -> {args.output}  {dict(Counter(plans.values()))}")


if __name__ == "__main__":
    main()
