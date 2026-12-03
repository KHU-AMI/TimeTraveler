"""Observe-or-respond gate for future-directed queries (Sec. 3.2, Eq. 6-7).

A frozen lightweight model (Qwen3-VL-2B-Instruct-FP8, text-only) reads the
query, the output the user asked for, and the caption of the frame at the
polling time (window W = 1), and answers yes/no. The decision is taken from the
next-token probabilities of "yes" vs "no" (greedy, one token); the gate fires
when p(yes) > 0.5.

For StreamingBench Proactive Output the gate is polled every second
(Delta_poll = 1) after the query time; ``--max-wait`` bounds the horizon and
polling stops four seconds after the annotated event (nothing later is scored)::

    python -m timetraveler.gate --questions data/streamingbench/streaming_bench_all.jsonl \\
        --dictionary assets/streamingbench/dictionary.json --plans assets/streamingbench/plans.json \\
        --output assets/streamingbench/gate_decisions.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from timetraveler.prompts import gate_prompt

GATE_MODEL = "Qwen/Qwen3-VL-2B-Instruct-FP8"
THRESHOLD = 0.5


def captions_by_second(frames: Sequence[Dict[str, Any]]) -> Dict[int, str]:
    return {int(round(f["timestamp_s"])): (f.get("caption") or "")
            for f in frames if not f.get("error") and f.get("caption")}


def caption_at(cap_by_t: Dict[int, str], t_now: int) -> str:
    """Caption of the frame at the polling time (neighbouring second as fallback)."""
    return cap_by_t.get(t_now) or cap_by_t.get(t_now - 1) or cap_by_t.get(t_now + 1) or ""


class Gate:
    def __init__(self, model: str = GATE_MODEL, gpu_memory_utilization: float = 0.85,
                 max_model_len: int = 8192, threshold: float = THRESHOLD, llm=None):
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.threshold = threshold
        self.llm = llm or LLM(model=model, dtype="auto", max_model_len=max_model_len,
                              gpu_memory_utilization=gpu_memory_utilization, trust_remote_code=True)
        tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)

        def first_id(text):
            ids = tok(text, add_special_tokens=False).input_ids
            return ids[0] if ids else None

        self.yes_ids = (first_id("yes"), first_id("Yes"))
        self.no_ids = (first_id("no"), first_id("No"))
        self.sampling = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)

    def _probs(self, output) -> Tuple[float, float, float, str]:
        o = output.outputs[0]
        lp = o.logprobs[0] if o.logprobs else {}

        def get(tid):
            if tid is None or tid not in lp:
                return -1e9
            v = lp[tid]
            return float(v.logprob if hasattr(v, "logprob") else v)

        yes_lp = max(get(i) for i in self.yes_ids)
        no_lp = max(get(i) for i in self.no_ids)
        if yes_lp <= -1e8 and no_lp <= -1e8:
            yes_p = 0.5
        else:
            mx = max(yes_lp, no_lp)
            ey = math.exp(yes_lp - mx) if yes_lp > -1e8 else 0.0
            en = math.exp(no_lp - mx) if no_lp > -1e8 else 0.0
            z = ey + en
            yes_p = ey / z if z > 0 else 0.5
        return yes_p, yes_lp, no_lp, o.text

    def yes_prob_many(self, prompts: Sequence[str], batch_size: int = 64) -> List[Dict[str, Any]]:
        res = []
        for b in range(0, len(prompts), batch_size):
            msgs = [[{"role": "user", "content": p}] for p in prompts[b: b + batch_size]]
            for out in self.llm.chat(msgs, sampling_params=self.sampling, use_tqdm=False):
                yes_p, yes_lp, no_lp, raw = self._probs(out)
                res.append({"yes_prob": yes_p, "no_prob": 1 - yes_p, "yes_logprob": yes_lp,
                            "no_logprob": no_lp, "fired": bool(yes_p > self.threshold), "raw_out": raw})
        return res

    def should_respond(self, question: str, expected_output: str, t_q: int, t_now: int,
                       caption: str) -> Tuple[bool, float]:
        r = self.yes_prob_many([gate_prompt(question, expected_output, t_q, t_now, caption)])[0]
        return r["fired"], r["yes_prob"]


def proactive_polls(docs, dictionary: Dict[str, Any], plans: Dict[str, str],
                    max_wait: int = 60) -> List[Dict[str, Any]]:
    """Polling rows for future-routed StreamingBench Proactive Output queries."""
    from timetraveler.benchmarks import streamingbench
    from timetraveler.benchmarks.common import parse_timestamp

    rows = []
    for doc in streamingbench.proactive_questions(docs):
        qid = doc["question_id"]
        if plans.get(qid) != "future":
            continue
        t_q = int(parse_timestamp(doc["time_stamp"]))
        t_gt = int(parse_timestamp(doc["ground_truth_time_stamp"])) if doc.get("ground_truth_time_stamp") else None
        t_max = t_q + max_wait if t_gt is None else min(t_q + max_wait, t_gt + 4)
        entry = dictionary.get(streamingbench.video_key(doc))
        if not entry or not entry.get("frames"):
            continue  # no dictionary for this video: the query is never answered
        caps = captions_by_second(entry["frames"])
        for t_now in range(t_q + 1, t_max + 1):
            rows.append({"qid": qid, "task_type": doc.get("task_type"), "t_q": t_q, "t_gt": t_gt, "t_now": t_now,
                         "prompt": gate_prompt(doc["question"], doc.get("ground_truth_output", ""),
                                               t_q, t_now, caption_at(caps, t_now))})
    return rows


def main(argv=None) -> None:
    from timetraveler.benchmarks import streamingbench
    from timetraveler.benchmarks.common import load_dictionary
    from timetraveler.memory import load_plans

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True, help="streaming_bench_all.jsonl")
    ap.add_argument("--dictionary", required=True)
    ap.add_argument("--plans", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=GATE_MODEL)
    ap.add_argument("--max-wait", type=int, default=60, help="observation horizon in seconds")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = ap.parse_args(argv)

    polls = proactive_polls(streamingbench.load_questions(args.questions), load_dictionary(args.dictionary),
                            load_plans(args.plans), args.max_wait)
    print(f"{len(set(p['qid'] for p in polls))} gated queries, {len(polls)} polling steps")
    gate = Gate(args.model, gpu_memory_utilization=args.gpu_memory_utilization)
    res = gate.yes_prob_many([p["prompt"] for p in polls])
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for p, r in zip(polls, res):
            row = {k: p[k] for k in ("qid", "task_type", "t_q", "t_gt", "t_now")}
            row.update(r)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
