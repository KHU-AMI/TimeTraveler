"""StreamingBench Proactive Output accuracy with the observe-or-respond gate.

Evaluation moment: one second after the annotated event (t_gt + 1). A question
counts as correct iff, at that moment,
  * the gate decides to respond (p(yes) > 0.5), and
  * the answer model's response (lmms-eval task ``streaming_bench_proactive_gt``,
    video observed up to t_gt + 1) contains the requested output
    (case-insensitive substring).
Only ``task_type == "Proactive Output"`` rows are scored (248 of 250).

::

    python -m timetraveler.benchmarks.proactive_score \\
        --gate assets/streamingbench/gate_decisions.jsonl \\
        --samples 'outputs/sb_proactive/**/*samples_streaming_bench_proactive_gt.jsonl'
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from typing import Dict, Iterable, List


def load_gate(path: str) -> Dict[str, Dict[int, dict]]:
    gate: Dict[str, Dict[int, dict]] = defaultdict(dict)
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            gate[d["qid"]][int(d["t_now"])] = d
    return gate


def load_answers(patterns: Iterable[str]) -> Dict[str, dict]:
    out = {}
    for pat in patterns:
        for fn in glob.glob(pat, recursive=True):
            with open(fn) as f:
                for line in f:
                    s = json.loads(line)
                    a = s["proactive_gt_accuracy"]
                    out[a["question_id"]] = a
    return out


def score(gate: Dict[str, Dict[int, dict]], answers: Dict[str, dict], threshold: float = 0.5) -> Dict[str, float]:
    n = correct = responded = 0
    for qid, a in answers.items():
        if a.get("task_type") != "Proactive Output":
            continue
        n += 1
        polls = gate.get(qid, {})
        d = None
        if polls:
            t_gt = next(iter(polls.values()))["t_gt"]
            d = polls.get(int(t_gt) + 1) if t_gt is not None else None
        fired = d is not None and d["yes_prob"] > threshold
        response = (a.get("real_response") or "")
        match = response != "" and (a.get("gt_output") or "").lower() in response.lower()
        responded += fired
        correct += fired and match
    return {"n": n, "correct": correct, "responded": responded,
            "accuracy": 100.0 * correct / n if n else 0.0}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate", required=True, help="gate_decisions.jsonl")
    ap.add_argument("--samples", nargs="+", required=True, help="lmms-eval *_samples_*.jsonl (glob patterns)")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args(argv)
    res = score(load_gate(args.gate), load_answers(args.samples), args.threshold)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
