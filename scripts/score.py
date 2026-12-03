"""Score lmms-eval sample logs in the format of the paper tables.

    python scripts/score.py OUT_DIR [OUT_DIR ...] [--gate GATE_DECISIONS.jsonl] [--json out.json]

* OVO-Bench (Table 1): per-task accuracy, macro average per taxonomy
  (Real-Time / Backward / Forward), Overall = mean of the three averages.
* StreamingBench (Table 2): per-task accuracy; "All" of a dimension is the
  accuracy over its questions (Sequential QA is reported under Contextual
  Understanding); Overall = (2500*RT + 1000*Omni + 1000*Contextual) / 4500.
* Proactive Output: a question is correct iff the response decision taken one
  second after the ground-truth moment is "respond" and the answer (as recorded by
  the lmms-eval task, i.e. its first 200 characters) contains the expected output. With ``--gate`` the decision comes from the TimeTraveler gate
  (gate_decisions.jsonl); otherwise from the answer model's own yes/no reply.
"""

import argparse
import glob
import json
import os
import re
import sys
from collections import OrderedDict, defaultdict

OVO_RT = ["OCR", "ACR", "ATR", "STU", "FPD", "OJR"]
OVO_BW = ["EPM", "ASI", "HLD"]
OVO_FW = ["REC", "SSR", "CRR"]

SB_RT = ["Object Perception", "Causal Reasoning", "Clips Summarize", "Attribute Perception", "Event Understanding",
         "Text-Rich Understanding", "Prospective Reasoning", "Spatial Understanding", "Action Perception", "Counting"]
SB_OMNI = ["Emotion Recognition", "Scene Understanding", "Source Discrimination", "Multimodal Alignment"]
SB_CTX = ["Anomaly Context Understanding", "Misleading Context Recognition", "Sequential Question Answering"]
SB_ABBR = {"Object Perception": "OP", "Causal Reasoning": "CR", "Clips Summarize": "CS", "Attribute Perception": "ATP",
           "Event Understanding": "EU", "Text-Rich Understanding": "TR", "Prospective Reasoning": "PR",
           "Spatial Understanding": "SU", "Action Perception": "ACP", "Counting": "CT", "Emotion Recognition": "ER",
           "Scene Understanding": "SCU", "Source Discrimination": "SD", "Multimodal Alignment": "MA",
           "Anomaly Context Understanding": "ACU", "Misleading Context Recognition": "MCU",
           "Sequential Question Answering": "SQA", "Proactive Output": "PO"}


def iter_samples(dirs):
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "*samples_*.jsonl"), recursive=True)):
            with open(f) as fh:
                for line in fh:
                    if line.strip():
                        yield json.loads(line)


def collect(dirs):
    bwrt, fwd, sb, po = {}, {}, {}, {}
    for s in iter_samples(dirs):
        if "back_real_acc" in s:
            r = s["back_real_acc"]; bwrt[r["id"]] = r
        elif "forward_acc" in s:
            r = s["forward_acc"]; fwd[r["id"]] = r
        elif "streaming_bench_accuracy" in s:
            r = s["streaming_bench_accuracy"]; sb[r["question_id"]] = r
        elif "proactive_gt_accuracy" in s:
            r = s["proactive_gt_accuracy"]; po[r["question_id"]] = r
    return bwrt, fwd, sb, po


def pct(x):
    return 100.0 * x


def score_ovo(bwrt, fwd):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "third_party", "lmms-eval"))
    from lmms_eval.tasks.ovobench.score_utils.score import calculate_score_backward_realtime, calculate_score_forward

    out = OrderedDict()
    if bwrt:
        _, sc = calculate_score_backward_realtime([dict(v) for v in bwrt.values()])
        for t in OVO_RT + OVO_BW:
            if t in sc:
                out[t] = pct(sum(sc[t]) / len(sc[t]))
        if all(t in out for t in OVO_RT):
            out["RT Avg"] = sum(out[t] for t in OVO_RT) / len(OVO_RT)
        if all(t in out for t in OVO_BW):
            out["BW Avg"] = sum(out[t] for t in OVO_BW) / len(OVO_BW)
    if fwd:
        _, sc = calculate_score_forward([json.loads(json.dumps(v)) for v in fwd.values()])
        for t in OVO_FW:
            if t in sc and sc[t]:
                out[t] = pct(sum(sc[t]) / len(sc[t]))
        if all(t in out for t in OVO_FW):
            out["FWD Avg"] = sum(out[t] for t in OVO_FW) / len(OVO_FW)
    if all(k in out for k in ("RT Avg", "BW Avg", "FWD Avg")):
        out["Overall"] = (out["RT Avg"] + out["BW Avg"] + out["FWD Avg"]) / 3
    out["#questions"] = {"backward/realtime": len(bwrt), "forward": len(fwd)}
    return out


def load_gate(path):
    gate = defaultdict(dict)
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            gate[d["qid"]][int(d["t_now"])] = d
    return gate


def po_correct(rows, gate=None):
    """rows: proactive_gt_accuracy entries (Proactive Output only)."""
    n = c = 0
    for q, a in rows.items():
        if a.get("task_type") != "Proactive Output":
            continue
        n += 1
        ans = (a.get("real_response") or "").strip()
        exp = (a.get("gt_output") or "")
        cue = bool(ans) and bool(exp) and exp.lower() in ans.lower()
        if gate is None:
            # the answer model decides by itself ("Is it the right time to output ...?")
            respond = "yes" in (a.get("meta_response") or "").strip().lower()
        else:
            g = gate.get(q, {})
            t_gt = next(iter(g.values()))["t_gt"] if g else None
            d = g.get(t_gt + 1) if t_gt is not None else None
            respond = d is not None and float(d["yes_prob"]) > 0.5
        c += int(respond and cue)
    return c, n


def score_sb(sb, po, gate=None):
    out = OrderedDict()
    by = defaultdict(lambda: [0, 0])
    for r in sb.values():
        by[r["task_type"]][0] += int(r["correct"]); by[r["task_type"]][1] += 1
    for t in SB_RT + SB_OMNI + SB_CTX:
        if by[t][1]:
            out[SB_ABBR[t]] = pct(by[t][0] / by[t][1])
    if po:
        c, n = po_correct(po, gate)
        if n:
            by["Proactive Output"] = [c, n]
            out["PO"] = pct(c / n)
    dims = {"RT All": SB_RT, "Omni All": SB_OMNI, "Contextual All": SB_CTX + ["Proactive Output"]}
    for name, ts in dims.items():
        c = sum(by[t][0] for t in ts); n = sum(by[t][1] for t in ts)
        if n:
            out[name] = pct(c / n)
    if all(k in out for k in dims) and "PO" in out:
        out["Overall"] = (2500 * out["RT All"] + 1000 * out["Omni All"] + 1000 * out["Contextual All"]) / 4500
    out["#questions"] = {"mcq": len(sb), "proactive": sum(1 for a in po.values() if a.get("task_type") == "Proactive Output")}
    return out


def fmt(res):
    return "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in res.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--gate", default=None, help="gate_decisions.jsonl (TimeTraveler Proactive Output)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    bwrt, fwd, sb, po = collect(args.dirs)
    report = {}
    if bwrt or fwd:
        report["OVO-Bench"] = score_ovo(bwrt, fwd)
        print("OVO-Bench      ", fmt(report["OVO-Bench"]))
    if sb or po:
        report["StreamingBench"] = score_sb(sb, po, load_gate(args.gate) if args.gate else None)
        print("StreamingBench ", fmt(report["StreamingBench"]))
    if args.json:
        json.dump(report, open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
