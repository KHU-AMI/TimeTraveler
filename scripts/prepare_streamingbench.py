"""Unpack StreamingBench videos and convert the annotation CSVs to JSONL.

    python scripts/prepare_streamingbench.py --raw <snapshot of mjuicem/StreamingBench> --out $TT_DATA/streamingbench

Produces
  <out>/videos/<Category>/[<Subcategory>/]sample_N/video.mp4
  <out>/streaming_bench_mcq.jsonl   (4,250 multiple-choice questions)
  <out>/streaming_bench_all.jsonl   (+ 250 Proactive Output questions)
  <out>/Proactive_Output.csv

Note: in the public release, Proactive_Output/sample_{45,48,50} hold files named
"Active Output_*.mp4" instead of video.mp4. As in the paper's evaluation, they are
not used (their 15 questions have no video and count as incorrect for every method).
"""

import argparse
import ast
import csv
import json
import os
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

# zip name prefix -> video directory (relative to <out>/videos)
ZIP_TO_DIR = {
    "Real-Time Visual Understanding": "Real_Time_Visual_Understanding",
    "Sequential Question Answering": "Sequential_Question_Answering",
    "Anomaly Context Understanding": "Contextual_Understanding/Anomaly_Context_Understanding",
    "Misleading Context Understanding": "Contextual_Understanding/Misleading_Context_Recognition",
    "Emotion Recognition": "Omni_Source_Understanding/Emotion_Recognition",
    "Scene Understanding": "Omni_Source_Understanding/Scene_Understanding",
    "Source Discrimination": "Omni_Source_Understanding/Source_Discrimination",
    "Multimodal Alignment": "Omni_Source_Understanding/Multimodal_Alignment",
    "Proactive Output": "Proactive_Output",
}

# annotation CSV -> (video directory, question_id prefix names a subdirectory)
CATEGORY_META = {
    "Real_Time_Visual_Understanding": ("Real_Time_Visual_Understanding", False),
    "Sequential_Question_Answering": ("Sequential_Question_Answering", False),
    "Contextual_Understanding": ("Contextual_Understanding", True),
    "Omni_Source_Understanding": ("Omni_Source_Understanding", True),
    "Proactive_Output": ("Proactive_Output", False),
}
LETTERS = ["A", "B", "C", "D", "E"]


def unpack_videos(raw: Path, out: Path) -> None:
    for zpath in sorted(raw.glob("*.zip")):
        prefix = re.sub(r"_\d+-\d+$", "", zpath.stem)
        if prefix not in ZIP_TO_DIR:
            print(f"[skip] {zpath.name}")
            continue
        target = out / "videos" / ZIP_TO_DIR[prefix]
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            with zipfile.ZipFile(zpath) as z:
                z.extractall(tmp)
            n = 0
            for root, _, files in os.walk(tmp):
                name = os.path.basename(root)
                for f in files:
                    if not f.lower().endswith(".mp4"):
                        continue
                    if re.fullmatch(r"sample_\d+", name) and f == "video.mp4":   # .../sample_N/video.mp4
                        dst = target / name / "video.mp4"
                    elif re.fullmatch(r"sample_\d+\.mp4", f):        # .../sample_N.mp4
                        dst = target / f[:-4] / "video.mp4"
                    else:
                        continue
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(os.path.join(root, f), dst)
                    n += 1
        print(f"[unzip] {zpath.name} -> videos/{ZIP_TO_DIR[prefix]} ({n} videos)")


def parse_options(raw: str):
    try:
        return ast.literal_eval(raw)
    except Exception:
        return re.findall(r"'([^']*)'", raw)


def sample_and_subdir(question_id: str, has_sub: bool):
    prefix, rest = question_id.split("_sample_")
    return f"sample_{rest.split('_')[0]}", (prefix.replace(" ", "_") if has_sub else None)


def convert(raw: Path, out: Path) -> None:
    ann = raw / "StreamingBench"
    video_base = (out / "videos").resolve()
    mcq, all_rows = [], []
    for cat, (base_dir, has_sub) in CATEGORY_META.items():
        with open(ann / f"{cat}.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                qid = row.get("question_id", "").strip()
                if not qid:
                    continue
                sample_id, sub = sample_and_subdir(qid, has_sub)
                vp = (video_base / base_dir / sub / sample_id / "video.mp4") if sub else (video_base / base_dir / sample_id / "video.mp4")
                if cat == "Proactive_Output":
                    rec = {
                        "question_id": qid, "category": cat, "task_type": row.get("task_type", "").strip(),
                        "question": row.get("question", "").strip(), "time_stamp": row.get("time_stamp", "").strip(),
                        "ground_truth_time_stamp": row.get("ground_truth_time_stamp", "").strip(),
                        "ground_truth_output": row.get("ground_truth_output", "").strip(),
                        "temporal_clue_type": row.get("temporal_clue_type", "").strip(),
                        "frames_required": row.get("frames_required", "").strip(),
                        "video_path": str(vp), "sample_id": sample_id, "subcategory": sub,
                    }
                else:
                    options = parse_options(row.get("options", "[]"))
                    if not (options and re.match(r"^[A-E]\.\s", options[0])):
                        options = [f"{LETTERS[i]}. {o}" for i, o in enumerate(options)]
                    rec = {
                        "question_id": qid, "category": cat, "task_type": row.get("task_type", "").strip(),
                        "question": row.get("question", "").strip(), "time_stamp": row.get("time_stamp", "").strip(),
                        "answer": row.get("answer", "").strip().upper(), "options": options,
                        "frames_required": row.get("frames_required", "").strip(),
                        "temporal_clue_type": row.get("temporal_clue_type", "").strip(),
                        "video_path": str(vp), "sample_id": sample_id, "subcategory": sub,
                    }
                    mcq.append(rec)
                all_rows.append(rec)
    with open(out / "streaming_bench_mcq.jsonl", "w", encoding="utf-8") as f:
        for r in mcq:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "streaming_bench_all.jsonl", "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.copy(ann / "Proactive_Output.csv", out / "Proactive_Output.csv")
    missing = [r["video_path"] for r in all_rows if not os.path.exists(r["video_path"])]
    print(f"[done] {len(mcq)} MCQ / {len(all_rows)} total questions;", dict(Counter(r["category"] for r in all_rows)))
    if missing:
        print(f"[warn] {len(missing)} questions point to missing videos, e.g. {missing[:2]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--skip-unzip", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.skip_unzip:
        unpack_videos(args.raw, args.out)
    convert(args.raw, args.out)


if __name__ == "__main__":
    main()
