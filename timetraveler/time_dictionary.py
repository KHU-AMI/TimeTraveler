"""Build the Time Dictionary: one structured caption per sampled frame (1 fps).

Captioning (``caption``) writes one JSONL file per video: a meta line, one
line per frame (frame_idx, timestamp_s, caption, ...) and a summary line.
``merge`` turns a directory of these files into the ``dictionary.json`` read by
``timetraveler.memory.TimeDictionary``.

Examples::

    # arbitrary videos (dictionary key = file stem)
    python -m timetraveler.time_dictionary caption --videos my_video.mp4 --out-dir captions/my_video
    # OVO-Bench (representative clips) / StreamingBench, 4 GPUs
    CUDA_VISIBLE_DEVICES=0 python -m timetraveler.time_dictionary caption \\
        --benchmark ovobench --video-dir data/ovobench/chunked_videos --out-dir captions/ovobench --shard 0/4
    CUDA_VISIBLE_DEVICES=0 python -m timetraveler.time_dictionary caption \\
        --benchmark streamingbench --questions data/streamingbench/streaming_bench_all.jsonl \\
        --out-dir captions/streamingbench --shard 0/4
    python -m timetraveler.time_dictionary merge --captions-dir captions/ovobench --output assets/ovobench/dictionary.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from timetraveler.prompts import CAPTION_PROMPT

CAPTIONER_MODEL = "Qwen/Qwen3-VL-2B-Instruct-FP8"

# Decoding configuration of the dictionary captioner (Appendix B.1).
SAMPLING = dict(temperature=0.0, top_k=-1, top_p=0.8, repetition_penalty=1.0,
                presence_penalty=1.5, max_tokens=400)
TARGET_FPS = 1.0
FRAME_BATCH_SIZE = 64


# --------------------------------------------------------------------------- #
#  Frame sampling                                                             #
# --------------------------------------------------------------------------- #


def frame_indices(num_frames: int, src_fps: float, target_fps: float = TARGET_FPS,
                  max_frames: int = 0) -> List[int]:
    """Every round(src_fps / target_fps)-th frame, starting at frame 0."""
    if src_fps <= 0:
        raise ValueError("video fps is unknown")
    stride = max(1, int(round(src_fps / target_fps)))
    idx = list(range(0, num_frames, stride))
    return idx[:max_frames] if max_frames > 0 else idx


# --------------------------------------------------------------------------- #
#  Captioner                                                                  #
# --------------------------------------------------------------------------- #


class Captioner:
    """Frozen VLM that writes one structured caption per frame (vLLM, in-process)."""

    def __init__(self, model: str = CAPTIONER_MODEL, gpu_memory_utilization: float = 0.85,
                 seed: int = 0, tensor_parallel_size: int = 1, max_model_len: int = 0,
                 prompt: str = CAPTION_PROMPT):
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        self.model = model
        self.prompt = prompt
        self.processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
        kwargs = {"max_model_len": int(max_model_len)} if max_model_len > 0 else {}
        self.llm = LLM(model=model, trust_remote_code=True, gpu_memory_utilization=gpu_memory_utilization,
                       tensor_parallel_size=tensor_parallel_size, seed=seed, **kwargs)
        self.sampling = SamplingParams(stop_token_ids=[], **SAMPLING)
        self._warm = False

    def _input(self, image) -> Dict[str, Any]:
        from qwen_vl_utils import process_vision_info

        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": self.prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages, image_patch_size=self.processor.image_processor.patch_size,
            return_video_kwargs=True, return_video_metadata=True)
        mm: Dict[str, Any] = {}
        if image_inputs is not None:
            mm["image"] = image_inputs
        if video_inputs is not None:
            mm["video"] = video_inputs
        return {"prompt": text, "multi_modal_data": mm, "mm_processor_kwargs": video_kwargs or {}}

    def caption_images(self, images: Sequence) -> List[str]:
        """Caption a list of PIL images (one generate call)."""
        outs = self.llm.generate([self._input(im) for im in images], sampling_params=self.sampling, use_tqdm=False)
        return [str(o.outputs[0].text).strip() for o in outs]

    def caption_video(self, video_path: str, output_path: str, key: Optional[str] = None,
                      max_frames: int = 0, frame_batch_size: int = FRAME_BATCH_SIZE,
                      warmup: int = 1) -> None:
        """Caption a video at 1 fps and write the per-frame JSONL."""
        from decord import VideoReader, cpu
        from PIL import Image

        t0 = time.perf_counter()
        vr = VideoReader(video_path, ctx=cpu(0))
        num_frames = len(vr)
        fps = float(vr.get_avg_fps() or 0.0)
        indices = frame_indices(num_frames, fps, TARGET_FPS, max_frames)
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        # One warm-up generation for the first processed video (not recorded).
        if warmup and not self._warm and indices:
            self.caption_images([Image.fromarray(vr[int(indices[0])].asnumpy()).convert("RGB")])
            self._warm = True

        infer_ms: List[float] = []
        with open(output_path, "w", encoding="utf-8") as f:
            meta = {"type": "meta", "key": key or Path(video_path).stem, "video": os.path.abspath(video_path),
                    "model_id": self.model, "prompt": self.prompt, "num_frames": num_frames, "fps": fps,
                    "target_fps": TARGET_FPS, "selected_frames": len(indices),
                    "frame_batch_size": frame_batch_size, **SAMPLING}
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
            for b0 in range(0, len(indices), frame_batch_size):
                batch = indices[b0: b0 + frame_batch_size]
                frames = vr.get_batch(batch).asnumpy()
                images = [Image.fromarray(frames[i]).convert("RGB") for i in range(len(batch))]
                t1 = time.perf_counter()
                caps = self.caption_images(images)
                per_frame = (time.perf_counter() - t1) * 1000.0 / max(1, len(batch))
                infer_ms.append(per_frame)
                for idx, cap in zip(batch, caps):
                    rec = {"type": "frame", "frame_idx": int(idx),
                           "timestamp_s": float(idx) / fps if fps > 0 else float(idx),
                           "caption": cap, "infer_ms": per_frame, "error": None}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            f.write(json.dumps({"type": "summary", "frames": len(indices),
                                "wall_s_total": time.perf_counter() - t0,
                                "infer_ms_mean": statistics.mean(infer_ms) if infer_ms else None},
                               ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
#  Merge                                                                      #
# --------------------------------------------------------------------------- #

# "Details" is stored under the field name "Scene Context" in the dictionary.
_STORED_FIELDS = ["Scene", "Objects", "People", "Actions", "Text", "Spatial", "Atmosphere", "Scene Context"]
_ALIASES = {"Details": "Scene Context", "Detail": "Scene Context", "Count": None}
_FIELD_RE = re.compile(r"^[-*\s]*(" + "|".join(list(_STORED_FIELDS) + list(_ALIASES)) + r")\s*:\s*(.*)$",
                       re.IGNORECASE)


def parse_caption_fields(caption: str) -> Dict[str, str]:
    """Split a structured caption into its fields (missing fields -> "N/A")."""
    fields = {f: "N/A" for f in _STORED_FIELDS}
    current = None
    for line in caption.splitlines():
        m = _FIELD_RE.match(line.strip())
        if m:
            raw = m.group(1)
            name = _ALIASES[raw] if raw in _ALIASES else next(
                (f for f in _STORED_FIELDS if f.lower() == raw.lower()), None)
            if name is not None and name in fields:
                current = name
                value = m.group(2).strip().strip("[]")
                fields[name] = value if value else "N/A"
        elif current and line.strip():
            fields[current] = (fields[current] + " " + line.strip()).strip()
    return fields


def _read_caption_file(path: Path) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    key, frames = None, []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("type") == "meta":
                key = rec.get("key") or (Path(rec["video"]).stem if rec.get("video") else None)
            elif rec.get("type") == "frame":
                caption = (rec.get("caption") or "").strip()
                error = rec.get("error")
                frames.append({
                    "frame_idx": int(rec.get("frame_idx", 0)),
                    "timestamp_s": float(rec.get("timestamp_s", 0.0)),
                    "caption": caption,
                    "fields": parse_caption_fields(caption) if (caption and not error)
                    else {f: "N/A" for f in _STORED_FIELDS},
                    "error": error,
                })
    return key, frames


def merge(captions_dir: str, output: str) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for path in sorted(Path(captions_dir).rglob("*.jsonl")):
        key, frames = _read_caption_file(path)
        if not key or not frames:
            continue
        if key not in merged or len(frames) > len(merged[key]["frames"]):
            merged[key] = {"frames": frames}
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False)
    print(f"merged {len(merged)} videos -> {output}")
    return merged


# --------------------------------------------------------------------------- #
#  CLI                                                                        #
# --------------------------------------------------------------------------- #


def _jobs(args) -> List[Tuple[str, str]]:
    """(video_path, dictionary key) pairs to caption."""
    if args.videos:
        return [(v, Path(v).stem) for v in args.videos]
    if args.benchmark == "ovobench":
        from timetraveler.benchmarks import ovobench
        rows = ovobench.all_rows(ovobench.load_splits(args.ovo_data_dir))
        names = ovobench.caption_targets(rows, args.video_dir)
        return [(os.path.join(args.video_dir, f"{n}.mp4"), n) for n in names]
    if args.benchmark == "streamingbench":
        from timetraveler.benchmarks import streamingbench
        jobs, seen = [], set()
        for doc in streamingbench.load_questions(args.questions):
            key = streamingbench.video_key(doc)
            if key not in seen:
                seen.add(key)
                jobs.append((doc["video_path"], key))
        return jobs
    raise SystemExit("give --videos or --benchmark")


def main(argv=None) -> None:
    from timetraveler.benchmarks.common import parse_shard

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("caption", help="caption videos at 1 fps")
    c.add_argument("--videos", nargs="*", help="video files (dictionary key = file stem)")
    c.add_argument("--benchmark", choices=["ovobench", "streamingbench"])
    c.add_argument("--video-dir", help="[ovobench] chunked_videos directory")
    c.add_argument("--ovo-data-dir", default=None, help="[ovobench] annotation dir (default: lmms-eval task data)")
    c.add_argument("--questions", help="[streamingbench] streaming_bench_all.jsonl")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--shard", default=None, help="i/N: process every N-th video starting at i")
    c.add_argument("--model", default=CAPTIONER_MODEL)
    c.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    c.add_argument("--max-model-len", type=int, default=0)
    c.add_argument("--max-frames", type=int, default=0, help="debug: caption only the first N sampled frames")
    c.add_argument("--overwrite", action="store_true")
    m = sub.add_parser("merge", help="merge per-video caption files into dictionary.json")
    m.add_argument("--captions-dir", required=True)
    m.add_argument("--output", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "merge":
        merge(args.captions_dir, args.output)
        return

    jobs = _jobs(args)
    si, sn = parse_shard(args.shard)
    jobs = jobs[si::sn]
    todo = []
    for video, key in jobs:
        out = os.path.join(args.out_dir, f"{key}.jsonl")
        if not args.overwrite and os.path.exists(out) and os.path.getsize(out) > 0:
            continue
        todo.append((video, key, out))
    print(f"{len(jobs)} videos in shard, {len(todo)} to caption")
    if not todo:
        return
    cap = Captioner(args.model, gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=args.max_model_len)
    for i, (video, key, out) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {key}")
        try:
            cap.caption_video(video, out, key=key, max_frames=args.max_frames)
        except Exception as e:  # keep going; a partial file is overwritten next time
            print(f"  failed: {type(e).__name__}: {e}", file=sys.stderr)
            if os.path.exists(out):
                os.remove(out)


if __name__ == "__main__":
    main()
