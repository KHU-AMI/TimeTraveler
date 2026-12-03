"""Retrieval handles for the Time Dictionary.

Each caption is encoded once with a frozen text encoder (Qwen3-Embedding-0.6B,
last-token pooling, L2-normalised). A query is encoded with the retrieval
instruction and dictionary entries are ranked by cosine similarity. The
ranking only orders candidates; causal filtering, the candidate pool and the
adaptive cut-off are applied at question time (``timetraveler.memory.lookback``).

``CaptionIndex`` is used live or offline to precompute
``rankings.jsonl`` for a benchmark::

    python -m timetraveler.index --benchmark ovobench \\
        --dictionary assets/ovobench/dictionary.json --output assets/ovobench/rankings.jsonl
    python -m timetraveler.index --benchmark streamingbench \\
        --questions data/streamingbench/streaming_bench_all.jsonl \\
        --dictionary assets/streamingbench/dictionary.json --output assets/streamingbench/rankings.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QUERY_INSTRUCTION = (
    "Given a multiple-choice question about a streaming video and its 4 options, "
    "retrieve caption frames that contain the visual evidence needed to determine which option is correct."
)

# Encoder settings with which the released rankings were computed. Use the same
# preset to regenerate them exactly; any of them is fine for new data.
PRESETS = {
    "ovobench": {"dtype": "bf16", "max_length": 1024, "batch_size": 256},
    "streamingbench": {"dtype": "fp32", "max_length": 8192, "batch_size": 64},
}


def query_prompt(question: str) -> str:
    return f"Instruct: {QUERY_INSTRUCTION}\nQuery:{question}"


class TextEncoder:
    """Qwen3-Embedding encoder (left padding, last-token pooling, L2 norm)."""

    def __init__(self, model: str = EMBEDDING_MODEL, device: Optional[str] = None,
                 max_length: int = 1024, batch_size: int = 256, dtype: str = "bf16"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.batch_size = batch_size
        torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        self.tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left")
        self.model = AutoModel.from_pretrained(model, torch_dtype=torch_dtype).eval().to(self.device)

    def encode(self, texts: Sequence[str]):
        torch = self.torch
        import torch.nn.functional as F

        if not texts:
            return torch.empty((0, 1024), dtype=torch.float32)
        outs = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = self.tokenizer(list(texts[i: i + self.batch_size]), padding=True, truncation=True,
                                       max_length=self.max_length, return_tensors="pt")
                batch = {k: v.to(self.device) for k, v in batch.items()}
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"]
                if bool((mask[:, -1].sum() == mask.shape[0]).item()):  # left padding
                    emb = hidden[:, -1]
                else:
                    lengths = mask.sum(dim=1) - 1
                    emb = hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]
                emb = F.normalize(emb, p=2, dim=1)
                outs.append(emb.detach().float().cpu())
        return torch.cat(outs, dim=0)


def _valid(frame: Dict[str, Any]) -> bool:
    return bool((frame.get("caption") or "").strip()) and frame.get("error") is None


class CaptionIndex:
    """Ranks dictionary entries of a video by similarity to a query."""

    def __init__(self, encoder: Optional[TextEncoder] = None, **encoder_kwargs):
        self.encoder = encoder or TextEncoder(**encoder_kwargs)
        self._cache: Dict[str, Tuple[List[int], Any]] = {}

    def _video(self, frames: List[Dict[str, Any]], video_key: str):
        if video_key not in self._cache:
            idx = [i for i, fr in enumerate(frames) if _valid(fr)]
            self._cache[video_key] = (idx, self.encoder.encode([frames[i]["caption"] for i in idx]))
        return self._cache[video_key]

    def forget(self, video_key: str) -> None:
        """Drop cached embeddings (e.g. after the dictionary of a live stream grew)."""
        self._cache.pop(video_key, None)

    def rank(self, dictionary, video_key: str, query_text: str,
             query_time: Optional[float] = None) -> Tuple[List[int], List[float]]:
        """Return (dictionary frame indices, cosine scores rounded to 4 decimals),
        best first. With ``query_time`` only entries with timestamp <= query_time
        are ranked."""
        frames = dictionary.frames(video_key) if hasattr(dictionary, "frames") else dictionary[video_key]["frames"]
        if not frames:
            return [], []
        idx, embs = self._video(frames, video_key)
        if query_time:
            keep = [j for j, i in enumerate(idx)
                    if float(frames[i].get("timestamp_s") or frames[i].get("frame_idx") or 0) <= query_time]
        else:
            keep = list(range(len(idx)))
        if not keep:
            return [], []
        q = self.encoder.encode([query_prompt(query_text)])
        scores = (q @ embs[keep].T).squeeze(0)
        order = self.encoder.torch.argsort(scores, descending=True).tolist()
        return [int(idx[keep[o]]) for o in order], [round(float(scores[o]), 4) for o in order]


# --------------------------------------------------------------------------- #
#  CLI: precompute rankings for a benchmark                                    #
# --------------------------------------------------------------------------- #


def benchmark_queries(benchmark: str, dictionary: Dict[str, Any], questions: Optional[str] = None,
                      ovo_data_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieval queries with their ranking keys. OVO-Bench queries are ranked over
    entries up to the query time; StreamingBench queries over the whole video."""
    if benchmark == "ovobench":
        from timetraveler.benchmarks import ovobench
        return list(ovobench.iter_retrieval_queries(ovobench.load_splits(ovo_data_dir), dictionary.keys()))
    from timetraveler.benchmarks import streamingbench
    return list(streamingbench.iter_retrieval_queries(streamingbench.load_questions(questions)))


def main(argv=None) -> None:
    from timetraveler.benchmarks.common import load_dictionary, parse_shard
    from timetraveler.memory import TimeDictionary

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", choices=["ovobench", "streamingbench"], required=True)
    ap.add_argument("--dictionary", required=True)
    ap.add_argument("--questions", help="[streamingbench] streaming_bench_all.jsonl")
    ap.add_argument("--ovo-data-dir", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--keys", default=None, help="optional file with one ranking key per line (subset)")
    ap.add_argument("--shard", default=None, help="i/N")
    ap.add_argument("--model", default=EMBEDDING_MODEL)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-length", type=int, default=None)
    args = ap.parse_args(argv)
    preset = PRESETS[args.benchmark]
    dtype = args.dtype or preset["dtype"]
    batch_size = args.batch_size or preset["batch_size"]
    max_length = args.max_length or preset["max_length"]

    raw = load_dictionary(args.dictionary)
    dictionary = TimeDictionary(raw)
    queries = benchmark_queries(args.benchmark, raw, args.questions, args.ovo_data_dir)
    if args.keys:
        wanted = {l.strip() for l in open(args.keys) if l.strip()}
        queries = [q for q in queries if q["key"] in wanted]
    si, sn = parse_shard(args.shard)
    queries = queries[si::sn]
    index = CaptionIndex(model=args.model, dtype=dtype, batch_size=batch_size, max_length=max_length)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    n = 0
    with open(args.output, "w", encoding="utf-8") as f:
        for q in queries:
            if q["video_key"] not in dictionary:
                continue
            idx, scores = index.rank(dictionary, q["video_key"], q["question"], q["end_time"])
            if not idx:
                continue
            f.write(json.dumps({"key": q["key"], "video_key": q["video_key"],
                                "ranked_caption_indices": idx, "ranked_scores": scores}) + "\n")
            n += 1
    print(f"wrote {n} rankings -> {args.output}")


if __name__ == "__main__":
    main()
