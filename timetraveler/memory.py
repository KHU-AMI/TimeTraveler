"""Time Dictionary and query-time evidence acquisition.

The Time Dictionary stores one structured caption per sampled frame (1 fps),
indexed by timestamp. At question time the planned temporal strategy decides
how evidence is read from it:

* ``past``    -> online probabilistic lookback over causal entries
* ``current`` -> the caption record at the query time
* ``future``  -> handled by the observe-or-respond gate (``timetraveler.gate``);
                 when the answer model is invoked it reads the caption record at
                 the decision time, i.e. the same access path as ``current``.

Dictionary file format (``dictionary.json``)::

    {
      "<video_key>": {
        "frames": [
          {"frame_idx": 0, "timestamp_s": 0.0, "caption": "Scene: ...",
           "fields": {"Scene": "...", ...}, "error": null},
          ...
        ]
      },
      ...
    }

Ranking file format (``rankings.jsonl``, one line per query / query round)::

    {"key": "<query key>", "video_key": "...",
     "ranked_caption_indices": [...], "ranked_scores": [...]}

``ranked_caption_indices`` index into ``frames`` of the video entry and are
sorted by cosine similarity between the query embedding and the caption
embeddings (``timetraveler.index``). The similarity ranking is query-time
independent; causality is enforced here, at selection time.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

PAST = "past"
CURRENT = "current"
FUTURE = "future"
STRATEGIES = (PAST, CURRENT, FUTURE)


# --------------------------------------------------------------------------- #
#  Lookback hyper-parameters                                                  #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LookbackConfig:
    """Hyper-parameters of the online probabilistic lookback (Sec. 3.2).

    pool_size     N       : candidate pool (top-N by similarity among causal entries)
    recency_scale tau_r   : recency time constant in seconds
    temperature   T_past  : softmax temperature
    mass          t_p     : cumulative probability mass of the selected prefix
    max_evidence          : at most this many selected entries are serialized
    horizon               : retrieval keys older than this many seconds are not
                            searched (finite key queue of ~600 s, Sec. 3.1).
                            ``None`` disables the horizon.
    """

    pool_size: int = 32
    recency_scale: float = 150.0
    temperature: float = 0.02
    mass: float = 0.70
    max_evidence: int = 16
    horizon: Optional[float] = 600.0


# --------------------------------------------------------------------------- #
#  Time Dictionary                                                            #
# --------------------------------------------------------------------------- #


def _valid(frame: Dict[str, Any]) -> bool:
    return frame.get("error") is None and bool((frame.get("caption") or "").strip())


class TimeDictionary:
    """Read-only view over a dictionary JSON file (or an in-memory dict)."""

    def __init__(self, source: "str | Dict[str, Any]"):
        if isinstance(source, str):
            with open(source, "r", encoding="utf-8") as f:
                self._db: Dict[str, Any] = json.load(f)
        else:
            self._db = source

    def __contains__(self, video_key: str) -> bool:
        return video_key in self._db

    def keys(self) -> Iterable[str]:
        return self._db.keys()

    def frames(self, video_key: str) -> List[Dict[str, Any]]:
        rec = self._db.get(video_key)
        return list(rec.get("frames", [])) if rec else []

    def entries_until(self, video_key: str, t: Optional[float]) -> List[Dict[str, Any]]:
        """Causal dictionary entries D_{i_q} (timestamp <= t)."""
        out = []
        for i, fr in enumerate(self.frames(video_key)):
            if not _valid(fr):
                continue
            ts = float(fr.get("timestamp_s", 0.0))
            if t is not None and ts > t:
                continue
            out.append({
                "caption_idx": i,
                "frame_idx": int(fr.get("frame_idx", 0)),
                "timestamp_s": ts,
                "caption": (fr.get("caption") or "").strip(),
            })
        return out

    def current(self, video_key: str, t: Optional[float]) -> Optional[Dict[str, Any]]:
        """Caption record at the query time: the latest entry with timestamp <= t."""
        entries = self.entries_until(video_key, t)
        return entries[-1] if entries else None


# --------------------------------------------------------------------------- #
#  Past strategy: online probabilistic lookback                               #
# --------------------------------------------------------------------------- #


def lookback(
    dictionary: TimeDictionary,
    video_key: str,
    ranked_indices: Sequence[int],
    ranked_scores: Sequence[float],
    query_time: Optional[float],
    cfg: LookbackConfig,
) -> List[Dict[str, Any]]:
    """Select past evidence for a query asked at ``query_time``.

    Steps (Eqs. 2-5):
      1. causal filter: keep entries with timestamp <= query time
         (and, if ``cfg.horizon`` is set, within the retrieval horizon);
      2. candidate pool: top-``pool_size`` entries by similarity u_i;
      3. recency weighting: s_i = u_i * exp(-(t_q - t_i) / tau_r);
      4. p_i = softmax(s_i / T_past) over the pool;
      5. keep the smallest prefix (sorted by p_i) whose cumulative mass >= t_p.

    Returns the selected entries sorted by time, at most ``cfg.max_evidence``.
    """
    frames = dictionary.frames(video_key)
    if not frames:
        return []

    # Resolve the similarity ranking to dictionary entries. ``rank`` is the
    # position in the full ranking (it keeps counting over skipped entries).
    items: List[Dict[str, Any]] = []
    for rank, idx in enumerate(ranked_indices):
        if idx < 0 or idx >= len(frames):
            continue
        fr = frames[idx]
        if not _valid(fr):
            continue
        items.append({
            "caption_idx": int(idx),
            "frame_idx": int(fr.get("frame_idx", 0)),
            "timestamp_s": float(fr.get("timestamp_s", 0.0)),
            "caption": (fr.get("caption") or "").strip(),
            "score": float(ranked_scores[rank]) if rank < len(ranked_scores) else 0.0,
            "rank": rank,
        })
    if not items:
        return []
    items.sort(key=lambda x: (x["timestamp_s"], x["frame_idx"]))

    # 1. causal filter (+ optional finite retrieval horizon)
    if query_time is not None:
        items = [x for x in items if x["timestamp_s"] <= query_time]
        if cfg.horizon is not None:
            items = [x for x in items if query_time - x["timestamp_s"] <= cfg.horizon]
    if not items:
        return []

    # 2. candidate pool C_N(q)
    items = sorted(items, key=lambda x: x["rank"])[: cfg.pool_size]

    # 3. recency-aware score
    scores = []
    for it in items:
        s = it["score"]
        if query_time is not None and cfg.recency_scale and cfg.recency_scale > 0:
            dt = max(0.0, float(query_time) - it["timestamp_s"])
            s = s * math.exp(-dt / cfg.recency_scale)
        scores.append(s)

    # 4.-5. softmax + cumulative-mass prefix
    m = max(scores)
    exps = [math.exp((s - m) / cfg.temperature) for s in scores]
    z = sum(exps) or 1.0
    probs = [e / z for e in exps]
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    keep, cum = set(), 0.0
    for j in order:
        keep.add(j)
        cum += probs[j]
        if cum >= cfg.mass:
            break
    items = [items[j] for j in range(len(items)) if j in keep]
    scores = [scores[j] for j in range(len(scores)) if j in keep]

    # serialize at most ``max_evidence`` entries, highest score first, then by time
    order = sorted(range(len(items)), key=lambda i: -scores[i])
    selected = [dict(items[j], weighted_score=scores[j]) for j in order][: cfg.max_evidence]
    selected.sort(key=lambda x: (x["timestamp_s"], x["frame_idx"]))
    return selected


# --------------------------------------------------------------------------- #
#  Similarity rankings                                                        #
# --------------------------------------------------------------------------- #


class RankingStore:
    """Precomputed similarity rankings, keyed by query key."""

    def __init__(self, path: Optional[str] = None):
        self._by_key: Dict[str, Dict[str, Any]] = {}
        if path:
            self.load(path)

    def load(self, path: str) -> int:
        n = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                self._by_key[str(rec["key"])] = rec
                n += 1
        return n

    def add(self, key: str, video_key: str, indices: Sequence[int], scores: Sequence[float]) -> None:
        self._by_key[str(key)] = {
            "key": str(key), "video_key": video_key,
            "ranked_caption_indices": list(indices), "ranked_scores": list(scores),
        }

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        return self._by_key.get(str(key))

    def __len__(self) -> int:
        return len(self._by_key)


# --------------------------------------------------------------------------- #
#  Evidence assembly                                                          #
# --------------------------------------------------------------------------- #


@dataclass
class Evidence:
    strategy: str
    items: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(f"{float(x['timestamp_s']):.2f}s: {x['caption']}" for x in self.items)

    def header(self) -> str:
        if self.strategy == PAST:
            return "Retrieved relevant frame captions (sorted by time):\n"
        return f"Recent frame captions (last {len(self.items)} frames, sorted by time):\n"

    def to_prompt(self, note: Optional[str] = None) -> str:
        """Evidence block placed in front of the question text."""
        if not self.items:
            return ""
        block = f"{self.header()}{self.text}\n\n"
        if note:
            block += f"{note}\n\n"
        return block


def load_plans(path: Optional[str]) -> Dict[str, str]:
    """Planner output: {question_id: past|current|future}."""
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    plans = data.get("plans", data)
    return {str(k): str(v).lower() for k, v in plans.items()}


class TemporalMemory:
    """Time Dictionary + rankings + plans -> evidence for one query."""

    def __init__(
        self,
        dictionary_path: str,
        rankings_path: Optional[str] = None,
        plans_path: Optional[str] = None,
        lookback_cfg: Optional[LookbackConfig] = None,
        query_encoder=None,
    ):
        self.dictionary = TimeDictionary(dictionary_path)
        self.rankings = RankingStore(rankings_path) if rankings_path else RankingStore()
        self.plans = load_plans(plans_path)
        self.cfg = lookback_cfg or LookbackConfig()
        # Optional live encoder (timetraveler.index.CaptionIndex) for queries
        # that are not in the precomputed ranking file (e.g. a live stream).
        self.query_encoder = query_encoder

    def strategy(self, question_id: str) -> str:
        s = self.plans.get(str(question_id), CURRENT)
        return s if s in STRATEGIES else CURRENT

    def retrieve(
        self,
        video_key: str,
        question_id: str,
        query_time: Optional[float],
        ranking_key: Optional[str] = None,
        query_text: Optional[str] = None,
        strategy: Optional[str] = None,
    ) -> Optional[Evidence]:
        strategy = strategy or self.strategy(question_id)
        if strategy == PAST:
            rec = self.rankings.get(ranking_key or question_id)
            if rec is None:
                if video_key not in self.dictionary:
                    return None
                if self.query_encoder is None or not query_text:
                    raise KeyError(f"no precomputed ranking for query {ranking_key or question_id!r}")
                idx, scores = self.query_encoder.rank(self.dictionary, video_key, query_text)
                rec = {"video_key": video_key, "ranked_caption_indices": idx, "ranked_scores": scores}
            # A ranking record names the dictionary entry it was computed on.
            past_key = rec.get("video_key") or video_key
            if past_key not in self.dictionary:
                return None
            items = lookback(
                self.dictionary, past_key,
                rec["ranked_caption_indices"], rec["ranked_scores"],
                query_time, self.cfg,
            )
            return Evidence(PAST, items) if items else None
        # current / future: caption record at the decision time
        cur = self.dictionary.current(video_key, query_time)
        return Evidence(strategy, [cur]) if cur else None
