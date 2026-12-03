"""Small helpers shared by the offline pipeline."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple


def parse_timestamp(ts: Any) -> float:
    """'HH:MM:SS' / 'MM:SS' / 'SS' -> seconds (0.0 if unparsable)."""
    if ts is None or ts == "":
        return 0.0
    parts = str(ts).split(":")
    try:
        parts = [int(p) for p in parts]
    except ValueError:
        return 0.0
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 1:
        return float(parts[0])
    return 0.0


def parse_shard(spec: Optional[str]) -> Tuple[int, int]:
    """'i/N' -> (i, N); None -> (0, 1)."""
    if not spec:
        return 0, 1
    i, n = spec.split("/")
    i, n = int(i), int(n)
    if not (0 <= i < n):
        raise ValueError(f"invalid shard {spec!r}")
    return i, n


def load_dictionary(path_or_obj) -> Dict[str, Any]:
    """Raw dictionary dict ({key: {"frames": [...]}}) from a path or TimeDictionary."""
    if isinstance(path_or_obj, dict):
        return path_or_obj
    if hasattr(path_or_obj, "_db"):
        return path_or_obj._db
    with open(path_or_obj, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
