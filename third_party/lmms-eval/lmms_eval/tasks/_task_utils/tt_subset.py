"""Optional evaluation subsets for TimeTraveler.

Set ``TT_SUBSET=/path/subset.json`` with ``{"<task name>": [row indices]}`` to
evaluate only those rows of a task. Every row is tagged with ``global_doc_id``
(its index in the full task) before selection, so question ids and evidence
lookups are unaffected by subsetting.
"""

import json
import os


def tag_and_select(dataset, task_name: str, shard: bool = False):
    """Tag rows with ``global_doc_id``, then apply ``TT_SUBSET`` and (optionally)
    a contiguous ``TT_SHARD_IDX``/``TT_SHARD_TOTAL`` split for multi-GPU runs."""
    if "global_doc_id" not in dataset.column_names:
        dataset = dataset.map(lambda ex, idx: {"global_doc_id": idx}, with_indices=True)
    path = os.environ.get("TT_SUBSET", "").strip()
    if path:
        with open(path) as f:
            subset = json.load(f)
        if task_name in subset:
            keep = set(int(i) for i in subset[task_name])
            dataset = dataset.select([i for i, g in enumerate(dataset["global_doc_id"]) if g in keep])
    if shard:
        idx = int(os.environ.get("TT_SHARD_IDX", "0"))
        total = int(os.environ.get("TT_SHARD_TOTAL", "1"))
        if total > 1:
            n = len(dataset)
            per = (n + total - 1) // total
            dataset = dataset.select(range(min(idx * per, n), min((idx + 1) * per, n)))
    return dataset
