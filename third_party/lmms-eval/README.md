# lmms-eval (trimmed) for TimeTraveler

This directory is derived from [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) at commit
`2c08ee554d8194f6409e2ccd248bd1bbde2a76eb` (MIT license, see `LICENSE`). Only what is needed to reproduce the
TimeTraveler results is kept.

Changes with respect to upstream:

* **Models**: only the vLLM backends are registered. `models/chat/vllm_generate.py` builds per-request vLLM inputs
  (frames observed up to the question time; GPU video decoding with `torchcodec`, chunked resizing and a per-video
  frame cache) and prepends the TimeTraveler evidence (`timetraveler.memory`) to the question. InternVL3.5 is
  supported through transformers' `InternVLProcessor`. `models/simple/vllm.py` exposes the vLLM `seed`.
* **Tasks**: only `ovobench` and `streaming_bench`.
  * OVO-Bench Forward Active Responding uses `generate_until_multi_round` with chat messages
    (`api/task.py`); per-round responses are packed into one string and scored with the official scorer.
  * StreamingBench multiple-choice (`streaming_bench_sharded_strided`) and Proactive Output evaluated at the
    ground-truth moment (`streaming_bench_proactive_gt`).
  * `TT_SUBSET` / `TT_SHARD_IDX` / `TT_SHARD_TOTAL` select subsets and shards (`tasks/_task_utils/tt_subset.py`).
* Data paths in task YAMLs may use environment variables (`$TT_DATA`).
