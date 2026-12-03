import importlib
import gc
import re
import json
import logging
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from threading import Lock, Semaphore
from typing import List, Optional, Tuple

_logger = logging.getLogger(__name__)

from tqdm import tqdm
from transformers import AutoProcessor

from lmms_eval.api.instance import GenerationResult, Instance, TokenCounts
from lmms_eval.api.registry import register_model
from lmms_eval.imports import optional_import
from lmms_eval.models.chat.vllm import VLLM as VLLMChat
from lmms_eval.models.model_utils.gen_metrics import log_metrics
from lmms_eval.protocol import ChatMessages

LLM, _ = optional_import("vllm", "LLM")
SamplingParams, _ = optional_import("vllm", "SamplingParams")
fetch_video, _ = optional_import("qwen_vl_utils", "fetch_video")
process_vision_info, _ = optional_import("qwen_vl_utils", "process_vision_info")

WORKERS = int(os.getenv("WORKERS", "32"))


def _get_int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _release_cuda_cache_if_available() -> None:
    """Best-effort cleanup for CUDA decode/MM-preprocess peaks in eval loops."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _patch_qwen_torchcodec_reader() -> None:
    """Patch qwen_vl_utils torchcodec reader to allow cpu/cuda device selection via env.

    Environment variables:
    - TORCHCODEC_DEVICE: cpu | cuda | cuda:<idx>  (default: cpu)
    - TORCHCODEC_NUM_THREADS: number of ffmpeg decode threads (default: 8)
    - TORCHCODEC_CUDA_BACKEND: ffmpeg | beta  (default: beta)
    """
    try:
        vision_process = importlib.import_module("qwen_vl_utils.vision_process")
    except Exception:
        return

    if getattr(vision_process, "_lmms_torchcodec_device_patch", False):
        return

    if not hasattr(vision_process, "_read_video_torchcodec"):
        return

    def _read_video_torchcodec_with_device(ele):
        from torchcodec.decoders import VideoDecoder

        torchcodec_num_threads = int(os.environ.get("TORCHCODEC_NUM_THREADS", 8))
        torchcodec_device = os.environ.get("TORCHCODEC_DEVICE", "cpu").strip().lower()
        torchcodec_cuda_backend = os.environ.get("TORCHCODEC_CUDA_BACKEND", "beta").strip().lower()

        vision_process.logger.info(f"set TORCHCODEC_NUM_THREADS: {torchcodec_num_threads}")
        vision_process.logger.info(f"set TORCHCODEC_DEVICE: {torchcodec_device}")
        if torchcodec_device.startswith("cuda"):
            vision_process.logger.info(f"set TORCHCODEC_CUDA_BACKEND: {torchcodec_cuda_backend}")

        video_path = ele["video"]
        st = time.time()

        if torchcodec_device == "cpu":
            decoder = VideoDecoder(video_path, num_ffmpeg_threads=torchcodec_num_threads)
        elif torchcodec_device.startswith("cuda"):
            from torchcodec.decoders import set_cuda_backend

            if torchcodec_cuda_backend not in ("ffmpeg", "beta"):
                raise ValueError(
                    f"Invalid TORCHCODEC_CUDA_BACKEND={torchcodec_cuda_backend}. Use 'ffmpeg' or 'beta'."
                )
            try:
                with set_cuda_backend(torchcodec_cuda_backend):
                    decoder = VideoDecoder(
                        video_path,
                        num_ffmpeg_threads=torchcodec_num_threads,
                        device=torchcodec_device,
                    )
            except Exception as e:
                vision_process.logger.warning(
                    f"torchcodec cuda decode unavailable ({e}); fallback to torchcodec cpu."
                )
                decoder = VideoDecoder(video_path, num_ffmpeg_threads=torchcodec_num_threads)
                torchcodec_device = "cpu"
        else:
            raise ValueError(f"Invalid TORCHCODEC_DEVICE={torchcodec_device}. Use 'cpu', 'cuda', or 'cuda:<idx>'.")

        video_fps = decoder.metadata.average_fps
        total_frames = decoder.metadata.num_frames
        start_frame, end_frame, window_total_frames = vision_process.calculate_video_frame_range(
            ele,
            total_frames,
            video_fps,
        )
        # Stream-copied clips often report total_frames ahead of actual decodable frames.
        # Use min(end_frame, total_frames - 1) - 1 as a conservative safe upper bound.
        safe_end_frame = max(start_frame, min(end_frame, total_frames - 1) - 1)

        requested_indices = ele.get("frame_indices")
        if requested_indices is not None:
            idx = []
            for raw_idx in requested_indices:
                try:
                    frame_idx = int(raw_idx)
                except (TypeError, ValueError):
                    continue
                frame_idx = min(max(frame_idx, start_frame), safe_end_frame)
                idx.append(frame_idx)
            if not idx:
                raise ValueError(f"Empty valid frame_indices for video={video_path}")
            nframes = len(idx)
        else:
            nframes = vision_process.smart_nframes(ele, total_frames=window_total_frames, video_fps=video_fps)
            frame_sampling = os.environ.get("TORCHCODEC_FRAME_SAMPLING", "linspace").strip().lower()
            target_fps = ele.get("fps")
            if frame_sampling in ("fixed", "step", "fps") and target_fps is not None and target_fps > 0 and video_fps > 0:
                step = video_fps / target_fps
                idx = [min(int(round(start_frame + i * step)), safe_end_frame) for i in range(nframes)]
            else:
                idx = vision_process.torch.linspace(start_frame, end_frame, nframes).round().long().tolist()
                idx = [min(max(int(i), start_frame), safe_end_frame) for i in idx]
        sample_fps = nframes / max(window_total_frames, 1e-6) * video_fps
        try:
            video = decoder.get_frames_at(indices=idx).data
        except Exception as e:
            # metadata.num_frames can exceed actual decodable frames — binary search for true last frame
            vision_process.logger.warning(
                f"torchcodec get_frames_at failed ({e}); retrying with fully clamped indices."
            )
            lo, hi = 0, max(0, total_frames - 1)
            true_last = lo
            while lo <= hi:
                mid = (lo + hi) // 2
                try:
                    decoder.get_frames_at(indices=[mid])
                    true_last = mid
                    lo = mid + 1
                except Exception:
                    hi = mid - 1
            idx = [min(i, true_last) for i in idx]
            video = decoder.get_frames_at(indices=idx).data
        vision_process.logger.info(
            f"torchcodec: {video_path=}, total_frames={window_total_frames}, {video_fps=}, {nframes=}, "
            f"custom_frame_indices={requested_indices is not None}, {torchcodec_device=}, time={time.time() - st:.3f}s"
        )

        video_metadata = dict(
            fps=video_fps,
            frames_indices=idx,
            total_num_frames=window_total_frames,
            video_backend="torchcodec",
        )
        # Detach from decoder-owned buffers so NVDEC/CUDA resources can be freed
        # when the local `decoder` goes out of scope on function return.
        video = video.clone()
        del decoder
        return video, video_metadata, sample_fps

    vision_process._read_video_torchcodec = _read_video_torchcodec_with_device
    if hasattr(vision_process, "VIDEO_READER_BACKENDS"):
        vision_process.VIDEO_READER_BACKENDS["torchcodec"] = _read_video_torchcodec_with_device
    vision_process._lmms_torchcodec_device_patch = True


def _patch_qwen_fetch_video_for_chunked_resize() -> None:
    """Patch qwen_vl_utils.fetch_video for LRU video cache and chunked resize.

    Chunked resize reduces peak GPU memory when decoding with torchcodec.

    Environment variables:
    - TORCHCODEC_RESIZE_CHUNK: frame chunk size for resize (default 0 = disable chunked resize)
    - TORCHCODEC_POST_RESIZE_DEVICE: cpu | cuda[:idx] | same  (default: cpu when decode on cuda)
    - LMMS_VIDEO_CACHE_ENABLE: 0|1 (default 0)
    - LMMS_VIDEO_CACHE_MAX_ITEMS: LRU cache size in number of videos (default 1)
    - LMMS_VIDEO_CACHE_DEVICE: cpu | same | cuda[:idx]  (default: cpu)
    """
    global fetch_video

    try:
        vision_process = importlib.import_module("qwen_vl_utils.vision_process")
    except Exception:
        return

    if getattr(vision_process, "_lmms_chunked_resize_patch", False):
        fetch_video = vision_process.fetch_video
        return

    if not hasattr(vision_process, "fetch_video"):
        return

    original_fetch_video = vision_process.fetch_video
    video_cache: OrderedDict = OrderedDict()
    cache_lock = Lock()

    # Full-video cache: keyed WITHOUT video_end so the same decoded tensor is
    # reused across all questions on the same video (just sliced per request).
    # This avoids re-decoding the video for every StreamingBench question.
    full_video_cache: OrderedDict = OrderedDict()
    full_video_cache_lock = Lock()
    # Per-key single-flight locks for resized full-video decode.
    # Separate from torchcodec_decode_semaphore (which is acquired inside
    # _decode_and_resize_torchcodec) to avoid non-reentrant double-acquire.
    full_video_decode_locks: dict = {}
    full_video_decode_locks_guard = Lock()
    torchcodec_decode_workers = max(1, _get_int_env("TORCHCODEC_DECODE_WORKERS", 1))
    torchcodec_decode_semaphore = Semaphore(torchcodec_decode_workers)

    def _resolve_post_resize_device(default_device: str) -> str:
        requested = os.environ.get("TORCHCODEC_POST_RESIZE_DEVICE", "").strip().lower()
        if requested in ("", "auto"):
            decode_device = os.environ.get("TORCHCODEC_DEVICE", "cpu").strip().lower()
            return "cpu" if decode_device.startswith("cuda") else default_device
        if requested in ("same", "source", "keep"):
            return default_device
        return requested

    def _resolve_cache_device(default_device: str) -> str:
        requested = os.environ.get("LMMS_VIDEO_CACHE_DEVICE", "cpu").strip().lower()
        if requested in ("", "cpu"):
            return "cpu"
        if requested in ("same", "source", "keep", "auto"):
            return default_device
        return requested

    def _cache_enabled() -> bool:
        return os.environ.get("LMMS_VIDEO_CACHE_ENABLE", "0").strip().lower() in ("1", "true", "yes", "on")

    def _cache_key(ele, image_patch_size: int, target_device: str, chunk_size_eff: int):
        frame_indices = ele.get("frame_indices")
        return (
            ele.get("video"),
            ele.get("video_start"),
            ele.get("video_end"),
            ele.get("fps"),
            ele.get("nframes"),
            ele.get("min_frames"),
            ele.get("max_frames"),
            ele.get("min_pixels"),
            ele.get("max_pixels"),
            ele.get("total_pixels"),
            ele.get("resized_height"),
            ele.get("resized_width"),
            image_patch_size,
            chunk_size_eff,
            target_device,
            os.environ.get("TORCHCODEC_DEVICE", "cpu"),
            os.environ.get("TORCHCODEC_CUDA_BACKEND", "beta"),
            vision_process.MODEL_SEQ_LEN,
            tuple(int(i) for i in frame_indices) if frame_indices is not None else None,
        )

    def _full_video_cache_key(ele, image_patch_size: int, chunk_size_eff: int):
        """Cache key WITHOUT video_end/nframes — for full-video raw-frame cache."""
        return (
            ele.get("video"),
            ele.get("video_start"),
            ele.get("fps"),
            ele.get("min_frames"),
            ele.get("min_pixels"),
            ele.get("max_pixels"),
            ele.get("total_pixels"),
            ele.get("resized_height"),
            ele.get("resized_width"),
            image_patch_size,
            chunk_size_eff,
            os.environ.get("TORCHCODEC_DEVICE", "cpu"),
            os.environ.get("TORCHCODEC_CUDA_BACKEND", "beta"),
            vision_process.MODEL_SEQ_LEN,
        )

    def _resize_video_tensor(
        ele,
        video,
        image_patch_size: int,
        chunk_size_eff: int,
        target_device_override: Optional[str] = None,
    ):
        image_factor = image_patch_size * vision_process.SPATIAL_MERGE_SIZE
        video_frame_min_pixels = vision_process.VIDEO_MIN_TOKEN_NUM * image_factor * image_factor
        video_frame_max_pixels = vision_process.VIDEO_MAX_TOKEN_NUM * image_factor * image_factor

        actual_nframes, _, height, width = video.shape
        min_pixels = ele.get("min_pixels", video_frame_min_pixels)
        total_pixels = ele.get("total_pixels", vision_process.MODEL_SEQ_LEN * image_factor * image_factor * 0.9)
        max_pixels = max(
            min(video_frame_max_pixels, total_pixels / actual_nframes * vision_process.FRAME_FACTOR),
            int(min_pixels * 1.05),
        )
        max_pixels_supposed = ele.get("max_pixels", max_pixels)
        if max_pixels_supposed > max_pixels:
            vision_process.logger.warning(f"The given max_pixels[{max_pixels_supposed}] exceeds limit[{max_pixels}].")
        max_pixels = min(max_pixels_supposed, max_pixels)

        if "resized_height" in ele and "resized_width" in ele:
            resized_height, resized_width = vision_process.smart_resize(
                ele["resized_height"], ele["resized_width"], factor=image_factor
            )
        else:
            resized_height, resized_width = vision_process.smart_resize(
                height, width, factor=image_factor, min_pixels=min_pixels, max_pixels=max_pixels
            )

        source_device = str(video.device)
        target_device = target_device_override or _resolve_post_resize_device(source_device)

        vision_process.logger.info(
            f"chunked resize: nframes={actual_nframes}, {chunk_size_eff=}, "
            f"src=({height},{width}), dst=({resized_height},{resized_width}), "
            f"{source_device=}, {target_device=}"
        )

        resize_chunk = max(1, chunk_size_eff if chunk_size_eff > 0 else actual_nframes)
        resized_chunks = []
        for i in range(0, actual_nframes, resize_chunk):
            chunk = video[i : i + resize_chunk]
            if chunk.dtype not in (vision_process.torch.float32, vision_process.torch.float64):
                chunk = chunk.to(vision_process.torch.float32)
            chunk = vision_process.transforms.functional.resize(
                chunk,
                [resized_height, resized_width],
                interpolation=vision_process.InterpolationMode.BICUBIC,
                antialias=True,
            )
            if target_device != str(chunk.device):
                chunk = chunk.to(target_device)
            resized_chunks.append(chunk)

        resized_video = vision_process.torch.cat(resized_chunks, dim=0)
        return resized_video, target_device

    def _decode_and_resize_torchcodec(
        ele,
        image_patch_size: int,
        frame_indices,
        chunk_size_eff: int,
        target_device_override: Optional[str] = None,
    ):
        decode_ele = dict(ele)
        if frame_indices is not None:
            decode_ele["frame_indices"] = list(frame_indices)

        with torchcodec_decode_semaphore:
            video, video_metadata, sample_fps = vision_process.VIDEO_READER_BACKENDS["torchcodec"](decode_ele)
        resized_video, target_device = _resize_video_tensor(
            ele,
            video,
            image_patch_size=image_patch_size,
            chunk_size_eff=chunk_size_eff,
            target_device_override=target_device_override,
        )
        video_was_cuda = str(video.device).startswith("cuda")
        del video
        if video_was_cuda and target_device == "cpu":
            _release_cuda_cache_if_available()
        return resized_video, video_metadata, sample_fps, target_device

    def _decode_with_decord(ele, image_patch_size: int, target_device: str = "cpu"):
        """Fallback: decode video with decord (CPU) + same resize logic as torchcodec path."""
        import numpy as np
        try:
            from decord import VideoReader, cpu as decord_cpu
        except ImportError:
            raise RuntimeError("decord not installed — cannot fall back from torchcodec")

        video_path = ele["video"]
        st = time.time()
        vr = VideoReader(video_path, ctx=decord_cpu(0))
        video_fps = float(vr.get_avg_fps())
        total_frames = len(vr)

        start_frame, end_frame, window_total_frames = vision_process.calculate_video_frame_range(
            ele, total_frames, video_fps,
        )
        safe_end_frame = max(start_frame, min(end_frame, total_frames - 1) - 1)

        requested_indices = ele.get("frame_indices")
        if requested_indices is not None:
            idx = [min(max(int(i), start_frame), safe_end_frame) for i in requested_indices if i is not None]
            if not idx:
                raise ValueError(f"Empty valid frame_indices for video={video_path}")
            nframes = len(idx)
        else:
            nframes = vision_process.smart_nframes(ele, total_frames=window_total_frames, video_fps=video_fps)
            frame_sampling = os.environ.get("TORCHCODEC_FRAME_SAMPLING", "linspace").strip().lower()
            target_fps = ele.get("fps")
            if frame_sampling in ("fixed", "step", "fps") and target_fps and target_fps > 0 and video_fps > 0:
                step = video_fps / target_fps
                idx = [min(int(round(start_frame + i * step)), safe_end_frame) for i in range(nframes)]
            else:
                idx = vision_process.torch.linspace(start_frame, end_frame, nframes).round().long().tolist()
                idx = [min(max(int(i), start_frame), safe_end_frame) for i in idx]

        sample_fps = nframes / max(window_total_frames, 1e-6) * video_fps
        frames_np = vr.get_batch(idx).asnumpy()  # (N, H, W, C) uint8
        # Convert to (N, C, H, W) float32 torch tensor on CPU
        video = vision_process.torch.from_numpy(frames_np).permute(0, 3, 1, 2).float()
        del vr, frames_np

        # Same resize logic as _decode_and_resize_torchcodec
        image_factor = image_patch_size * vision_process.SPATIAL_MERGE_SIZE
        video_frame_min_pixels = vision_process.VIDEO_MIN_TOKEN_NUM * image_factor * image_factor
        video_frame_max_pixels = vision_process.VIDEO_MAX_TOKEN_NUM * image_factor * image_factor
        actual_nframes, _, height, width = video.shape

        min_pixels = ele.get("min_pixels", video_frame_min_pixels)
        total_pixels = ele.get("total_pixels", vision_process.MODEL_SEQ_LEN * image_factor * image_factor * 0.9)
        max_pixels = max(
            min(video_frame_max_pixels, total_pixels / actual_nframes * vision_process.FRAME_FACTOR),
            int(min_pixels * 1.05),
        )
        max_pixels_supposed = ele.get("max_pixels", max_pixels)
        max_pixels = min(max_pixels_supposed, max_pixels)

        if "resized_height" in ele and "resized_width" in ele:
            resized_height, resized_width = vision_process.smart_resize(
                ele["resized_height"], ele["resized_width"], factor=image_factor
            )
        else:
            resized_height, resized_width = vision_process.smart_resize(
                height, width, factor=image_factor, min_pixels=min_pixels, max_pixels=max_pixels
            )

        video = vision_process.transforms.functional.resize(
            video, [resized_height, resized_width],
            interpolation=vision_process.InterpolationMode.BICUBIC, antialias=True,
        )
        if str(video.device) != target_device:
            video = video.to(target_device)

        vision_process.logger.info(
            f"decord fallback: {video_path=}, {total_frames=}, {video_fps=}, {nframes=}, "
            f"resize=({height},{width})→({resized_height},{resized_width}), time={time.time() - st:.3f}s"
        )
        video_metadata = dict(
            fps=video_fps, frames_indices=idx,
            total_num_frames=window_total_frames, video_backend="decord",
        )
        return video, video_metadata, sample_fps

    def _fetch_video_chunked_resize(
        ele,
        image_patch_size: int = 14,
        return_video_sample_fps: bool = False,
        return_video_metadata: bool = False,
    ):
        chunk_size = _get_int_env("TORCHCODEC_RESIZE_CHUNK", 0)
        chunk_size_eff = chunk_size if chunk_size > 0 else 0

        if not isinstance(ele.get("video"), str):
            return original_fetch_video(
                ele,
                image_patch_size=image_patch_size,
                return_video_sample_fps=return_video_sample_fps,
                return_video_metadata=return_video_metadata,
            )

        backend = vision_process.get_video_reader_backend()
        if backend != "torchcodec":
            return original_fetch_video(
                ele,
                image_patch_size=image_patch_size,
                return_video_sample_fps=return_video_sample_fps,
                return_video_metadata=return_video_metadata,
            )

        # Without chunked resize and without cache, just use original
        use_cache = _cache_enabled()
        if chunk_size <= 0 and not use_cache:
            return original_fetch_video(
                ele,
                image_patch_size=image_patch_size,
                return_video_sample_fps=return_video_sample_fps,
                return_video_metadata=return_video_metadata,
            )

        # Chunked resize requires torchcodec backend
        if chunk_size <= 0:
            # Cache only, no chunked resize
            return original_fetch_video(
                ele,
                image_patch_size=image_patch_size,
                return_video_sample_fps=return_video_sample_fps,
                return_video_metadata=return_video_metadata,
            )

        cache_max_items = max(1, _get_int_env("LMMS_VIDEO_CACHE_MAX_ITEMS", 1))
        target_device_hint = _resolve_post_resize_device(os.environ.get("TORCHCODEC_DEVICE", "cpu"))

        # ── Full-video cache path ───────────────────────────────────────────────
        # Mode via LMMS_VIDEO_CACHE_MODE env var:
        #   "resized" (default): decode+resize FULL video once, cache the resized
        #       tensor, slice per request. Faster — resize runs once per video.
        #       Caveat: resize resolution is computed from the full-length frame
        #       count, so shorter slices inherit that resolution instead of a
        #       per-slice total_pixels budget.
        #   "raw": cache raw uint8 frames, resize per slice. Slower but resize
        #       matches each slice's token budget exactly.
        _cache_mode = os.environ.get("LMMS_VIDEO_CACHE_MODE", "resized").lower()

        video_end_sec = ele.get("video_end")
        target_fps = ele.get("fps") or 1.0

        if use_cache and chunk_size > 0 and _cache_mode == "resized":
            _fv_max_frames = int(ele.get("max_frames") or 512)
            if video_end_sec is not None:
                _fv_duration = float(video_end_sec)
            else:
                # Whole clip (OVO-Bench clips end at the query time): read its length so that
                # clips longer than max_frames seconds are also sampled with at most max_frames
                # frames (uniformly, by the per-request path below).
                try:
                    from torchcodec.decoders import VideoDecoder as _VD

                    _md = _VD(ele["video"]).metadata
                    _fv_duration = float(_md.num_frames) / max(float(_md.average_fps), 1e-6)
                except Exception:
                    _fv_duration = 0.0
            _fv_exceeds_budget = int(_fv_duration * target_fps) > _fv_max_frames
            if not _fv_exceeds_budget:
                fv_key = _full_video_cache_key(ele, image_patch_size, chunk_size_eff)

                fv_hit = None
                with full_video_cache_lock:
                    fv_hit = full_video_cache.get(fv_key)
                    if fv_hit is not None:
                        full_video_cache.move_to_end(fv_key)

                if fv_hit is None:
                    # Per-key single-flight: only one thread decodes each video,
                    # others wait then see the populated cache on re-check.
                    # Uses a dedicated lock (NOT torchcodec_decode_semaphore,
                    # which _decode_and_resize_torchcodec acquires internally).
                    with full_video_decode_locks_guard:
                        per_key_lock = full_video_decode_locks.get(fv_key)
                        if per_key_lock is None:
                            per_key_lock = Lock()
                            full_video_decode_locks[fv_key] = per_key_lock

                    with per_key_lock:
                        with full_video_cache_lock:
                            fv_hit = full_video_cache.get(fv_key)
                            if fv_hit is not None:
                                full_video_cache.move_to_end(fv_key)

                        if fv_hit is None:
                            full_ele = {k: v for k, v in ele.items() if k not in ("video_end", "video_start")}
                            full_ele.pop("nframes", None)
                            full_ele["max_frames"] = 999999
                            full_video = None
                            full_metadata = None
                            try:
                                full_video, full_metadata, _fv_sfps, _fv_td = _decode_and_resize_torchcodec(
                                    full_ele,
                                    image_patch_size=image_patch_size,
                                    frame_indices=None,
                                    chunk_size_eff=chunk_size_eff,
                                    target_device_override=target_device_hint,
                                )
                            except Exception as e:
                                _release_cuda_cache_if_available()
                                vision_process.logger.warning(
                                    f"full-video decode+resize failed ({e}), trying decord fallback for {ele.get('video')}"
                                )
                                try:
                                    full_video, full_metadata, _fv_sfps = _decode_with_decord(
                                        full_ele, image_patch_size, target_device_hint,
                                    )
                                except Exception as e2:
                                    vision_process.logger.warning(
                                        f"full-video decord fallback also failed ({e2}), fallback to per-request decode"
                                    )
                                    full_video = None

                            if full_video is not None:
                                full_video_fps = full_metadata.get("fps", target_fps)
                                full_idx_list = full_metadata.get("frames_indices", list(range(len(full_video))))
                                fv_cache_device = _resolve_cache_device(str(full_video.device))
                                cache_full = full_video if fv_cache_device == str(full_video.device) else full_video.to(fv_cache_device)
                                with full_video_cache_lock:
                                    full_video_cache[fv_key] = (cache_full, full_idx_list, full_video_fps, fv_cache_device)
                                    full_video_cache.move_to_end(fv_key)
                                    while len(full_video_cache) > cache_max_items:
                                        full_video_cache.popitem(last=False)
                                vision_process.logger.info(
                                    f"full-video cache store (resized): {ele.get('video')}, "
                                    f"{len(cache_full)} frames total, cache_size={len(full_video_cache)}/{cache_max_items}, "
                                    f"cache_device={fv_cache_device}"
                                )
                                fv_hit = (cache_full, full_idx_list, full_video_fps, fv_cache_device)

                if fv_hit is not None:
                    full_frames, full_idx, video_fps, fv_cache_device = fv_hit
                    if video_end_sec is None:
                        sliced = full_frames
                        sliced_idx = full_idx
                        duration_sec = len(full_frames) / max(target_fps, 1e-6)
                    else:
                        n_request = min(int(float(video_end_sec) * target_fps), len(full_frames))
                        n_request = max(n_request, 1)
                        sliced = full_frames[:n_request]
                        sliced_idx = full_idx[:n_request]
                        duration_sec = float(video_end_sec)
                    sliced_sample_fps = len(sliced) / max(duration_sec, 1e-6)
                    sliced_metadata = dict(
                        fps=video_fps,
                        frames_indices=sliced_idx,
                        total_num_frames=max(int(duration_sec * video_fps), 1),
                        video_backend="torchcodec",
                    )
                    vision_process.logger.info(
                        f"full-video cache hit (resized): {ele.get('video')}, "
                        f"{len(sliced)}/{len(full_frames)} frames (video_end={video_end_sec}s)"
                    )
                    out = sliced if target_device_hint == fv_cache_device else sliced.to(target_device_hint)
                    out = out.cpu()
                    if out.shape[0] < 2:
                        out = vision_process.torch.cat([out, out[-1:].expand(2 - out.shape[0], -1, -1, -1)], dim=0)
                    final_video = (out, sliced_metadata) if return_video_metadata else out
                    if return_video_sample_fps:
                        return final_video, sliced_sample_fps
                    return final_video
                # decode failed → fall through to regular per-request path below

        elif use_cache and chunk_size > 0 and _cache_mode == "raw":
            fv_key = _full_video_cache_key(ele, image_patch_size, chunk_size_eff)

            fv_hit = None
            with full_video_cache_lock:
                fv_hit = full_video_cache.get(fv_key)
                if fv_hit is not None:
                    full_video_cache.move_to_end(fv_key)

            if fv_hit is None:
                with torchcodec_decode_semaphore:
                    with full_video_cache_lock:
                        fv_hit = full_video_cache.get(fv_key)
                        if fv_hit is not None:
                            full_video_cache.move_to_end(fv_key)

                    if fv_hit is None:
                        full_ele = {k: v for k, v in ele.items() if k not in ("video_end", "video_start")}
                        full_ele.pop("nframes", None)
                        full_ele["max_frames"] = 999999
                        try:
                            raw_video, full_metadata, full_sample_fps = vision_process.VIDEO_READER_BACKENDS["torchcodec"](full_ele)
                        except Exception as e:
                            _release_cuda_cache_if_available()
                            vision_process.logger.warning(
                                f"full-video raw decode failed ({e}), falling back to per-request decode for {ele.get('video')}"
                            )
                            raw_video = None

                        if raw_video is not None:
                            full_idx_list = full_metadata.get("frames_indices", list(range(len(raw_video))))
                            full_video_fps = full_metadata.get("fps", target_fps)
                            fv_cache_device = _resolve_cache_device(str(raw_video.device))
                            raw_was_cuda = str(raw_video.device).startswith("cuda")
                            cache_full = raw_video.to(device=fv_cache_device, dtype=vision_process.torch.uint8)
                            del raw_video
                            if raw_was_cuda:
                                _release_cuda_cache_if_available()
                            with full_video_cache_lock:
                                full_video_cache[fv_key] = (cache_full, full_idx_list, full_video_fps, full_sample_fps, fv_cache_device)
                                full_video_cache.move_to_end(fv_key)
                                while len(full_video_cache) > cache_max_items:
                                    full_video_cache.popitem(last=False)
                            vision_process.logger.info(
                                f"full-video raw cache store: {ele.get('video')}, "
                                f"{len(cache_full)} frames total, cache_size={len(full_video_cache)}/{cache_max_items}, "
                                f"cache_device={fv_cache_device}"
                            )
                            fv_hit = (cache_full, full_idx_list, full_video_fps, full_sample_fps, fv_cache_device)

            if fv_hit is not None:
                full_frames, full_idx, video_fps, full_sample_fps, fv_cache_device = fv_hit
                if video_end_sec is None:
                    n_request = len(full_frames)
                    duration_sec = len(full_frames) / max(full_sample_fps, 1e-6)
                else:
                    n_request = max(int(ele.get("min_frames", 4)), round(float(video_end_sec) * float(full_sample_fps)))
                    n_request = min(max(n_request, 1), len(full_frames))
                    duration_sec = float(video_end_sec)

                sliced_raw = full_frames[:n_request]
                sliced_idx = full_idx[:n_request]
                sliced_sample_fps = len(sliced_raw) / max(duration_sec, 1e-6)
                sliced_metadata = dict(
                    fps=video_fps,
                    frames_indices=sliced_idx,
                    total_num_frames=len(sliced_raw),
                    video_backend="torchcodec",
                )
                vision_process.logger.info(
                    f"full-video raw cache hit: {ele.get('video')}, "
                    f"slice={len(sliced_raw)}/{len(full_frames)} frames (video_end={video_end_sec})"
                )

                resize_input = sliced_raw if target_device_hint == fv_cache_device else sliced_raw.to(target_device_hint)
                out, _ = _resize_video_tensor(
                    ele,
                    resize_input,
                    image_patch_size=image_patch_size,
                    chunk_size_eff=chunk_size_eff,
                    target_device_override=target_device_hint,
                )
                out = out.cpu()  # vLLM IPC serialization requires CPU tensor
                if out.shape[0] < 2:  # Qwen3VL temporal_factor=2 requires ≥2 frames
                    out = vision_process.torch.cat([out, out[-1:].expand(2 - out.shape[0], -1, -1, -1)], dim=0)
                final_video = (out, sliced_metadata) if return_video_metadata else out
                if return_video_sample_fps:
                    return final_video, sliced_sample_fps
                return final_video
        # ── End full-video cache path ──────────────────────────────────────────

        cache_key = _cache_key(ele, image_patch_size=image_patch_size, target_device=target_device_hint, chunk_size_eff=chunk_size_eff)

        if use_cache:
            with cache_lock:
                cache_value = video_cache.get(cache_key)
                if cache_value is not None:
                    cached_video, cached_metadata, cached_sample_fps, cache_device = cache_value
                    video_cache.move_to_end(cache_key)
                    vision_process.logger.info(
                        f"video cache hit: {ele.get('video')}, cache_device={cache_device}, target_device={target_device_hint}"
                    )
                    out_video = cached_video if target_device_hint == cache_device else cached_video.to(target_device_hint)
                    if out_video.shape[0] < 2:
                        out_video = vision_process.torch.cat([out_video, out_video[-1:].expand(2 - out_video.shape[0], -1, -1, -1)], dim=0)
                    final_video = (out_video, cached_metadata) if return_video_metadata else out_video
                    if return_video_sample_fps:
                        return final_video, cached_sample_fps
                    return final_video

        try:
            video, video_metadata, sample_fps, target_device = _decode_and_resize_torchcodec(
                ele,
                image_patch_size=image_patch_size,
                frame_indices=ele.get("frame_indices"),
                chunk_size_eff=chunk_size_eff,
                target_device_override=target_device_hint,
            )
        except Exception as e:
            _release_cuda_cache_if_available()
            vision_process.logger.warning(
                f"chunked fetch_video torchcodec path failed ({e}), trying decord CPU fallback"
            )
            try:
                video, video_metadata, sample_fps = _decode_with_decord(
                    ele, image_patch_size, target_device_hint,
                )
                target_device = str(video.device)
            except Exception as e2:
                _release_cuda_cache_if_available()
                vision_process.logger.warning(
                    f"decord fallback also failed ({e2}), falling back to original fetch_video"
                )
                return original_fetch_video(
                    ele,
                    image_patch_size=image_patch_size,
                    return_video_sample_fps=return_video_sample_fps,
                    return_video_metadata=return_video_metadata,
                )

        if use_cache:
            cache_device = _resolve_cache_device(str(video.device))
            cache_video = video if cache_device == str(video.device) else video.to(cache_device)
            with cache_lock:
                video_cache[cache_key] = (cache_video, video_metadata, sample_fps, str(cache_video.device))
                video_cache.move_to_end(cache_key)
                while len(video_cache) > cache_max_items:
                    video_cache.popitem(last=False)
            vision_process.logger.info(
                f"video cache store: {ele.get('video')}, size={len(video_cache)}/{cache_max_items}, cache_device={cache_device}"
            )

        if video.shape[0] < 2:
            video = vision_process.torch.cat([video, video[-1:].expand(2 - video.shape[0], -1, -1, -1)], dim=0)
        video = video.cpu()  # vLLM IPC serialization requires CPU tensor
        final_video = (video, video_metadata) if return_video_metadata else video
        if return_video_sample_fps:
            return final_video, sample_fps
        return final_video

    vision_process.fetch_video = _fetch_video_chunked_resize
    fetch_video = _fetch_video_chunked_resize
    vision_process._lmms_chunked_resize_patch = True


def _sb_video_key_from_path(video_path: str) -> str:
    """StreamingBench video path -> Time Dictionary key ("Category[/Sub]/sample_N")."""
    parts = video_path.replace("\\", "/").rstrip("/").split("/")
    categories = {
        "Real_Time_Visual_Understanding",
        "Sequential_Question_Answering",
        "Contextual_Understanding",
        "Omni_Source_Understanding",
        "Proactive_Output",
    }
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].startswith("sample_"):
            for j in range(i - 1, -1, -1):
                if parts[j] in categories:
                    return "/".join(parts[j : i + 1])
            return parts[i]
    parent = os.path.basename(os.path.dirname(video_path))
    if parent.startswith("sample_"):
        return parent
    stem, _ = os.path.splitext(os.path.basename(video_path.rstrip("/")))
    return stem


def _parse_hms(ts) -> Optional[int]:
    if not ts:
        return None
    parts = str(ts).strip().split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
    except (TypeError, ValueError):
        return None
    return None


@register_model("vllm_generate")
class VLLMGenerate(VLLMChat):
    """vLLM ``generate`` backend with TimeTraveler evidence.

    Builds vLLM inputs (prompt + multi-modal data) per request so that the
    video frames observed up to the decision time are passed to the answer
    model, and prepends the temporal evidence acquired from the Time Dictionary
    (``timetraveler.memory``) to the question text.

    TimeTraveler arguments (``--model_args``):
      tt_dictionary     Time Dictionary JSON (enables TimeTraveler when set)
      tt_rankings       precomputed similarity rankings (JSONL)
      tt_plans          Temporal Strategy Planner output (JSON)
      tt_pool_size, tt_recency_scale, tt_temperature, tt_mass, tt_max_evidence,
      tt_horizon        lookback hyper-parameters (see LookbackConfig; tt_horizon<=0 disables the horizon)
    """

    is_simple = False

    def __init__(
        self,
        model="Qwen/Qwen3-VL-8B-Instruct",
        tensor_parallel_size=1,
        data_parallel_size=1,
        gpu_memory_utilization=0.8,
        batch_size=1,
        max_frame_num=768,
        trust_remote_code=True,
        chat_template=None,
        max_pixels: int = 1605632,
        min_image_pixels=28,
        fps: Optional[int] = None,
        min_frame_num: int = 4,
        nframes: Optional[int] = 32,
        max_new_tokens: int = 4096,
        total_pixels: Optional[int] = None,
        # TimeTraveler
        tt_dictionary: str = "",
        tt_rankings: str = "",
        tt_plans: str = "",
        tt_pool_size: int = 32,
        tt_recency_scale: float = 150.0,
        tt_temperature: float = 0.02,
        tt_mass: float = 0.70,
        tt_max_evidence: int = 16,
        tt_horizon: float = 600,
        **kwargs,
    ):
        super().__init__(
            model,
            tensor_parallel_size,
            data_parallel_size,
            gpu_memory_utilization,
            batch_size,
            max_frame_num,
            trust_remote_code,
            chat_template,
            max_pixels,
            min_image_pixels,
            fps,
            nframes,
            max_new_tokens=max_new_tokens,
            **kwargs,
        )
        self.total_pixels = int(total_pixels) if total_pixels is not None else None
        self.min_frame_num = int(min_frame_num) if min_frame_num is not None else 4
        _patch_qwen_torchcodec_reader()
        _patch_qwen_fetch_video_for_chunked_resize()
        # InternVL3.5: transformers' InternVLProcessor expects the tokenizer to
        # expose start/end/context image tokens and the video token as named
        # attributes; the released InternVL3_5 tokenizer has the tokens only.
        if "internvl" in str(model).lower():
            from transformers import AutoTokenizer

            _tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
            for _name, _tok_str in [
                ("start_image_token", "<img>"),
                ("end_image_token", "</img>"),
                ("context_image_token", "<IMG_CONTEXT>"),
                ("video_token", "<video>"),
            ]:
                setattr(_tok, _name, _tok_str)
                setattr(_tok, _name + "_id", _tok.convert_tokens_to_ids(_tok_str))
            self.processor = AutoProcessor.from_pretrained(model, tokenizer=_tok, trust_remote_code=True)
        else:
            self.processor = AutoProcessor.from_pretrained(model)
        if self.chat_template is not None:
            with open(self.chat_template, "r") as f:
                self.processor.chat_template = f.read()

        # TimeTraveler memory
        self.memory = None
        self._ovo_source_to_repr: Optional[dict] = None
        if tt_dictionary:
            from timetraveler.memory import LookbackConfig, TemporalMemory

            horizon = float(tt_horizon)
            cfg = LookbackConfig(
                pool_size=int(tt_pool_size),
                recency_scale=float(tt_recency_scale),
                temperature=float(tt_temperature),
                mass=float(tt_mass),
                max_evidence=int(tt_max_evidence),
                horizon=horizon if horizon > 0 else None,
            )
            self.memory = TemporalMemory(
                dictionary_path=os.path.abspath(tt_dictionary),
                rankings_path=os.path.abspath(tt_rankings) if tt_rankings else None,
                plans_path=os.path.abspath(tt_plans) if tt_plans else None,
                lookback_cfg=cfg,
            )
            _logger.info(
                "TimeTraveler memory: %d rankings, %d plans, %s",
                len(self.memory.rankings), len(self.memory.plans), cfg,
            )

    # ------------------------------------------------------------------ #
    #  TimeTraveler evidence                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _inject_evidence_into_messages(messages: list[dict], evidence_text: str) -> list[dict]:
        """Prepend the evidence block to the text part of user messages."""
        import copy

        messages = copy.deepcopy(messages)
        for msg in messages:
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                msg["content"] = evidence_text + content
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        item["text"] = evidence_text + item.get("text", "")
                        break
        return messages

    def _get_ovo_video_key(self, source_video: str) -> str:
        """OVO-Bench ships one clip per query time; all clips of a source video
        share a prefix of the same stream. The dictionary entry of the longest
        captioned clip of a source video is used as that video's stream."""
        if self._ovo_source_to_repr is None:
            self._ovo_source_to_repr = {}
            task_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "tasks", "ovobench", "ovobench_data"))
            cap_keys = set(self.memory.dictionary.keys())
            forward_tasks = {"REC", "CRR", "SSR"}
            src_map: dict = {}
            for split in ["backward", "realtime", "forward"]:
                path = os.path.join(task_dir, split, "data.json")
                if not os.path.isfile(path):
                    continue
                with open(path) as f:
                    rows = json.load(f)
                for row in rows:
                    src = row["video"]
                    vid_id = str(row["id"])
                    if row.get("task") in forward_tasks:
                        max_rt = max((float(t.get("realtime") or 0) for t in (row.get("test_info") or [])), default=0.0)
                        chunk = next((k for k in sorted(cap_keys) if k.startswith(f"{vid_id}_")), None)
                        if chunk is None:
                            continue
                        if src not in src_map or max_rt > src_map[src]["rt"]:
                            src_map[src] = {"vid_id": chunk, "rt": max_rt}
                    else:
                        rt = float(row.get("realtime") or 0)
                        if src not in src_map or rt > src_map[src]["rt"]:
                            src_map[src] = {"vid_id": vid_id, "rt": rt}
            self._ovo_source_to_repr = {s: v["vid_id"] for s, v in src_map.items()}
        return self._ovo_source_to_repr.get(source_video, "")

    def _get_evidence(self, doc: dict, task: str, split: str, doc_id: int,
                      end_time_override: Optional[int] = None,
                      ovo_chunk_stem: Optional[str] = None) -> Optional[str]:
        """Return the evidence block for one request, or None."""
        if self.memory is None:
            return None
        from timetraveler.prompts import OBSERVATION_NOTE

        question = doc.get("question", "")
        note = None

        if task and task.startswith("ovo_"):
            ovo_split = task[len("ovo_"):]  # backward | realtime | forward
            # OVO-Bench question ids: "<split>_<id>" with the dataset id
            # (backward 0-630, realtime 631-1467, forward 1468-1639)
            question_id = f"{ovo_split}_{doc.get('id', doc_id)}"
            ovo_task = doc.get("task", "")

            # Forward Active Responding is evaluated round by round on clips
            # {id}_{r}.mp4 that end at test_info[r]["realtime"].
            round_info = None
            if ovo_split == "forward" and ovo_chunk_stem:
                try:
                    r = int(ovo_chunk_stem.rsplit("_", 1)[-1])
                    ti = doc.get("test_info", [])
                    if r < len(ti):
                        round_info = (r, ti[r])
                except (ValueError, IndexError):
                    pass
            if not question:
                if ovo_task == "REC":
                    activity = doc.get("activity", "")
                    if activity:
                        question = "How many times did they " + activity + "?"
                elif ovo_task == "SSR" and round_info is not None:
                    question = round_info[1].get("step", "")

            src = doc.get("video", "")
            video_key = self._get_ovo_video_key(src) if src else str(doc.get("id", doc_id))

            if end_time_override is not None:
                query_time = end_time_override
            elif ovo_split != "forward":
                try:
                    query_time = int(float(doc.get("realtime"))) if doc.get("realtime") is not None else None
                except (TypeError, ValueError):
                    query_time = None
            elif round_info is not None:
                try:
                    query_time = int(float(round_info[1]["realtime"]))
                except (TypeError, ValueError, KeyError):
                    query_time = None
            else:
                at = doc.get("ask_time") if ovo_task == "CRR" else None
                try:
                    query_time = int(float(at)) if at is not None else None
                except (TypeError, ValueError):
                    query_time = None

            if ovo_split == "forward":
                ranking_key = f"{question_id}_r{round_info[0]}" if round_info is not None else question_id
                note = OBSERVATION_NOTE
            else:
                ranking_key = question_id
        else:
            # StreamingBench
            if task and task.startswith("streaming_bench_proactive"):
                m = re.match(r"^(.+?)_sample_(\d+)_\d+$", doc.get("question_id", "") or "")
                video_key = (f"{m.group(1).replace(' ', '_')}/sample_{m.group(2)}" if m
                             else _sb_video_key_from_path(doc.get("video_path", "")))
            else:
                video_key = _sb_video_key_from_path(doc.get("video_path", ""))
            query_time = end_time_override if end_time_override is not None else _parse_hms(doc.get("time_stamp", ""))
            question_id = doc.get("question_id") or doc.get("id") or str(doc_id)
            ranking_key = question_id

        if not question:
            return None
        evidence = self.memory.retrieve(
            video_key=video_key,
            question_id=str(question_id),
            query_time=query_time,
            ranking_key=str(ranking_key),
        )
        if evidence is None:
            return None
        return evidence.to_prompt(note)

    # ------------------------------------------------------------------ #
    #  Request construction                                               #
    # ------------------------------------------------------------------ #

    def make_one_request(self, request: Instance) -> Tuple[dict, dict]:
        """Build vLLM inputs and sampling params for one Instance."""
        ctx, doc_to_messages, gen_kwargs, doc_id, task, split = request.arguments
        doc = self.task_dict[task][split][doc_id]
        raw_messages = doc_to_messages(doc)
        raw_str = str(raw_messages)

        # Proactive polling encodes the current second in the video path ("video.mp4|||end=52").
        end_override = None
        if "|||end=" in raw_str:
            m = re.search(r"\|\|\|end=(\d+)", raw_str)
            if m:
                end_override = int(m.group(1))

        # OVO forward: each round uses its own clip ({id}_{r}.mp4).
        ovo_chunk_stem = None
        if task and task.startswith("ovo_"):
            m = re.search(r"chunked_videos[/\\]+(\d+_\d+)\.mp4", raw_str)
            if m:
                ovo_chunk_stem = m.group(1)

        evidence_text = self._get_evidence(doc, task, split, doc_id,
                                           end_time_override=end_override,
                                           ovo_chunk_stem=ovo_chunk_stem)
        if evidence_text is not None:
            raw_messages = self._inject_evidence_into_messages(raw_messages, evidence_text)

        chat_messages = ChatMessages(messages=raw_messages)
        _gen = dict(gen_kwargs or {})
        _gen["max_new_tokens"] = self._select_max_new_tokens(_gen.get("max_new_tokens"))
        _gen.setdefault("temperature", 0)
        _gen.setdefault("top_p", 1.0)
        params = {
            "temperature": _gen["temperature"],
            "max_tokens": _gen["max_new_tokens"],
            "top_p": _gen["top_p"],
        }

        video_kwargs = {
            "max_pixels": self.max_pixels,
            "min_pixels": self.min_image_pixels,
            "min_frames": self.min_frame_num,
            "max_frames": self.max_frame_num,
        }
        if self.total_pixels is not None:
            video_kwargs["total_pixels"] = self.total_pixels
        if self.fps is not None:
            video_kwargs["fps"] = self.fps
        else:
            video_kwargs["nframes"] = self.nframes
        messages = chat_messages.to_hf_messages(video_kwargs=video_kwargs)
        images, videos, audios = chat_messages.extract_media()

        # StreamingBench: frames are read up to the question time.
        video_end_sec = _parse_hms(doc.get("time_stamp", ""))

        video_inputs = []
        video_metadatas = []
        kwargs = {}
        for video in videos:
            end_sec_override = None
            if "|||end=" in str(video):
                video, end_str = str(video).rsplit("|||end=", 1)
                try:
                    end_sec_override = int(end_str)
                except ValueError:
                    pass
            video_dict = {"type": "video", "video": video, **video_kwargs}
            effective_end = end_sec_override if end_sec_override is not None else video_end_sec
            if effective_end is not None and effective_end > 0:
                video_dict["video_end"] = float(effective_end)
            final_video, fps = fetch_video(video_dict, return_video_metadata=True, return_video_sample_fps=True)
            frames, video_metadata = final_video
            if hasattr(frames, "is_cuda") and frames.is_cuda:
                frames = frames.cpu()
            video_inputs.append(frames)
            video_metadatas.append(video_metadata)
            kwargs["fps"] = fps
            kwargs["do_sample_frames"] = False
        if len(videos) == 0:
            video_inputs = None
            video_metadatas = None
        if len(images) == 0:
            images = None

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        vllm_inputs = {"prompt": text, "multi_modal_data": {}}
        if images is not None:
            vllm_inputs["multi_modal_data"]["image"] = images
        if video_inputs is not None:
            vllm_inputs["multi_modal_data"]["video"] = []
            proc_name = type(self.processor).__name__
            is_qwen3vl = "Qwen3VL" in proc_name
            is_internvl = "InternVL" in proc_name
            for video_input, video_metadata in zip(video_inputs, video_metadatas):
                if is_qwen3vl:
                    video_input = (video_input, video_metadata)
                elif is_internvl:
                    # InternVLProcessor expects (T, H, W, 3) uint8.
                    import numpy as _np
                    import torch as _th

                    v = video_input
                    if isinstance(v, _th.Tensor):
                        v = v.cpu().numpy()
                    if v.ndim == 4 and v.shape[1] == 3 and v.shape[-1] != 3:
                        v = v.transpose(0, 2, 3, 1)
                    if v.dtype != _np.uint8:
                        v = _np.clip(v, 0, 255).astype(_np.uint8)
                    video_input = v
                vllm_inputs["multi_modal_data"]["video"].append(video_input)
            # fps / do_sample_frames are Qwen3-VL processor kwargs.
            if is_qwen3vl:
                vllm_inputs["mm_processor_kwargs"] = {**kwargs}

        return vllm_inputs, params

    def _sort_key_for_prefix_cache(self, request: Instance):
        """(video_path, timestamp): same-video requests are consecutive, earlier first."""
        try:
            _, _, _, doc_id, task, split = request.arguments
            doc = self.task_dict[task][split][doc_id]
            return (doc.get("video_path", ""), _parse_hms(doc.get("time_stamp", "")) or 0)
        except Exception:
            return ("", 0)

    def generate_until(self, requests) -> List[GenerationResult]:
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")

        indexed_requests = list(enumerate(requests))
        indexed_requests.sort(key=lambda x: self._sort_key_for_prefix_cache(x[1]))
        sorted_indices = [orig_idx for orig_idx, _ in indexed_requests]
        sorted_requests = [r for _, r in indexed_requests]

        batch_size = max(1, int(self.batch_size_per_gpu))
        total = len(sorted_requests)
        batched_positions = [list(range(i, min(i + batch_size, total))) for i in range(0, total, batch_size)]
        total_elapsed_time = 0
        sorted_results: List[Optional[GenerationResult]] = [None] * total
        for batch_positions in batched_positions:
            batch_requests = [sorted_requests[pos] for pos in batch_positions]
            batched_vllm_inputs = []
            valid_positions = []
            sampling_params = None
            with ThreadPoolExecutor(max_workers=WORKERS) as executor:
                futures = [(pos, executor.submit(self.make_one_request, request)) for pos, request in zip(batch_positions, batch_requests)]
                for future_idx, (pos, future) in enumerate(futures):
                    try:
                        vllm_inputs, sampling_params = future.result()
                        batched_vllm_inputs.append(vllm_inputs)
                        valid_positions.append(pos)
                    except Exception as e:
                        _logger.warning(f"[generate_until] request failed (pos={pos}): {e} -- empty response")
                        sorted_results[pos] = GenerationResult(text="", token_counts=None)
                        pbar.update(1)
                    finally:
                        futures[future_idx] = None
                        del future
                        gc.collect()
                        _release_cuda_cache_if_available()
                del futures

            if not batched_vllm_inputs:
                continue

            sampling_params = SamplingParams(**sampling_params)
            start_time = time.time()

            def _run_generate(inputs: list[dict]) -> list[str]:
                response = self.client.generate(inputs, sampling_params)
                return [o.outputs[0].text for o in response]

            response_text = self._run_tp_synced(batched_vllm_inputs, _run_generate)
            end_time = time.time()
            del batched_vllm_inputs
            gc.collect()
            _release_cuda_cache_if_available()
            total_elapsed_time += end_time - start_time

            assert len(response_text) == len(valid_positions)
            for pos, resp_text in zip(valid_positions, response_text):
                sorted_results[pos] = GenerationResult(text=resp_text, token_counts=None)
            pbar.update(len(valid_positions))

        res = [None] * total
        for sorted_pos, orig_idx in enumerate(sorted_indices):
            res[orig_idx] = sorted_results[sorted_pos]
        res = [r if r is not None else GenerationResult(text="", token_counts=None) for r in res]

        if not self.disable_log_stats:
            metrics = self.get_format_metrics()
            total_tokens = metrics["generation_tokens"]
            avg_speed = total_tokens / total_elapsed_time if total_elapsed_time > 0 else 0
            log_metrics(
                total_gen_tokens=total_tokens,
                total_elapsed_time=total_elapsed_time,
                avg_speed=avg_speed,
                additional_metrics={"ttft": metrics["ttft"], "tpot": metrics["tpot"], "rank": self.rank},
            )

        pbar.close()
        return res

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("loglikelihood is not supported by vllm_generate")

    def generate_until_multi_round(self, requests) -> List[str]:
        """Multi-round generation (e.g., OVO-Bench forward tasks).

        Arguments tuple per request:
            (ctx, gen_kwargs, doc_to_visual, doc_to_text, doc_id, task, split)

        doc_to_text protocol:
            - Initial call (round_idx=None): doc_to_text(doc) → str
            - Round i call: doc_to_text(doc, previous_output=[...], round_idx=i)
                → (visuals, prompt, terminal_sign, updated_outputs, round_info)
                   or terminal: (None, None, True, ...)
        """
        import copy
        from lmms_eval.api.instance import Instance

        responses = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Multi-round")

        for req in requests:
            ctx, gen_kwargs, doc_to_visual, doc_to_text, doc_id, task, split = req.arguments
            doc = self.task_dict[task][split][doc_id]
            base_gen_kwargs = copy.deepcopy(gen_kwargs)

            # Build initial conversation: first video chunk + initial prompt
            init_visuals = doc_to_visual(doc) or []

            def _visuals_to_content(visuals):
                content = []
                for v in visuals:
                    if isinstance(v, str):
                        content.append({"type": "video", "url": v})
                    else:
                        content.append({"type": "image", "url": v})
                return content

            # text_history: flat list of past turns WITHOUT video tokens
            # Each entry: {"role": "user"|"assistant", "content": [...text-only...]}
            # Current round always appends the new video + prompt on top.
            text_history: list = []
            current_visuals = init_visuals
            current_ctx = ctx
            model_outputs = []
            final_response = ""

            def _make_messages_with_history(_doc, _hist=text_history,
                                            _visuals=current_visuals, _ctx=current_ctx):
                """Build messages: text history + current round's video + prompt."""
                content = _visuals_to_content(_visuals) + [{"type": "text", "text": _ctx}]
                return list(_hist) + [{"role": "user", "content": content}]

            current_doc_to_messages = _make_messages_with_history

            for round_idx in range(200):  # safeguard max rounds (SB Proactive can need ~80+ with continuous polling)
                single_req = Instance(
                    request_type="generate_until",
                    arguments=(current_ctx, current_doc_to_messages, copy.deepcopy(base_gen_kwargs), doc_id, task, split),
                    idx=0,
                    metadata=req.metadata,
                )
                try:
                    raw = self.generate_until([single_req])[0]
                except Exception as e:
                    _logger.warning(
                        f"[multi_round] generate_until failed at round {round_idx} "
                        f"(doc_id={doc_id}, task={task}): {e} — skipping sample"
                    )
                    break
                # unwrap GenerationResult → str
                if hasattr(raw, "text"):
                    current_output = raw.text
                elif isinstance(raw, (list, tuple)):
                    current_output = raw[0]
                else:
                    current_output = str(raw)
                model_outputs.append(current_output)
                final_response = current_output

                # Query doc_to_text for next round
                step_payload = doc_to_text(doc, previous_output=model_outputs, round_idx=round_idx + 1)

                if isinstance(step_payload, tuple) and len(step_payload) >= 3:
                    next_visuals, next_prompt, terminal_sign = step_payload[0], step_payload[1], step_payload[2]
                    if step_payload[3] is not None:
                        updated = list(step_payload[3])
                        if updated:
                            model_outputs = updated
                            final_response = updated[-1]
                    if terminal_sign:
                        break

                    # Check if task requests fresh (no-history) messages each round
                    _info = step_payload[4] if len(step_payload) > 4 else None
                    _no_history = isinstance(_info, dict) and _info.get("no_history", False)

                    if _no_history:
                        # Fresh single-turn: discard all history (e.g. proactive polling)
                        current_visuals = next_visuals or []
                        current_ctx = next_prompt

                        def _make_next_fresh(_doc, _visuals=current_visuals, _ctx=current_ctx):
                            content = _visuals_to_content(_visuals) + [{"type": "text", "text": _ctx}]
                            return [{"role": "user", "content": content}]

                        current_doc_to_messages = _make_next_fresh
                    else:
                        # Append current round to text_history (text-only, no video tokens)
                        text_history.append({
                            "role": "user",
                            "content": [{"type": "text", "text": current_ctx}],
                        })
                        text_history.append({
                            "role": "assistant",
                            "content": [{"type": "text", "text": current_output}],
                        })

                        current_visuals = next_visuals or []
                        current_ctx = next_prompt

                        def _make_next_messages(_doc, _hist=list(text_history),
                                                _visuals=current_visuals, _ctx=current_ctx):
                            content = _visuals_to_content(_visuals) + [{"type": "text", "text": _ctx}]
                            return _hist + [{"role": "user", "content": content}]

                        current_doc_to_messages = _make_next_messages
                else:
                    break

            responses.append(final_response)
            pbar.update(1)

        pbar.close()
        return responses

    def get_format_metrics(self):
        metrics = self.client.get_metrics()
        ttft = 0
        tpot = 0
        generation_tokens = 0
        for metric in metrics:
            name = metric.name
            if "time_to_first_token" in name:
                ttft = metric.sum / metric.count
            if "time_per_output_token_seconds" in name:
                tpot = metric.sum / metric.count
            if name == "vllm:generation_tokens":
                generation_tokens = metric.value

        metrics = {
            "ttft": ttft,
            "tpot": tpot,
            "generation_tokens": generation_tokens,
        }

        return metrics
