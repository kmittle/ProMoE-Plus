"""Single-GPU sampling-only backfill for per-step, per-block, per-expert routing loads.

Reuses the exact denoising loop (`sample.denoise_latents`) and zero-overhead
collector (`sample_expert_load.SampleExpertLoad`) while skipping VAE decoding,
PNG writing, and DDP process-group setup. Never modifies existing PNGs or
OpenAI evaluation logs, never downgrades or clobbers an existing larger stats
archive (even under concurrent publication or missing JSON summaries), and
safely skips missing checkpoints.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import copy
import errno
import fcntl
import io
import json
import math
import os
import os.path as osp
from pathlib import Path
import sys
import tempfile
import time
import zlib
from zipfile import BadZipFile

import numpy as np
import torch
import torch.cuda.amp as amp
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import cfg as base_cfg
from models.moe_grouped_gemm import grouped_moe_nograd_weight_cache
from sample import (
    CORR_ROUTER_MODELS,
    _load_project_checkpoint,
    _make_sample_scheduler,
    _sampling_input_batches,
    denoise_latents,
    model_dict,
    sampling_folder_name,
)
from sample_expert_load import SampleExpertLoad, _atomic_file, _shares
from utils import deep_update, str_to_float_list, str_to_int_list


DEFAULT_BACKFILL_NUM_SAMPLES = 4096
_LINK_FALLBACK_ERRNOS = frozenset({
    errno.EPERM,
    errno.EACCES,
    errno.EXDEV,
    errno.ENOSYS,
    getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    errno.EOPNOTSUPP,
})


def _validate_bucket_stem(stem: str) -> str:
    cleaned = stem.strip()
    if not cleaned or cleaned in (".", "..") or "/" in cleaned or "\\" in cleaned:
        raise ValueError(f"Invalid custom_cfg_name bucket stem: {stem!r}")
    return cleaned


def _assert_real_outputs_dir(directory: Path) -> None:
    outputs_root = REPO_ROOT / "outputs"
    resolved_root = outputs_root.resolve()
    resolved_dir = directory.resolve()
    if outputs_root.is_symlink() or (
        resolved_dir != resolved_root and resolved_root not in resolved_dir.parents
    ):
        raise ValueError(f"Expected a real path under {resolved_root}: {directory}")
    cursor = directory if directory.is_absolute() else Path.cwd() / directory
    while cursor != cursor.parent:
        if cursor.is_symlink():
            raise ValueError(f"Symlink path under outputs/ is not allowed: {directory}")
        if cursor.resolve() == resolved_root:
            break
        cursor = cursor.parent


def _assert_no_symlink_stats_files(sample_folder_dir: Path) -> None:
    for name in ("expert_load_stats.npz", "expert_load_summary.json", ".expert_load_backfill.lock"):
        candidate = sample_folder_dir / name
        if candidate.is_symlink():
            raise ValueError(f"Symlink expert load file is not allowed under {sample_folder_dir}: {name}")


@contextmanager
def _stats_publish_lock(sample_folder_dir: Path):
    """Serialize publication and re-verification per sample folder without following symlinks."""
    _assert_real_outputs_dir(sample_folder_dir)
    _assert_no_symlink_stats_files(sample_folder_dir)
    os.makedirs(sample_folder_dir, exist_ok=True)
    lock_path = sample_folder_dir / ".expert_load_backfill.lock"
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(lock_path, flags, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _is_nonempty_regular_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def resolve_bucket_stem(
    output_root: str,
    model_name: str,
    candidates: list[str],
    *,
    requested_steps: list[int] | None = None,
    has_external_checkpoint_dir: bool = False,
) -> str:
    """Pick the best candidate bucket, preferring one holding requested target checkpoints."""
    validated = [_validate_bucket_stem(c) for c in candidates]
    if not validated:
        raise ValueError("At least one custom_cfg_name candidate is required")
    if has_external_checkpoint_dir or len(validated) == 1:
        return validated[0]

    steps = sorted(set(int(s) for s in (requested_steps or [])))
    first_with_any_ckpt = None
    first_existing_dir = None
    for stem in validated:
        ckpt_dir = Path(output_root) / model_name / stem / "checkpoints"
        if not ckpt_dir.is_dir():
            continue
        if first_existing_dir is None:
            first_existing_dir = stem
        if steps and any(_is_nonempty_regular_file(ckpt_dir / f"ckpt_step_{step}.pth") for step in steps):
            return stem
        if first_with_any_ckpt is None and any(
            _is_nonempty_regular_file(p) for p in ckpt_dir.glob("ckpt_step_*.pth")
        ):
            first_with_any_ckpt = stem
    if first_with_any_ckpt is not None:
        return first_with_any_ckpt
    return first_existing_dir if first_existing_dir is not None else validated[0]


def load_experiment_config(
    config_path: str,
    *,
    custom_cfg_name_candidates: list[str] | None = None,
    steps_override: list[int] | None = None,
    guide_scales_override: list[float] | None = None,
    corr_reference_velocity_override: str | None = None,
):
    """Build an isolated EasyDict config matching sample.py semantics."""
    cfg_path = Path(config_path)
    with cfg_path.open("r", encoding="utf-8") as stream:
        custom_cfg = yaml.safe_load(stream)
    if not isinstance(custom_cfg, dict):
        raise ValueError(f"YAML config must be a mapping: {config_path}")

    if corr_reference_velocity_override is not None:
        if (
            custom_cfg.get("corr_reference_separate_output", False)
            and corr_reference_velocity_override
            != custom_cfg.get("corr_reference_velocity", "conditional")
        ):
            raise ValueError(
                "--corr-reference-velocity must match YAML corr_reference_velocity "
                "when corr_reference_separate_output is True"
            )
        custom_cfg["corr_reference_velocity"] = corr_reference_velocity_override

    run_cfg = copy.deepcopy(base_cfg)
    deep_update(run_cfg, custom_cfg)

    if run_cfg.model_name not in model_dict:
        raise ValueError(f"Unknown model_name {run_cfg.model_name!r} in {config_path}")

    reference_velocity = getattr(run_cfg, "corr_reference_velocity", "conditional")
    if reference_velocity not in ("conditional", "cfg"):
        raise ValueError("corr_reference_velocity must be conditional or cfg")
    if reference_velocity == "cfg" and run_cfg.model_name not in CORR_ROUTER_MODELS:
        raise ValueError("corr_reference_velocity=cfg requires a correction-router model")

    skip_first_step = getattr(run_cfg, "corr_skip_first_step_corrector", False)
    if not isinstance(skip_first_step, bool):
        raise ValueError("corr_skip_first_step_corrector must be a boolean")
    if skip_first_step:
        if run_cfg.model_name not in CORR_ROUTER_MODELS:
            raise ValueError(
                "corr_skip_first_step_corrector requires a correction-router model"
            )
        _, config_name = model_dict[run_cfg.model_name]
        corr_config = getattr(run_cfg, config_name).get("corr_router_config") or {}
        if corr_config.get("reference_mode", "previous") != "previous":
            raise ValueError(
                "corr_skip_first_step_corrector requires reference_mode='previous'"
            )

    separate_output = getattr(run_cfg, "corr_reference_separate_output", False)
    if not isinstance(separate_output, bool):
        raise ValueError("corr_reference_separate_output must be a boolean")
    source_ckpt_dir = getattr(run_cfg, "sample_checkpoint_dir", None)
    if separate_output and not source_ckpt_dir:
        raise ValueError("corr_reference_separate_output requires sample_checkpoint_dir")

    # Preserve YAML guide_scale_list order for deterministic multi-CFG RNG offsets.
    yaml_guide_scales = [
        float(s)
        for s in (
            getattr(run_cfg, "guide_scale_list", None)
            or [float(getattr(run_cfg, "guide_scale", 1.5))]
        )
    ]
    run_cfg._yaml_guide_scale_list = yaml_guide_scales

    if steps_override is not None:
        run_cfg.step_list_for_sample = list(steps_override)
    elif not getattr(run_cfg, "step_list_for_sample", None):
        run_cfg.step_list_for_sample = [300000, 500000]
    if any(type(step) is not int or step < 0 for step in run_cfg.step_list_for_sample):
        raise ValueError("step_list_for_sample must contain non-negative integers")

    if guide_scales_override is not None:
        run_cfg.guide_scale_list = [float(s) for s in guide_scales_override]
    else:
        run_cfg.guide_scale_list = list(yaml_guide_scales)
    if any(float(scale) < 1.0 for scale in run_cfg.guide_scale_list):
        raise ValueError("guide_scale_list values must be >= 1.0")

    candidates = custom_cfg_name_candidates or [cfg_path.stem]
    output_root = run_cfg.output_dir
    if not osp.isabs(output_root):
        output_root = str(REPO_ROOT / output_root)
    bucket_stem = resolve_bucket_stem(
        output_root,
        run_cfg.model_name,
        candidates,
        requested_steps=run_cfg.step_list_for_sample,
        has_external_checkpoint_dir=bool(source_ckpt_dir),
    )
    run_cfg.custom_cfg_name = bucket_stem
    run_cfg.output_dir = osp.join(output_root, run_cfg.model_name, bucket_stem)
    _assert_real_outputs_dir(Path(run_cfg.output_dir))

    if source_ckpt_dir:
        resolved_source = (
            source_ckpt_dir
            if osp.isabs(source_ckpt_dir)
            else str(REPO_ROOT / source_ckpt_dir)
        )
        run_cfg.sample_checkpoint_dir = resolved_source
        if separate_output:
            training_output = osp.dirname(osp.realpath(resolved_source))
            sampling_output = osp.realpath(run_cfg.output_dir)
            common = osp.commonpath([training_output, sampling_output])
            if common in (training_output, sampling_output):
                raise ValueError(
                    "corr_reference_separate_output requires a separate experiment output directory"
                )

    return run_cfg


def resolve_available_checkpoints(run_cfg) -> tuple[str, list[tuple[str, int]], list[int]]:
    """Return existing (ckpt_path, step) pairs and a list of missing steps."""
    source = getattr(run_cfg, "sample_checkpoint_dir", None)
    checkpoint_dir = source or osp.join(run_cfg.output_dir, "checkpoints")
    requested_steps = sorted(set(int(s) for s in run_cfg.step_list_for_sample))
    available: list[tuple[str, int]] = []
    missing: list[int] = []
    for step in requested_steps:
        ckpt_path = Path(checkpoint_dir) / f"ckpt_step_{step}.pth"
        if _is_nonempty_regular_file(ckpt_path):
            available.append((str(ckpt_path), step))
        else:
            missing.append(step)
    return checkpoint_dir, available, missing


def inspect_existing_stats(
    sample_folder_dir: Path,
    run_cfg,
    ckpt_step: int,
    guide_scale: float,
    target_samples: int,
) -> tuple[str, str]:
    """Check whether expert_load_stats.npz already satisfies or supersedes this backfill.

    Always evaluates the NPZ archive first so a valid 50K archive (complete or
    in-progress) is NEVER overwritten just because its companion JSON summary
    is missing, stale, or unreadable.
    """
    _assert_no_symlink_stats_files(sample_folder_dir)
    stats_path = sample_folder_dir / "expert_load_stats.npz"
    if not stats_path.exists():
        return "run", "missing"
    if not stats_path.is_file():
        return "run", "not a regular file"

    # Read raw bytes first so any NAS / filesystem OSError propagates directly
    # instead of being converted into zipfile.BadZipFile by Python's zipfile reader.
    raw_bytes = stats_path.read_bytes()
    try:
        loaded = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            return "run", "not an npz archive"
        with loaded as saved:
            meta = json.loads(str(saved["metadata"]))
            if not isinstance(meta, dict):
                return "run", "invalid metadata json"
            counts = saved["counts"]
            mask = saved["sampled_batch_mask"]
            sigmas = saved["sigmas"]
            timesteps = saved["timesteps"]
            if (
                meta.get("schema_version") != 1
                or meta.get("model_name") != run_cfg.model_name
                or int(meta.get("ckpt_step", -1)) != int(ckpt_step)
                or float(meta.get("guide_scale", -1.0)) != float(guide_scale)
                or int(meta.get("sample_steps", -1)) != int(run_cfg.sample_steps)
                or float(meta.get("sample_shift", -1.0)) != float(run_cfg.sample_shift)
                or meta.get("corr_reference_velocity")
                != getattr(run_cfg, "corr_reference_velocity", "conditional")
                or bool(meta.get("corr_skip_first_step_corrector", False))
                != bool(getattr(run_cfg, "corr_skip_first_step_corrector", False))
            ):
                return "run", "metadata mismatch"
            blocks = int(meta["num_moe_blocks"])
            experts = int(meta["num_routed_experts"])
            steps = int(meta["sample_steps"])
            batch_size = int(meta["sample_batch_size"])
            total_batches = int(meta["total_batches"])
            total_samples = int(meta["total_samples"])
            if (
                counts.dtype != np.int64
                or counts.shape != (steps, blocks, experts)
                or (counts < 0).any()
                or mask.dtype != bool
                or mask.shape != (total_batches,)
                or sigmas.shape != (steps,)
                or timesteps.shape != (steps,)
                or batch_size <= 0
                or total_samples != total_batches * batch_size
            ):
                return "run", "corrupt array shape/dtype"
            recorded_images = int(mask.sum()) * batch_size
            is_complete = bool(mask.all())
    except (AttributeError, BadZipFile, EOFError, KeyError, TypeError, ValueError, zlib.error):
        return "run", "unreadable existing archive"

    # Protect valid larger archives solely from the authoritative NPZ contents,
    # independent of whether expert_load_summary.json finished renaming.
    if is_complete and recorded_images >= target_samples:
        return "skip_complete", f"complete npz with {recorded_images} images (>= {target_samples})"
    if not is_complete and total_samples > target_samples and recorded_images > 0:
        return (
            "skip_in_progress_larger",
            f"partial larger npz ({recorded_images}/{total_samples} images); use --force to overwrite",
        )
    return "run", f"existing npz has {recorded_images}/{total_samples} images (< {target_samples})"


def _compute_batch_plan(num_samples: int, batch_size: int) -> tuple[int, int]:
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    iterations = int(math.ceil(num_samples / batch_size))
    return iterations, iterations * batch_size


def _assign_guide_scale_rng_indices(
    guide_scales: list[float], yaml_guide_scales: list[float]
) -> list[int]:
    """Assign collision-free RNG slot indices matching YAML order for known CFGs."""
    used: set[int] = set()
    next_extra = len(yaml_guide_scales)
    indices: list[int] = []
    for scale in guide_scales:
        matched = None
        for idx, candidate in enumerate(yaml_guide_scales):
            if idx not in used and math.isclose(
                float(candidate), float(scale), rel_tol=0.0, abs_tol=1e-9
            ):
                matched = idx
                break
        if matched is not None:
            used.add(matched)
            indices.append(matched)
        else:
            while next_extra in used:
                next_extra += 1
            used.add(next_extra)
            indices.append(next_extra)
            next_extra += 1
    return indices


def _publish_backfill_stats(
    sample_folder_dir: Path,
    expert_load: SampleExpertLoad,
    run_cfg,
    ckpt_step: int,
    guide_scale: float,
    scheduler,
    *,
    allow_overwrite: bool,
) -> dict | None:
    """Atomically publish backfill stats using sample_expert_load's exact schema.

    When ``allow_overwrite`` is False (target did not exist before publish), uses
    atomic ``os.link`` so an uncoordinated ``sample.py`` 50K archive landing in the
    publish window cannot be overwritten. Returns the published summary dict, or
    ``None`` if another writer created/replaced the target first.
    """
    _assert_real_outputs_dir(sample_folder_dir)
    _assert_no_symlink_stats_files(sample_folder_dir)
    counts = expert_load.local_counts().cpu().numpy()
    mask = expert_load.sampled_batch_mask.cpu().numpy().astype(bool, copy=False)
    if not mask.any():
        return None
    steps, blocks, experts = counts.shape
    meta = dict(
        schema_version=1,
        model_name=run_cfg.model_name,
        ckpt_step=int(ckpt_step),
        guide_scale=float(guide_scale),
        sample_steps=steps,
        sample_shift=run_cfg.sample_shift,
        corr_reference_velocity=getattr(run_cfg, "corr_reference_velocity", "conditional"),
        corr_skip_first_step_corrector=getattr(run_cfg, "corr_skip_first_step_corrector", False),
        num_moe_blocks=blocks,
        num_routed_experts=experts,
        top_k=expert_load.top_k,
        sample_batch_size=run_cfg.sample_batch_size,
        total_batches=len(mask),
        total_samples=len(mask) * run_cfg.sample_batch_size,
    )
    sigmas = scheduler.sigmas[:steps].cpu().numpy().astype(np.float32, copy=False)
    timesteps = scheduler.timesteps.cpu().numpy().astype(np.float32, copy=False)
    block_counts = counts.sum(axis=0)
    block_shares = _shares(block_counts)
    max_share = block_shares.max(axis=-1)
    recorded = int(mask.sum())
    summary = dict(
        **meta,
        recorded_batches=recorded,
        recorded_images=recorded * meta["sample_batch_size"],
        is_complete=bool(mask.all()),
        block_shares=block_shares.tolist(),
        block_max_share=max_share.tolist(),
        mean_max_share=float(max_share.mean()),
        active_experts_per_block=np.count_nonzero(block_counts, axis=-1).tolist(),
    )

    stats_path = sample_folder_dir / "expert_load_stats.npz"
    summary_path = sample_folder_dir / "expert_load_summary.json"
    tmp_stream = tempfile.NamedTemporaryFile(
        dir=sample_folder_dir, prefix=stats_path.name, suffix=".tmp", delete=False
    )
    tmp_path = Path(tmp_stream.name)
    try:
        with tmp_stream:
            np.savez(
                tmp_stream,
                counts=counts,
                shares=_shares(counts),
                block_counts=block_counts,
                block_shares=block_shares,
                sigmas=sigmas,
                timesteps=timesteps,
                sampled_batch_mask=mask,
                metadata=json.dumps(meta),
            )
            tmp_stream.flush()
            os.fsync(tmp_stream.fileno())
            published_stat = os.fstat(tmp_stream.fileno())
        if allow_overwrite:
            os.replace(tmp_path, stats_path)
        else:
            try:
                os.link(tmp_path, stats_path)
            except FileExistsError:
                return None
            except OSError as exc:
                if exc.errno not in _LINK_FALLBACK_ERRNOS:
                    raise
                if stats_path.exists() or stats_path.is_symlink():
                    return None
                os.replace(tmp_path, stats_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    # Only publish our JSON summary if stats_path still points to the archive we just wrote
    # (prevents pairing a newly-landed concurrent 50K NPZ with a 4K JSON summary).
    try:
        current_stat = stats_path.lstat()
    except FileNotFoundError:
        return None
    if not os.path.samestat(published_stat, current_stat):
        return None

    with _atomic_file(summary_path) as stream:
        stream.write((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    return summary


def _resolve_runtime_device(device_str: str | None) -> torch.device:
    if device_str is None:
        device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    return device


def run_backfill(
    config_path: str,
    *,
    custom_cfg_name_candidates: list[str] | None = None,
    steps_override: list[int] | None = None,
    guide_scales_override: list[float] | None = None,
    num_samples: int = DEFAULT_BACKFILL_NUM_SAMPLES,
    batch_size_override: int | None = None,
    device_str: str | None = None,
    corr_reference_velocity_override: str | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> dict:
    """Backfill expert load stats for one experiment config on a single device."""
    folder_cfg = load_experiment_config(
        config_path,
        custom_cfg_name_candidates=custom_cfg_name_candidates,
        steps_override=steps_override,
        guide_scales_override=guide_scales_override,
        corr_reference_velocity_override=corr_reference_velocity_override,
    )
    effective_batch_size = (
        int(batch_size_override)
        if batch_size_override is not None
        else int(folder_cfg.sample_batch_size)
    )
    iterations, target_samples = _compute_batch_plan(num_samples, effective_batch_size)

    checkpoint_dir, available, missing = resolve_available_checkpoints(folder_cfg)
    guide_scales = [float(s) for s in folder_cfg.guide_scale_list]
    yaml_guide_scales = list(getattr(folder_cfg, "_yaml_guide_scale_list", guide_scales))

    print(
        f"[BACKFILL] config={config_path} model={folder_cfg.model_name} "
        f"bucket={folder_cfg.custom_cfg_name} ckpt_dir={checkpoint_dir} "
        f"target_samples={target_samples} ({iterations}x{effective_batch_size})"
    )
    for step in missing:
        print(f"  [SKIP missing ckpt] step={step} ({osp.join(checkpoint_dir, f'ckpt_step_{step}.pth')})")

    report = {
        "config": str(config_path),
        "model_name": folder_cfg.model_name,
        "bucket": folder_cfg.custom_cfg_name,
        "output_dir": folder_cfg.output_dir,
        "target_samples": target_samples,
        "missing_steps": missing,
        "skipped": [],
        "completed": [],
        "dry_run_pending": [],
    }

    if not available:
        print("  [DONE] no requested checkpoints exist yet; nothing to do.")
        return report

    model_class, config_name = model_dict[folder_cfg.model_name]
    model_cfg = getattr(folder_cfg, config_name)
    latent_shape = (4, 1, folder_cfg.image_size // 8, folder_cfg.image_size // 8)
    base_prefix_guides = int(getattr(folder_cfg, "_sample_rng_prefix_guide_count", 0))
    device: torch.device | None = None

    guide_rng_indices = _assign_guide_scale_rng_indices(guide_scales, yaml_guide_scales)

    for ckpt_path, ckpt_step in available:
        pending_scales: list[tuple[int, float, Path]] = []
        for guide_rng_idx, guide_scale in zip(guide_rng_indices, guide_scales):
            folder_name = sampling_folder_name(folder_cfg, guide_scale)
            sample_folder_dir = Path(folder_cfg.output_dir) / "sample" / f"step{ckpt_step}" / folder_name
            _assert_real_outputs_dir(sample_folder_dir)
            _assert_no_symlink_stats_files(sample_folder_dir)
            if not force:
                action, reason = inspect_existing_stats(
                    sample_folder_dir, folder_cfg, ckpt_step, guide_scale, target_samples
                )
                if action != "run":
                    print(f"  [SKIP {action}] step={ckpt_step} cfg={guide_scale}: {reason}")
                    report["skipped"].append((ckpt_step, guide_scale, action, reason))
                    continue
            pending_scales.append((guide_rng_idx, guide_scale, sample_folder_dir))

        if not pending_scales:
            continue

        if dry_run:
            for _, guide_scale, sample_folder_dir in pending_scales:
                print(
                    f"  [DRY-RUN pending] step={ckpt_step} cfg={guide_scale} -> "
                    f"{sample_folder_dir / 'expert_load_stats.npz'}"
                )
                report["dry_run_pending"].append((ckpt_step, guide_scale, str(sample_folder_dir)))
            continue

        if device is None:
            device = _resolve_runtime_device(device_str)

        t_load = time.perf_counter()
        model = model_class(**model_cfg)
        if (
            getattr(folder_cfg, "corr_reference_velocity", "conditional") == "cfg"
            and not getattr(model, "is_corr_router_model", False)
        ):
            raise ValueError("corr_reference_velocity=cfg requires a correction-router model")

        checkpoint = _load_project_checkpoint(ckpt_path, map_location="cpu")
        if "ema_model_state_dict" not in checkpoint:
            raise KeyError(f"Checkpoint missing 'ema_model_state_dict': {ckpt_path}")
        strict_load = bool(getattr(folder_cfg, "sample_checkpoint_dir", None))
        missing_keys, unexpected_keys = model.load_state_dict(
            checkpoint["ema_model_state_dict"], strict=strict_load
        )
        del checkpoint
        if missing_keys or unexpected_keys:
            print(
                f"  [WARN load_state_dict] step={ckpt_step} "
                f"missing={len(missing_keys)} unexpected={len(unexpected_keys)}"
            )
        model = model.to(device).eval()
        uses_corr_reference = getattr(model, "is_corr_router_model", False)
        print(
            f"  [LOADED] step={ckpt_step} ({ckpt_path}) on {device} in {time.perf_counter() - t_load:.1f}s"
        )

        try:
            for guide_rng_idx, guide_scale, sample_folder_dir in pending_scales:
                t_start = time.perf_counter()
                run_cfg = copy.deepcopy(folder_cfg)
                run_cfg.sample_batch_size = effective_batch_size
                run_cfg.sample_folder_dir = str(sample_folder_dir)
                run_cfg.record_sample_expert_load = True

                os.makedirs(sample_folder_dir, exist_ok=True)
                expert_load = SampleExpertLoad.create(model, run_cfg, iterations)
                if expert_load is None:
                    raise RuntimeError(
                        f"Model {run_cfg.model_name} has no supported TC SparseMoeBlock for load recording"
                    )

                # Advance the RNG by guide_rng_idx * iterations so each CFG draws an
                # independent stream matching sample.py's multi-CFG ordering while
                # staying idempotent when earlier CFGs are skipped on resume.
                torch.manual_seed(run_cfg.global_seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(run_cfg.global_seed)

                prefix_batches = (base_prefix_guides + guide_rng_idx) * iterations
                inputs = _sampling_input_batches(
                    iterations,
                    effective_batch_size,
                    latent_shape,
                    run_cfg.num_classes,
                    device,
                    prefix_batches=prefix_batches,
                )
                y_null = torch.full(
                    (effective_batch_size,), run_cfg.num_classes, dtype=torch.long, device=device
                )
                autocast_ctx = (
                    amp.autocast(dtype=run_cfg.val_param_dtype)
                    if device.type == "cuda"
                    else nullcontext()
                )
                with torch.no_grad():
                    for batch_idx, (noise, y) in enumerate(inputs):
                        with autocast_ctx, grouped_moe_nograd_weight_cache():
                            denoise_latents(
                                model,
                                noise,
                                y,
                                y_null,
                                run_cfg,
                                guide_scale,
                                device,
                                uses_corr_reference,
                                expert_load=expert_load,
                            )
                        expert_load.mark_batch(batch_idx)

                if device.type == "cuda":
                    torch.cuda.synchronize(device)

                with _stats_publish_lock(sample_folder_dir):
                    allow_overwrite = force
                    if not force:
                        action, reason = inspect_existing_stats(
                            sample_folder_dir, folder_cfg, ckpt_step, guide_scale, target_samples
                        )
                        if action != "run":
                            print(
                                f"  [SKIP concurrent {action}] step={ckpt_step} cfg={guide_scale}: {reason}"
                            )
                            report["skipped"].append((ckpt_step, guide_scale, action, reason))
                            del expert_load
                            continue
                        allow_overwrite = reason != "missing"
                    scheduler_cpu = _make_sample_scheduler(run_cfg, "cpu")
                    summary = _publish_backfill_stats(
                        sample_folder_dir,
                        expert_load,
                        run_cfg,
                        ckpt_step,
                        guide_scale,
                        scheduler_cpu,
                        allow_overwrite=allow_overwrite,
                    )
                    if summary is None:
                        action, reason = inspect_existing_stats(
                            sample_folder_dir, folder_cfg, ckpt_step, guide_scale, target_samples
                        )
                        if action != "run":
                            print(
                                f"  [SKIP concurrent {action}] step={ckpt_step} cfg={guide_scale}: {reason}"
                            )
                            report["skipped"].append((ckpt_step, guide_scale, action, reason))
                            del expert_load
                            continue
                        # The raced file is smaller or unreadable; atomically replace it.
                        summary = _publish_backfill_stats(
                            sample_folder_dir,
                            expert_load,
                            run_cfg,
                            ckpt_step,
                            guide_scale,
                            scheduler_cpu,
                            allow_overwrite=True,
                        )
                        if summary is None:
                            print(
                                f"  [SKIP concurrent superseded] step={ckpt_step} cfg={guide_scale}: "
                                "archive replaced during publication"
                            )
                            report["skipped"].append(
                                (ckpt_step, guide_scale, "skip_superseded", "replaced during publication")
                            )
                            del expert_load
                            continue
                del expert_load

                elapsed = time.perf_counter() - t_start
                print(
                    f"  [SAVED] step={ckpt_step} cfg={guide_scale} "
                    f"images={summary['recorded_images']} mean_max_share={summary['mean_max_share']:.4f} "
                    f"active={summary['active_experts_per_block']} elapsed={elapsed:.1f}s "
                    f"path={sample_folder_dir / 'expert_load_stats.npz'}"
                )
                report["completed"].append((ckpt_step, guide_scale, str(sample_folder_dir)))
        finally:
            del model
            if device is not None and device.type == "cuda":
                torch.cuda.empty_cache()

    return report


def _parse_candidates(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("--custom-cfg-name must not be empty")
    return parts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Single-GPU backfill of per-step, per-block, per-expert conditional routing "
            "loads without VAE decoding or PNG writing."
        )
    )
    parser.add_argument("--config", type=str, required=True, help="Experiment YAML config path")
    parser.add_argument(
        "--custom-cfg-name",
        type=_parse_candidates,
        default=None,
        help="Optional comma-separated output bucket stem candidates (e.g. stem_v2,stem)",
    )
    parser.add_argument(
        "--steps",
        type=str_to_int_list,
        default=None,
        help="Comma-separated checkpoint steps to probe (defaults to YAML step_list_for_sample)",
    )
    parser.add_argument(
        "--guide-scales",
        type=str_to_float_list,
        default=None,
        help="Comma-separated CFG guide scales (defaults to YAML guide_scale_list)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=DEFAULT_BACKFILL_NUM_SAMPLES,
        help=(
            "Minimum number of sampled trajectories per (step, CFG), rounded up to a "
            f"multiple of batch size (default: {DEFAULT_BACKFILL_NUM_SAMPLES} = 1M tokens/step/block)"
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional sampling batch size override (folder name stays pinned to YAML)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device (default: cuda:0 if available else cpu)",
    )
    parser.add_argument(
        "--corr-reference-velocity",
        choices=("conditional", "cfg"),
        default=None,
        help="Optional override matching sample.py --corr-reference-velocity",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute and overwrite even when existing expert_load_stats.npz already satisfies target",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect buckets, checkpoints, and pending (step, CFG) pairs without running inference",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_backfill(
        args.config,
        custom_cfg_name_candidates=args.custom_cfg_name,
        steps_override=args.steps,
        guide_scales_override=args.guide_scales,
        num_samples=args.num_samples,
        batch_size_override=args.batch_size,
        device_str=args.device,
        corr_reference_velocity_override=args.corr_reference_velocity,
        force=args.force,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
