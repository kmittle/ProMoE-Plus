"""Conditional routing counts collected during sampling, reduced once per checkpoint and CFG."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np
import torch
import torch.distributed as dist

from models.models_ProMoE_TC import SparseMoeBlock, _SAMPLE_LOAD_SLOTS
from models.models_ProMoE_TC_expert_contra import SparseMoeBlock as ExpertContraBlock
from models.models_ProMoE_TC_hetero_expert import SparseMoeBlock as HeteroBlock
from models.models_ProMoE_TC_hetero_expert_repa_dyna import SparseMoeBlock as HeteroRepaBlock


@dataclass
class _BlockSlot:
    offsets: torch.Tensor
    counts: torch.Tensor
    one: torch.Tensor
    num_experts: int

    def add_indices(self, ids):
        if ids.is_cuda:
            # CUDA bincount reads the maximum ID on the host even with minlength.
            # The extra bin absorbs the uncond ID without a variable-size gather.
            self.counts.scatter_add_(0, ids, self.one.expand_as(ids))
        else:
            n = self.offsets.numel()
            self.counts[:n].add_(torch.bincount(ids, minlength=self.num_experts)[:n])


class SampleExpertLoad:
    """One rank's device buffers. Only shared TC dispatchers opt into recording."""

    @classmethod
    def create(cls, model, cfg, total_batches):
        enabled = getattr(cfg, "record_sample_expert_load", True)
        if not isinstance(enabled, bool):
            raise ValueError("record_sample_expert_load must be a boolean")
        if not enabled or model.training:
            return None
        types = (SparseMoeBlock, ExpertContraBlock, HeteroBlock, HeteroRepaBlock)
        blocks = [m for m in model.modules() if isinstance(m, types)]
        return cls(blocks, cfg.sample_steps, total_batches) if blocks else None

    def __init__(self, blocks, sample_steps, total_batches):
        first = blocks[0]
        n = first.num_routed_experts
        self.top_k = first.top_k
        if any((b.num_routed_experts, b.top_k) != (n, self.top_k) for b in blocks):
            raise ValueError("Sample expert loads require uniform num_routed_experts and top_k")
        device = first.cluster_centers.device
        self.offs_buf = torch.zeros((sample_steps, len(blocks), n), dtype=torch.int64, device=device)
        counts = torch.zeros((sample_steps, len(blocks), n + 1), dtype=torch.int64, device=device)
        self.counts_buf = counts[..., :n]
        self.sampled_batch_mask = torch.zeros(total_batches, dtype=torch.bool, device=device)
        one = torch.ones((), dtype=torch.int64, device=device)
        # Prebind views once. Switching steps only swaps the context-local mapping.
        self._slots = [
            {b: _BlockSlot(offsets[j], rows[j], one, b.num_experts) for j, b in enumerate(blocks)}
            for offsets, rows in zip(self.offs_buf, counts)
        ]

    @contextmanager
    def conditional_step(self, step):
        token = _SAMPLE_LOAD_SLOTS.set(self._slots[step])
        try:
            yield
        finally:
            _SAMPLE_LOAD_SLOTS.reset(token)

    def mark_batch(self, global_index):
        self.sampled_batch_mask[global_index].fill_(True)

    def local_counts(self):
        # First differences commute with summing batches. The first bin already
        # has its exact count, even when different batches used different paths.
        counts = self.counts_buf + self.offs_buf
        counts[..., 1:].sub_(self.offs_buf[..., :-1])
        return counts

    def finish(self, cfg, ckpt_step, guide_scale, scheduler):
        """Called by every rank, including ranks that skipped all batches."""
        counts = self.local_counts()
        packed = torch.cat((counts.flatten(), self.sampled_batch_mask.long()))
        if dist.is_initialized():
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            if dist.get_rank() != 0:
                return
        result = packed.cpu().numpy()
        mask = result[counts.numel():].astype(bool)
        if not mask.any():
            return
        totals = result[:counts.numel()].reshape(counts.shape)
        steps, blocks, experts = totals.shape
        meta = dict(
            schema_version=1, model_name=cfg.model_name, ckpt_step=int(ckpt_step),
            guide_scale=float(guide_scale), sample_steps=steps, sample_shift=cfg.sample_shift,
            corr_reference_velocity=getattr(cfg, "corr_reference_velocity", "conditional"),
            corr_skip_first_step_corrector=getattr(cfg, "corr_skip_first_step_corrector", False),
            num_moe_blocks=blocks, num_routed_experts=experts, top_k=self.top_k,
            sample_batch_size=cfg.sample_batch_size, total_batches=len(mask),
            total_samples=len(mask) * cfg.sample_batch_size,
        )
        sigmas = scheduler.sigmas[:steps].cpu().numpy().astype(np.float32, copy=False)
        timesteps = scheduler.timesteps.cpu().numpy().astype(np.float32, copy=False)
        _save(Path(cfg.sample_folder_dir), totals, mask, meta, sigmas, timesteps)


def _merge_previous(path, counts, mask, meta, sigmas, timesteps):
    if not path.exists():
        return
    try:
        with np.load(path, allow_pickle=False) as old:
            if (json.loads(str(old["metadata"])) != meta
                    or not np.array_equal(old["sigmas"], sigmas)
                    or not np.array_equal(old["timesteps"], timesteps)):
                return
            previous_mask = old["sampled_batch_mask"]
            if previous_mask.dtype != bool or previous_mask.shape != mask.shape or (mask & previous_mask).any():
                return
            previous = old["counts"]
            if previous.dtype != np.int64 or previous.shape != counts.shape or (previous < 0).any():
                return
    except (BadZipFile, EOFError, KeyError, ValueError):
        # An unreadable or incompatible archive cannot contribute known batches.
        return
    counts += previous
    mask |= previous_mask


def _shares(counts):
    total = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, total, out=np.zeros(counts.shape, dtype=np.float32), where=total != 0)


@contextmanager
def _atomic_file(path):
    stream = tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp", delete=False)
    try:
        with stream:
            yield stream
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def _save(directory, counts, mask, meta, sigmas, timesteps):
    repo_root = Path(__file__).resolve().parent
    outputs_root = repo_root / "outputs"
    resolved_root = outputs_root.resolve()
    resolved_dir = directory.resolve()
    if outputs_root.is_symlink() or resolved_root not in resolved_dir.parents:
        raise ValueError(f"Expected a real sample folder under {resolved_root}: {directory}")
    # Reject symlinks at or below outputs/ while allowing symlinks above the repo root.
    cursor = directory if directory.is_absolute() else Path.cwd() / directory
    while cursor != cursor.parent:
        if cursor.is_symlink():
            raise ValueError(f"Expected a real sample folder under {resolved_root}: {directory}")
        if cursor.resolve() == resolved_root:
            break
        cursor = cursor.parent
    path = directory / "expert_load_stats.npz"
    summary_path = directory / "expert_load_summary.json"
    if path.is_symlink() or summary_path.is_symlink():
        raise ValueError(f"Expected real sample load files under {resolved_root}: {directory}")
    _merge_previous(path, counts, mask, meta, sigmas, timesteps)
    block_counts = counts.sum(axis=0)
    block_shares = _shares(block_counts)
    max_share = block_shares.max(axis=-1)
    recorded = int(mask.sum())
    summary = dict(
        **meta, recorded_batches=recorded, recorded_images=recorded * meta["sample_batch_size"],
        is_complete=bool(mask.all()), block_shares=block_shares.tolist(),
        block_max_share=max_share.tolist(), mean_max_share=float(max_share.mean()),
        active_experts_per_block=np.count_nonzero(block_counts, axis=-1).tolist(),
    )
    # Embed the merge contract so an interruption between the two renames
    # cannot pair a new archive with stale metadata from the previous JSON.
    with _atomic_file(path) as stream:
        np.savez(stream, counts=counts, shares=_shares(counts), block_counts=block_counts,
                 block_shares=block_shares, sigmas=sigmas, timesteps=timesteps,
                 sampled_batch_mask=mask, metadata=json.dumps(meta))
    with _atomic_file(summary_path) as stream:
        stream.write((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
