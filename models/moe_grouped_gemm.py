"""BF16 Grouped GEMM acceleration for ProMoE ``SparseMoeBlock`` (CUTLASS + Triton).

Replaces the per-expert Python loop (which issues ``E`` ``torch.where()``
GPU-CPU synchronizations and ``2E`` tiny ``Linear`` launches per MoE block)
with two fused grouped GEMM calls while preserving:
- 100% ``state_dict`` and checkpoint compatibility (uses ``self.experts`` directly),
- Zero GPU-CPU synchronizations on the hot path,
- Automatic architecture-aware backend dispatch:
  - SM9x/SM10x (H100/H800/H200/B100/B200) on PyTorch 2.9+: native CUTLASS 3.x
    ``torch._grouped_mm`` with 16-row padded layout (falling back to Triton if probe fails),
  - SM80/SM86/SM89/SM120 (A100/A800/L40S/RTX 40xx/50xx) or PyTorch 2.6+:
    custom zero-sync unpadded Triton BF16 Grouped GEMM (``models/triton_grouped_gemm.py``),
- Exact zero gradients for unused experts (DDP-safe without dummy passes),
- Automatic fallback to the legacy expert loop on CPU, FP32 / sampling,
  pre-SM80 GPUs, heterogeneous experts, hooked modules (e.g. ``FLOPsAccumulator``),
  or failed runtime probes.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import logging
import os
import threading

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import MoeMLP
from .triton_grouped_gemm import (
    is_triton_available,
    triton_grouped_mm,
    triton_grouped_mm_unchecked,
)

ENV_MOE_GROUPED_GEMM = "PROMOE_MOE_GROUPED_GEMM"
ENV_MOE_GROUPED_GEMM_BACKEND = "PROMOE_MOE_GROUPED_GEMM_BACKEND"
ENV_MOE_GROUPED_GEMM_ALLOW_SM80 = "PROMOE_MOE_GROUPED_GEMM_ALLOW_SM80_FALLBACK"
GROUP_ALIGN = 16

_VALID_BACKENDS = ("auto", "cutlass", "triton")
_CONFIGURED_ENABLED: bool | None = None
_CONFIGURED_OVERRIDE_ENV: bool = False
_OVERRIDE_LOCAL = threading.local()
_CAPABILITY_LOCK = threading.Lock()
_CAPABILITY_CACHE: dict[tuple[int, str, bool], "GroupedMmCapability"] = {}
_RUNTIME_DISPATCH_LOCK = threading.Lock()
_RUNTIME_DISPATCH_STATE: dict[int, str] = {}


@dataclass(frozen=True)
class GroupedMmCapability:
    supported: bool
    op: object | None = None
    pass_out_dtype: bool = True
    contiguous_b: bool = False
    align: int = GROUP_ALIGN
    requires_padding: bool = True
    backend: str = ""
    reason: str = ""


def resolve_moe_grouped_gemm_backend() -> str:
    """Resolve backend preference from ``PROMOE_MOE_GROUPED_GEMM_BACKEND``."""
    raw = os.environ.get(ENV_MOE_GROUPED_GEMM_BACKEND, "").strip().lower()
    if not raw:
        return "auto"
    if raw not in _VALID_BACKENDS:
        raise ValueError(
            f"{ENV_MOE_GROUPED_GEMM_BACKEND} must be one of {_VALID_BACKENDS}, got {raw!r}"
        )
    return raw


def resolve_moe_grouped_gemm_enabled(cfg=None) -> bool:
    """Resolve grouped GEMM switch from ``PROMOE_MOE_GROUPED_GEMM`` > ``cfg`` > ``True``."""
    cfg_enabled = True if cfg is None else getattr(cfg, "moe_grouped_gemm", True)
    if not isinstance(cfg_enabled, bool):
        raise ValueError(
            f"moe_grouped_gemm must be a boolean, got {cfg_enabled!r} ({type(cfg_enabled).__name__})"
        )
    env_raw = os.environ.get(ENV_MOE_GROUPED_GEMM, "").strip()
    if env_raw:
        if env_raw not in {"0", "1"}:
            raise ValueError(
                f"{ENV_MOE_GROUPED_GEMM} must be '0' or '1', got {env_raw!r}"
            )
        return env_raw == "1"
    return cfg_enabled


def set_moe_grouped_gemm_enabled(enabled: bool | None, *, override_env: bool = False) -> None:
    """Set process-wide default switch (used by ``train.py`` startup)."""
    global _CONFIGURED_ENABLED, _CONFIGURED_OVERRIDE_ENV
    if enabled is not None and not isinstance(enabled, bool):
        raise ValueError(f"enabled must be bool or None, got {enabled!r}")
    _CONFIGURED_ENABLED = enabled
    _CONFIGURED_OVERRIDE_ENV = bool(override_env) if enabled is not None else False


def is_moe_grouped_gemm_enabled() -> bool:
    """Return whether grouped GEMM is currently enabled in this thread/process."""
    override = getattr(_OVERRIDE_LOCAL, "enabled", None)
    if override is not None:
        return bool(override)
    if _CONFIGURED_OVERRIDE_ENV and _CONFIGURED_ENABLED is not None:
        return _CONFIGURED_ENABLED
    env_raw = os.environ.get(ENV_MOE_GROUPED_GEMM, "").strip()
    if env_raw:
        if env_raw not in {"0", "1"}:
            raise ValueError(
                f"{ENV_MOE_GROUPED_GEMM} must be '0' or '1', got {env_raw!r}"
            )
        return env_raw == "1"
    if _CONFIGURED_ENABLED is not None:
        return _CONFIGURED_ENABLED
    return True


@contextlib.contextmanager
def moe_grouped_gemm_override(enabled: bool):
    """Temporarily override grouped GEMM enablement in the current thread."""
    prev = getattr(_OVERRIDE_LOCAL, "enabled", None)
    _OVERRIDE_LOCAL.enabled = bool(enabled)
    try:
        yield
    finally:
        _OVERRIDE_LOCAL.enabled = prev


def _get_grouped_mm_op():
    op = getattr(F, "grouped_mm", None)
    if op is None:
        op = getattr(torch, "_grouped_mm", None)
    return op


def clear_capability_cache() -> None:
    with _CAPABILITY_LOCK:
        _CAPABILITY_CACHE.clear()
    with _RUNTIME_DISPATCH_LOCK:
        _RUNTIME_DISPATCH_STATE.clear()


def _record_runtime_dispatch(device: torch.device, status: str) -> None:
    """Record the latest actual non-override MoE dispatch status for ``device``."""
    if getattr(_OVERRIDE_LOCAL, "enabled", None) is not None:
        return
    if device.type != "cuda":
        return
    if device.index is None:
        if not torch.cuda.is_initialized():
            return
        dev_idx = int(torch.cuda.current_device())
    else:
        dev_idx = int(device.index)
    with _RUNTIME_DISPATCH_LOCK:
        _RUNTIME_DISPATCH_STATE[dev_idx] = status


def get_cached_grouped_gemm_status(device: torch.device | None = None) -> str:
    """Return the actual last-executed MoE GEMM backend on ``device`` (zero sync/probe).

    Reflects real MoE block dispatches recorded by ``can_use_grouped_gemm`` rather
    than startup probe capability alone, so dense models or non-dispatched paths
    report ``"none"`` instead of falsely claiming a grouped GEMM backend.
    """
    if not is_moe_grouped_gemm_enabled():
        return "off"
    if device is None:
        return "cpu"
    resolved = device if isinstance(device, torch.device) else torch.device(device)
    if resolved.type != "cuda":
        return "cpu"
    if resolved.index is None:
        if not torch.cuda.is_initialized():
            return "none"
        dev_idx = int(torch.cuda.current_device())
    else:
        dev_idx = int(resolved.index)
    with _RUNTIME_DISPATCH_LOCK:
        return _RUNTIME_DISPATCH_STATE.get(dev_idx, "none")


def _compute_unpadded_group_offs(
    sorted_expert_ids: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Compute zero-sync int32 cumulative ``offs`` without row padding.

    Uses ``torch.searchsorted`` on already-sorted expert IDs (avoiding CUDA
    ``torch.bincount``'s ``aminmax().item()`` GPU-CPU sync). Empty experts have
    ``offs[g] == prev`` (zero length) and ``offs[-1] == sorted_expert_ids.numel()``.
    """
    boundaries = torch.arange(
        1, num_experts + 1, device=sorted_expert_ids.device, dtype=sorted_expert_ids.dtype
    )
    return torch.searchsorted(sorted_expert_ids, boundaries).to(torch.int32)


def _compute_padded_group_layout(
    sorted_expert_ids: torch.Tensor,
    num_experts: int,
    m_total: int,
    align: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute zero-sync padded destination indices and int32 cumulative ``offs``.

    Uses ``torch.searchsorted`` on the already-sorted expert IDs instead of
    ``torch.bincount`` (which triggers a CUDA ``aminmax().item()`` GPU-CPU sync).
    Every expert group is padded to a non-empty multiple of ``align`` and
    ``offs[-1] == m_cap`` holds identically.
    """
    device = sorted_expert_ids.device
    boundaries = torch.arange(1, num_experts + 1, device=device, dtype=sorted_expert_ids.dtype)
    raw_ends = torch.searchsorted(sorted_expert_ids, boundaries)
    raw_starts = F.pad(raw_ends[:-1], (1, 0)) if num_experts > 1 else raw_ends.new_zeros(1)
    counts = raw_ends - raw_starts

    padded_counts = torch.clamp(((counts + (align - 1)) // align) * align, min=align)
    m_cap = ((m_total + num_experts * align + align - 1) // align) * align
    pad_ends = torch.cumsum(padded_counts, dim=0)
    pad_starts = pad_ends - padded_counts

    sorted_pos = torch.arange(m_total, device=device, dtype=torch.long)
    dst_pos = sorted_pos - raw_starts[sorted_expert_ids] + pad_starts[sorted_expert_ids]

    offs = pad_ends.to(torch.int32)
    if num_experts == 1:
        offs = torch.full((1,), m_cap, device=device, dtype=torch.int32)
    else:
        offs = torch.cat([offs[:-1], offs.new_full((1,), m_cap)])
    return dst_pos, offs, m_cap


def _build_probe_reference(
    device: torch.device,
    counts_list: list[int],
    k_dim: int,
    n_dim: int,
):
    num_experts = len(counts_list)
    m_total = sum(counts_list)
    gen = torch.Generator(device=device).manual_seed(20261208)
    x_ref = torch.randn(
        (m_total, k_dim), device=device, dtype=torch.bfloat16, generator=gen
    ).requires_grad_(True)
    w_ref = torch.randn(
        (num_experts, n_dim, k_dim), device=device, dtype=torch.bfloat16, generator=gen
    ).requires_grad_(True)
    grad_out = torch.randn(
        (m_total, n_dim), device=device, dtype=torch.bfloat16, generator=gen
    )
    ref_parts = []
    cursor = 0
    for eid, cnt in enumerate(counts_list):
        if cnt > 0:
            ref_parts.append(F.linear(x_ref[cursor:cursor + cnt], w_ref[eid]))
            cursor += cnt
    y_ref = torch.cat(ref_parts, dim=0)
    (y_ref.float() * grad_out.float()).sum().backward()
    return x_ref, w_ref, grad_out, y_ref


def _check_probe_outputs(
    y_g: torch.Tensor,
    x_g: torch.Tensor,
    w_g: torch.Tensor,
    y_ref: torch.Tensor,
    x_ref: torch.Tensor,
    w_ref: torch.Tensor,
) -> str | None:
    if (
        not torch.isfinite(y_g).all()
        or x_g.grad is None
        or w_g.grad is None
        or not torch.isfinite(x_g.grad).all()
        or not torch.isfinite(w_g.grad).all()
    ):
        return "non-finite output or gradient during probe"
    # Zero-token expert (eid=1) must receive exact zero weight gradient.
    if not bool(torch.all(w_g.grad[1] == 0)):
        return "non-zero gradient leaked into zero-token expert"
    def _rel_l2_ok(actual: torch.Tensor, ref: torch.Tensor, max_rel_l2: float = 5e-2) -> bool:
        ref_f = ref.float()
        act_f = actual.float()
        ref_norm = float(ref_f.norm().item())
        if ref_norm == 0.0:
            return bool(torch.all(act_f == 0))
        rel_l2 = float((act_f - ref_f).norm().item()) / ref_norm
        return rel_l2 <= max_rel_l2

    if (
        not _rel_l2_ok(y_g, y_ref)
        or not _rel_l2_ok(x_g.grad, x_ref.grad)
        or not _rel_l2_ok(w_g.grad[0], w_ref.grad[0])
        or not _rel_l2_ok(w_g.grad[2], w_ref.grad[2])
        or not _rel_l2_ok(w_g.grad[3], w_ref.grad[3])
        or not torch.allclose(y_g.float(), y_ref.float(), rtol=5e-2, atol=5e-2)
        or not torch.allclose(x_g.grad.float(), x_ref.grad.float(), rtol=5e-2, atol=5e-2)
        or not torch.allclose(w_g.grad[0].float(), w_ref.grad[0].float(), rtol=5e-2, atol=5e-2)
        or not torch.allclose(w_g.grad[2].float(), w_ref.grad[2].float(), rtol=5e-2, atol=5e-2)
        or not torch.allclose(w_g.grad[3].float(), w_ref.grad[3].float(), rtol=5e-2, atol=5e-2)
    ):
        return "numerical mismatch vs F.linear reference"
    return None


def _probe_cutlass_on_device(
    device: torch.device,
    major: int,
    minor: int,
    *,
    allow_sm80: bool,
) -> GroupedMmCapability:
    op = _get_grouped_mm_op()
    if op is None:
        return GroupedMmCapability(
            supported=False,
            reason=f"cutlass: grouped_mm operator unavailable in PyTorch {torch.__version__}",
        )
    # PyTorch 2.9's native fused zero-sync BF16 grouped GEMM kernel
    # (at::cuda::detail::bf16bf16_grouped_mm in Blas.cpp) only dispatches on
    # SM9x (Hopper) and SM10x (Blackwell datacenter). On SM80 (A100) and SM120
    # (RTX 50xx), _grouped_mm routes to _grouped_mm_fallback which copies
    # offsets to CPU and loops mm_out.
    if not allow_sm80 and major not in (9, 10):
        return GroupedMmCapability(
            supported=False,
            reason=(
                f"cutlass: SM{major}{minor} is not in native PyTorch 2.9 bf16 _grouped_mm "
                "architectures (SM9x Hopper / SM10x Blackwell)"
            ),
        )

    counts_list = [5, 0, 17, 10]
    num_experts = len(counts_list)
    k_dim = 64
    n_dim = 128
    align = GROUP_ALIGN
    m_total = sum(counts_list)

    last_error = "unknown error"
    probe_variants = (
        (False, True),
        (False, False),
        (True, True),
        (True, False),
    )
    try:
        with (
            torch.cuda.device(device),
            torch.inference_mode(False),
            torch.enable_grad(),
            torch.amp.autocast(device_type="cuda", enabled=False),
        ):
            for contiguous_b, pass_out_dtype in probe_variants:
                try:
                    x_ref, w_ref, grad_out, y_ref = _build_probe_reference(
                        device, counts_list, k_dim, n_dim
                    )
                    x_g = x_ref.detach().clone().requires_grad_(True)
                    w_g = w_ref.detach().clone().requires_grad_(True)
                    expert_ids = torch.tensor(
                        [eid for eid, cnt in enumerate(counts_list) for _ in range(cnt)],
                        device=device,
                        dtype=torch.long,
                    )
                    dst_pos, offs, probe_m_cap = _compute_padded_group_layout(
                        expert_ids, num_experts, m_total, align
                    )

                    padded_x = torch.zeros((probe_m_cap, k_dim), device=device, dtype=torch.bfloat16).index_put(
                        (dst_pos,), x_g
                    )
                    mat_b = w_g.transpose(-2, -1)
                    if contiguous_b:
                        mat_b = mat_b.contiguous()
                    if pass_out_dtype:
                        y_pad = op(padded_x, mat_b, offs=offs, out_dtype=torch.bfloat16)
                    else:
                        y_pad = op(padded_x, mat_b, offs=offs)
                    y_g = y_pad[dst_pos]
                    (y_g.float() * grad_out.float()).sum().backward()

                    err = _check_probe_outputs(y_g, x_g, w_g, y_ref, x_ref, w_ref)
                    if err is not None:
                        last_error = err
                        continue

                    gpu_name = torch.cuda.get_device_name(device)
                    return GroupedMmCapability(
                        supported=True,
                        op=op,
                        pass_out_dtype=pass_out_dtype,
                        contiguous_b=contiguous_b,
                        align=align,
                        requires_padding=True,
                        backend="cutlass",
                        reason=(
                            f"[cutlass] {gpu_name} (SM{major}{minor}, bf16, align={align}, "
                            f"out_dtype={pass_out_dtype}, contiguous_b={contiguous_b})"
                        ),
                    )
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    continue
    except Exception as exc:
        last_error = f"{type(exc).__name__}: {exc}"

    return GroupedMmCapability(supported=False, reason=f"cutlass probe failed ({last_error})")


def _probe_triton_on_device(
    device: torch.device,
    major: int,
    minor: int,
) -> GroupedMmCapability:
    if not is_triton_available():
        return GroupedMmCapability(supported=False, reason="triton: package unavailable")

    counts_list = [5, 0, 17, 10]
    num_experts = len(counts_list)
    k_dim = 64
    n_dim = 128

    try:
        with (
            torch.cuda.device(device),
            torch.inference_mode(False),
            torch.enable_grad(),
            torch.amp.autocast(device_type="cuda", enabled=False),
        ):
            x_ref, w_ref, grad_out, y_ref = _build_probe_reference(
                device, counts_list, k_dim, n_dim
            )
            x_g = x_ref.detach().clone().requires_grad_(True)
            w_g = w_ref.detach().clone().requires_grad_(True)
            expert_ids = torch.tensor(
                [eid for eid, cnt in enumerate(counts_list) for _ in range(cnt)],
                device=device,
                dtype=torch.long,
            )
            offs = _compute_unpadded_group_offs(expert_ids, num_experts)
            mat_b = w_g.transpose(-2, -1)
            y_g = triton_grouped_mm_unchecked(x_g, mat_b, offs=offs, out_dtype=torch.bfloat16)
            (y_g.float() * grad_out.float()).sum().backward()

            err = _check_probe_outputs(y_g, x_g, w_g, y_ref, x_ref, w_ref)
            if err is not None:
                return GroupedMmCapability(supported=False, reason=f"triton probe failed ({err})")

            gpu_name = torch.cuda.get_device_name(device)
            return GroupedMmCapability(
                supported=True,
                op=triton_grouped_mm_unchecked,
                pass_out_dtype=True,
                contiguous_b=False,
                align=1,
                requires_padding=False,
                backend="triton",
                reason=f"[triton] {gpu_name} (SM{major}{minor}, bf16, unpadded)",
            )
    except Exception as exc:
        return GroupedMmCapability(
            supported=False,
            reason=f"triton probe failed ({type(exc).__name__}: {exc})",
        )


def _probe_grouped_mm_on_device(
    device: torch.device,
    *,
    backend_pref: str | None = None,
    allow_sm80: bool | None = None,
) -> GroupedMmCapability:
    resolved_backend = resolve_moe_grouped_gemm_backend() if backend_pref is None else backend_pref
    if device.type != "cuda" or not torch.cuda.is_available():
        return GroupedMmCapability(supported=False, reason="non-CUDA device")

    try:
        dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
        resolved_device = torch.device("cuda", dev_idx)
        major, minor = torch.cuda.get_device_capability(resolved_device)
    except Exception as exc:
        return GroupedMmCapability(
            supported=False,
            reason=f"could not query CUDA capability ({type(exc).__name__}: {exc})",
        )
    if (major, minor) < (8, 0):
        return GroupedMmCapability(
            supported=False,
            reason=f"SM{major}{minor} < SM80 (BF16 grouped GEMM requires SM80+)",
        )

    resolved_allow_sm80 = (
        os.environ.get(ENV_MOE_GROUPED_GEMM_ALLOW_SM80, "0").strip() == "1"
        if allow_sm80 is None
        else bool(allow_sm80)
    )
    if resolved_backend == "cutlass":
        return _probe_cutlass_on_device(
            resolved_device, major, minor, allow_sm80=resolved_allow_sm80
        )
    if resolved_backend == "triton":
        return _probe_triton_on_device(resolved_device, major, minor)

    # Auto mode:
    # - SM9x/SM10x (H100/H800/H200/B100/B200): prefer native CUTLASS 3.x _grouped_mm
    #   on PyTorch 2.9+, falling back to Triton if unavailable or probe fails.
    # - SM80/SM86/SM89/SM120 (A100/A800/L40S/RTX 40xx/50xx): prefer zero-sync Triton
    #   grouped GEMM (never silently selecting PyTorch 2.9's CPU-sync SM80 fallback).
    reasons: list[str] = []
    if major in (9, 10):
        cutlass_cap = _probe_cutlass_on_device(resolved_device, major, minor, allow_sm80=False)
        if cutlass_cap.supported:
            return cutlass_cap
        reasons.append(cutlass_cap.reason)
        triton_cap = _probe_triton_on_device(resolved_device, major, minor)
        if triton_cap.supported:
            return triton_cap
        reasons.append(triton_cap.reason)
    else:
        triton_cap = _probe_triton_on_device(resolved_device, major, minor)
        if triton_cap.supported:
            return triton_cap
        reasons.append(triton_cap.reason)
        if resolved_allow_sm80:
            cutlass_cap = _probe_cutlass_on_device(resolved_device, major, minor, allow_sm80=True)
            if cutlass_cap.supported:
                return cutlass_cap
            reasons.append(cutlass_cap.reason)

    return GroupedMmCapability(supported=False, reason="; ".join(reasons))


def probe_grouped_mm_support(device: torch.device, *, force: bool = False) -> GroupedMmCapability:
    """Probe and cache BF16 grouped GEMM forward+backward support on ``device``."""
    backend_pref = resolve_moe_grouped_gemm_backend()
    if device.type != "cuda" or not torch.cuda.is_available():
        return GroupedMmCapability(supported=False, reason="non-CUDA device")
    try:
        dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    except Exception as exc:
        return GroupedMmCapability(
            supported=False,
            reason=f"could not resolve CUDA device ({type(exc).__name__}: {exc})",
        )
    resolved_device = torch.device("cuda", dev_idx)
    allow_sm80 = os.environ.get(ENV_MOE_GROUPED_GEMM_ALLOW_SM80, "0").strip() == "1"
    cache_key = (dev_idx, backend_pref, allow_sm80)
    if not force:
        with _CAPABILITY_LOCK:
            cached = _CAPABILITY_CACHE.get(cache_key)
        if cached is not None:
            return cached

    cap = _probe_grouped_mm_on_device(
        resolved_device,
        backend_pref=backend_pref,
        allow_sm80=allow_sm80,
    )
    with _CAPABILITY_LOCK:
        _CAPABILITY_CACHE[cache_key] = cap
    if cap.supported:
        logging.info("MoE Grouped GEMM ENABLED on cuda:%d: %s", dev_idx, cap.reason)
    else:
        logging.info(
            "MoE Grouped GEMM fallback to legacy expert loop on cuda:%d: %s",
            dev_idx,
            cap.reason,
        )
    return cap


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
    )


def experts_are_homogeneous_moe_mlp(experts: nn.ModuleList, device: torch.device) -> bool:
    """Return True iff every expert is a plain, hook-free, identically shaped ``MoeMLP``."""
    if len(experts) < 2:
        return False
    first = experts[0]
    if type(first) is not MoeMLP or _has_hooks(first):
        return False
    if not isinstance(first.up_proj, nn.Linear) or not isinstance(first.down_proj, nn.Linear):
        return False
    if _has_hooks(first.up_proj) or _has_hooks(first.down_proj) or _has_hooks(first.act_fn):
        return False

    h_dim = first.up_proj.in_features
    i_dim = first.up_proj.out_features
    # BF16 grouped GEMM kernels require 16-byte (8-element) alignment on K and N.
    if h_dim % 8 != 0 or i_dim % 8 != 0:
        return False
    if first.down_proj.in_features != i_dim or first.down_proj.out_features != h_dim:
        return False
    has_up_bias = first.up_proj.bias is not None
    has_down_bias = first.down_proj.bias is not None
    act_type = type(first.act_fn)
    act_approx = getattr(first.act_fn, "approximate", None)

    for expert in experts:
        if type(expert) is not MoeMLP or _has_hooks(expert):
            return False
        if not isinstance(expert.up_proj, nn.Linear) or not isinstance(expert.down_proj, nn.Linear):
            return False
        if _has_hooks(expert.up_proj) or _has_hooks(expert.down_proj) or _has_hooks(expert.act_fn):
            return False
        if (
            expert.up_proj.in_features != h_dim
            or expert.up_proj.out_features != i_dim
            or expert.down_proj.in_features != i_dim
            or expert.down_proj.out_features != h_dim
            or (expert.up_proj.bias is not None) != has_up_bias
            or (expert.down_proj.bias is not None) != has_down_bias
            or type(expert.act_fn) is not act_type
            or getattr(expert.act_fn, "approximate", None) != act_approx
            or expert.up_proj.weight.device != device
            or expert.down_proj.weight.device != device
        ):
            return False
    return True


def _is_bf16_active(hidden_states: torch.Tensor) -> bool:
    if hidden_states.dtype == torch.bfloat16:
        return True
    if hidden_states.is_cuda:
        try:
            if torch.is_autocast_enabled("cuda"):
                return torch.get_autocast_dtype("cuda") == torch.bfloat16
        except TypeError:
            if torch.is_autocast_enabled():
                return torch.get_autocast_gpu_dtype() == torch.bfloat16
    return False


def can_use_grouped_gemm(
    experts: nn.ModuleList,
    hidden_states: torch.Tensor,
) -> tuple[bool, GroupedMmCapability | None]:
    """Return ``(use_grouped, capability)`` for ``SparseMoeBlock.forward``."""
    is_cuda = hidden_states.is_cuda
    if not is_moe_grouped_gemm_enabled():
        if is_cuda:
            _record_runtime_dispatch(hidden_states.device, "off")
        return False, None
    if not is_cuda or hidden_states.numel() == 0:
        return False, None
    if not _is_bf16_active(hidden_states):
        _record_runtime_dispatch(hidden_states.device, "fp32")
        return False, None
    if not experts_are_homogeneous_moe_mlp(experts, hidden_states.device):
        _record_runtime_dispatch(hidden_states.device, "fallback")
        return False, None
    cap = probe_grouped_mm_support(hidden_states.device)
    if not cap.supported or cap.op is None:
        _record_runtime_dispatch(hidden_states.device, "fallback")
        return False, None
    _record_runtime_dispatch(hidden_states.device, cap.backend or "enabled")
    return True, cap


def grouped_moe_mlp_forward(
    experts: nn.ModuleList,
    flat_input: torch.Tensor,
    flat_indices: torch.Tensor,
    flat_weights: torch.Tensor,
    *,
    top_k: int,
    grouped_mm_fn,
    pass_out_dtype: bool = True,
    contiguous_b: bool = False,
    align: int = GROUP_ALIGN,
    requires_padding: bool = True,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Execute homogeneous ``MoeMLP`` experts via two fused grouped GEMMs.

    When ``requires_padding=True`` (CUTLASS ``torch._grouped_mm``), scatters
    sorted tokens into non-empty ``align``-row padded blocks. When
    ``requires_padding=False`` (Triton grouped GEMM), runs directly on contiguous
    sorted tokens with zero padding scatter/gather overhead.

    Returns a ``float32`` tensor of shape ``[total_tokens, hidden_dim]`` matching
    the legacy ``SparseMoeBlock`` loop's exact semantics and output dtype.
    """
    total_tokens, hidden_dim = flat_input.shape
    num_experts = len(experts)
    device = flat_input.device
    m_total = total_tokens * top_k
    if m_total == 0:
        return torch.zeros((total_tokens, hidden_dim), device=device, dtype=torch.float32)

    flat_expert_ids = flat_indices.reshape(-1)
    flat_gate_weights = flat_weights.reshape(-1)
    if top_k == 1:
        order = torch.argsort(flat_expert_ids)
        sorted_token_ids = order
    else:
        flat_token_ids = torch.arange(total_tokens, device=device).repeat_interleave(top_k)
        order = torch.argsort(flat_expert_ids)
        sorted_token_ids = flat_token_ids[order]
    sorted_expert_ids = flat_expert_ids[order]
    sorted_weights = flat_gate_weights[order]

    # Pure-GPU zero-sync group offsets (uses searchsorted, never CUDA bincount).
    if requires_padding:
        dst_pos, offs, m_cap = _compute_padded_group_layout(
            sorted_expert_ids, num_experts, m_total, align
        )
    else:
        dst_pos = None
        m_cap = m_total
        offs = _compute_unpadded_group_offs(sorted_expert_ids, num_experts)

    has_up_bias = experts[0].up_proj.bias is not None
    has_down_bias = experts[0].down_proj.bias is not None
    act_fn = experts[0].act_fn
    intermediate_size = experts[0].up_proj.out_features

    # Run grouped GEMMs explicitly in compute_dtype with autocast disabled to avoid
    # PyTorch _grouped_mm autocast dtype-mismatch issues (PyTorch #174763).
    with torch.amp.autocast(device_type=device.type, enabled=False):
        up_w = torch.stack([e.up_proj.weight for e in experts], dim=0).to(compute_dtype)
        down_w = torch.stack([e.down_proj.weight for e in experts], dim=0).to(compute_dtype)
        # Keep bias additions in float32 so IndexBackward accumulates bias gradients
        # across thousands of tokens in float32 (matching cuBLAS/F.linear precision).
        up_b = (
            torch.stack([e.up_proj.bias for e in experts], dim=0).float()
            if has_up_bias
            else None
        )
        down_b = (
            torch.stack([e.down_proj.bias for e in experts], dim=0).float()
            if has_down_bias
            else None
        )
        up_mat_b = up_w.transpose(-2, -1)
        down_mat_b = down_w.transpose(-2, -1)
        if contiguous_b:
            up_mat_b = up_mat_b.contiguous()
            down_mat_b = down_mat_b.contiguous()

        sorted_x = flat_input[sorted_token_ids].to(compute_dtype)
        if requires_padding:
            mm_in_up = torch.zeros((m_cap, hidden_dim), device=device, dtype=compute_dtype).index_put(
                (dst_pos,), sorted_x
            )
        else:
            mm_in_up = sorted_x

        if pass_out_dtype:
            h = grouped_mm_fn(mm_in_up, up_mat_b, offs=offs, out_dtype=compute_dtype)
        else:
            h = grouped_mm_fn(mm_in_up, up_mat_b, offs=offs)
        h_real = h[dst_pos].float() if requires_padding else h.float()
        if up_b is not None:
            h_real = h_real + up_b[sorted_expert_ids]
        h_real = act_fn(h_real).to(compute_dtype)

        if requires_padding:
            mm_in_down = torch.zeros((m_cap, intermediate_size), device=device, dtype=compute_dtype).index_put(
                (dst_pos,), h_real
            )
        else:
            mm_in_down = h_real

        if pass_out_dtype:
            y = grouped_mm_fn(mm_in_down, down_mat_b, offs=offs, out_dtype=compute_dtype)
        else:
            y = grouped_mm_fn(mm_in_down, down_mat_b, offs=offs)
        y_real = y[dst_pos].float() if requires_padding else y.float()
        if down_b is not None:
            y_real = y_real + down_b[sorted_expert_ids]

    weighted_output = y_real * sorted_weights.float().unsqueeze(1)
    # Unpermute via 1-to-1 permutation ``order`` (zero atomic races) and reduce
    # across top_k in deterministic order.
    unsorted_output = torch.zeros(
        (m_total, hidden_dim), device=device, dtype=torch.float32
    ).index_put((order,), weighted_output)
    if top_k == 1:
        return unsorted_output
    return unsorted_output.view(total_tokens, top_k, hidden_dim).sum(dim=1)
