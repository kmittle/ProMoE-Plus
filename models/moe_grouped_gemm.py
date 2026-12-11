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
import functools
import os
import threading
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.utils._python_dispatch import _get_current_dispatch_mode
except Exception:  # pragma: no cover
    _get_current_dispatch_mode = None

_ARE_FUNCTORCH_TRANSFORMS_ACTIVE = getattr(torch._C, "_are_functorch_transforms_active", None)
_IS_FUNCTIONAL_TENSOR = getattr(torch, "_is_functional_tensor", None)
_IS_TORCH_FUNCTION_MODE_ENABLED = getattr(torch._C, "_is_torch_function_mode_enabled", None)

from .modules import MoeMLP, cache_linear_gelu_weights
from .triton_grouped_gemm import (
    _is_triton_interpret,
    is_triton_available,
    triton_grouped_mm,
    triton_grouped_mm_unchecked,
    triton_moe_down,
    triton_moe_up,
)

from .triton_moe_bridge import (
    gather_cast_expert_rows, padded_bias_gelu, project_padded_experts, unpad_bias_weight_unpermute,
)
from .triton_dit_kernels import fused_gated_residual_add

ENV_MOE_GROUPED_GEMM = "PROMOE_MOE_GROUPED_GEMM"
ENV_MOE_GROUPED_GEMM_BACKEND = "PROMOE_MOE_GROUPED_GEMM_BACKEND"
ENV_MOE_GROUPED_GEMM_ALLOW_SM80 = "PROMOE_MOE_GROUPED_GEMM_ALLOW_SM80_FALLBACK"
GROUP_ALIGN = 16
_SORT_BOUNDARIES = {}
_SORT_BOUNDARIES_LOCK = threading.Lock()

_VALID_BACKENDS = ("auto", "cutlass", "triton")
_CONFIGURED_ENABLED: bool | None = None
_CONFIGURED_OVERRIDE_ENV: bool = False
_OVERRIDE_LOCAL = threading.local()
_HOMOGENEOUS_LOCAL = threading.local()
_NOGRAD_WEIGHT_CACHE_LOCAL = threading.local()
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


@contextlib.contextmanager
def grouped_moe_nograd_weight_cache():
    """Scope packed BF16 expert weights to one multi-pass forward.

    Grad-enabled epilogues can attach the cached packs to the original FP32
    parameters. Entries pin both parameter objects and
    their underlying ``UntypedStorage`` buffers alongside ``_version`` counters
    and layout/dtype metadata so weight updates, ``.half()``, ``.data =``
    reassignments (including repeated storage-pointer ABA swaps), and parameter
    replacements immediately invalidate the entry. In-place raw ``.data`` value
    writes that bypass PyTorch's version counter without replacing storage are
    unsupported inside this single-forward scope.
    """
    existing = getattr(_NOGRAD_WEIGHT_CACHE_LOCAL, "cache", None)
    if existing is not None:
        yield
        return
    cache: dict = {}
    _NOGRAD_WEIGHT_CACHE_LOCAL.cache = cache
    try:
        with cache_linear_gelu_weights():
            yield
    finally:
        cache.clear()
        _NOGRAD_WEIGHT_CACHE_LOCAL.cache = None


def reuse_packed_weights_in_student(forward):
    @functools.wraps(forward)
    def run(self, x, *args, **kwargs):
        if not self.training or not x.is_cuda:
            return forward(self, x, *args, **kwargs)
        previous = getattr(_HOMOGENEOUS_LOCAL, "step", None)
        _HOMOGENEOUS_LOCAL.step = {}
        try:
            with grouped_moe_nograd_weight_cache():
                return forward(self, x, *args, **kwargs)
        finally:
            _HOMOGENEOUS_LOCAL.step = previous
    return run


def _tensor_version(tensor: torch.Tensor) -> int | None:
    if tensor.is_inference():
        return None
    return int(tensor._version)


def _is_plain_non_functional_tensor(tensor: torch.Tensor) -> bool:
    return type(tensor) is torch.Tensor and not (
        _IS_FUNCTIONAL_TENSOR is not None and bool(_IS_FUNCTIONAL_TENSOR(tensor))
    )


def _is_plain_cacheable_tensor(tensor: torch.Tensor) -> bool:
    return _is_plain_non_functional_tensor(tensor) and not tensor.is_inference()


class _StackCastExpertWeights(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *weights):
        first = weights[0]
        packed = torch.empty((len(weights), *first.shape), dtype=torch.bfloat16, device=first.device)
        torch._foreach_copy_(packed.unbind(0), weights)
        ctx.weight_dtype = first.dtype
        return packed

    @staticmethod
    def backward(ctx, grad_packed):
        return grad_packed.to(ctx.weight_dtype).unbind(0)


def _pack_expert_biases(experts, has_up_bias, has_down_bias):
    up = torch.stack([e.up_proj.bias for e in experts]).float() if has_up_bias else None
    down = torch.stack([e.down_proj.bias for e in experts]).float() if has_down_bias else None
    return up, down


def _get_or_pack_expert_weights(
    experts: nn.ModuleList,
    *,
    compute_dtype: torch.dtype,
    contiguous_b: bool,
    device: torch.device,
    has_up_bias: bool,
    has_down_bias: bool,
    detach_weights: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    # Short-circuit compiler/JIT checks FIRST before grad/inference/forward-AD/mode probes
    # so torch.compile(fullgraph=True), torch.export, and torch.jit.trace stay graph-break-free.
    use_eager_packing = not (
        (hasattr(torch, "compiler") and torch.compiler.is_compiling())
        or torch.jit.is_tracing()
        or torch.autograd.forward_ad._current_level >= 0
        or (_get_current_dispatch_mode is not None and _get_current_dispatch_mode() is not None)
        or (_IS_TORCH_FUNCTION_MODE_ENABLED is not None and bool(_IS_TORCH_FUNCTION_MODE_ENABLED()))
        or (_ARE_FUNCTORCH_TRANSFORMS_ACTIVE is not None and bool(_ARE_FUNCTORCH_TRANSFORMS_ACTIVE()))
    )
    if not use_eager_packing or (torch.is_grad_enabled() and not detach_weights) or torch.is_inference_mode_enabled():
        cache = None
    else:
        cache = getattr(_NOGRAD_WEIGHT_CACHE_LOCAL, "cache", None)
    cache_key = None
    param_refs = None
    storage_refs = None
    param_meta = None
    if cache is not None:
        params: list[torch.Tensor] = []
        for expert in experts:
            params.append(expert.up_proj.weight)
            params.append(expert.down_proj.weight)
            if has_up_bias:
                params.append(expert.up_proj.bias)
            if has_down_bias:
                params.append(expert.down_proj.bias)
        if all(
            type(p) in (torch.Tensor, nn.Parameter)
            and not (_IS_FUNCTIONAL_TENSOR is not None and bool(_IS_FUNCTIONAL_TENSOR(p)))
            for p in params
        ):
            versions = tuple(_tensor_version(p) for p in params)
            if not any(v is None for v in versions):
                param_refs = tuple(params)
                storage_refs = tuple(p.untyped_storage() for p in param_refs)
                param_meta = tuple(
                    (
                        s._cdata,
                        p.data_ptr(),
                        p.storage_offset(),
                        p.shape,
                        p.stride(),
                        p.dtype,
                        p.device,
                        v,
                    )
                    for p, s, v in zip(param_refs, storage_refs, versions)
                )
                stream_id = (
                    int(torch.cuda.current_stream(device).cuda_stream)
                    if device.type == "cuda"
                    else 0
                )
                cache_key = (
                    id(experts),
                    compute_dtype,
                    contiguous_b,
                    device,
                    stream_id,
                    has_up_bias,
                    has_down_bias,
                )
                entry = cache.get(cache_key)
                if (
                    entry is not None
                    and entry[0] is experts
                    and len(entry[1]) == len(param_refs)
                    and all(a is b for a, b in zip(entry[1], param_refs))
                    and entry[3] == param_meta
                ):
                    if detach_weights and torch.is_grad_enabled():
                        up_b, down_b = _pack_expert_biases(experts, has_up_bias, has_down_bias)
                        return entry[4], entry[5], up_b, down_b
                    return entry[4], entry[5], entry[6], entry[7]

    up_weights = [e.up_proj.weight for e in experts]
    down_weights = [e.down_proj.weight for e in experts]
    with torch.set_grad_enabled(torch.is_grad_enabled() and not detach_weights):
        if (
            use_eager_packing and compute_dtype == torch.bfloat16
            and (device.type == "cuda" or _is_triton_interpret())
            and all(
                type(weight) in (torch.Tensor, nn.Parameter)
                and weight.dtype == torch.float32
                and weight.device == device
                and weight.layout == torch.strided
                and not (_IS_FUNCTIONAL_TENSOR is not None and _IS_FUNCTIONAL_TENSOR(weight))
                for weights in (up_weights, down_weights) for weight in weights
            )
        ):
            up_w = _StackCastExpertWeights.apply(*up_weights)
            down_w = _StackCastExpertWeights.apply(*down_weights)
        else:
            up_w = torch.stack(up_weights, dim=0).to(compute_dtype)
            down_w = torch.stack(down_weights, dim=0).to(compute_dtype)
    up_b, down_b = _pack_expert_biases(experts, has_up_bias, has_down_bias)
    up_mat_b = up_w.transpose(-2, -1)
    down_mat_b = down_w.transpose(-2, -1)
    if contiguous_b:
        up_mat_b = up_mat_b.contiguous()
        down_mat_b = down_mat_b.contiguous()

    if (
        cache is not None
        and not torch.is_grad_enabled()
        and cache_key is not None
        and param_refs is not None
        and storage_refs is not None
        and param_meta is not None
        and _is_plain_cacheable_tensor(up_mat_b)
        and _is_plain_cacheable_tensor(down_mat_b)
        and (up_b is None or _is_plain_cacheable_tensor(up_b))
        and (down_b is None or _is_plain_cacheable_tensor(down_b))
    ):
        cache[cache_key] = (
            experts,
            param_refs,
            storage_refs,
            param_meta,
            up_mat_b,
            down_mat_b,
            up_b,
            down_b,
        )
    return up_mat_b, down_mat_b, up_b, down_b


class _UnpermuteRows(torch.autograd.Function):
    """Zero-copy deterministic inverse permutation for a 1-to-1 ``order``."""

    @staticmethod
    def forward(src: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
        out = torch.empty(src.shape, device=src.device, dtype=src.dtype)
        out.index_copy_(0, order, src)
        return out

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, order = inputs
        ctx.save_for_backward(order)
        ctx.save_for_forward(order)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (order,) = ctx.saved_tensors
        return grad_out.index_select(0, order), None

    @staticmethod
    def jvp(ctx, grad_src, _grad_order):
        if grad_src is None:
            return None
        (order,) = ctx.saved_tensors
        return _unpermute_rows(grad_src, order)


def _unpermute_rows(src: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    # Short-circuit compile/JIT into standard functional index_put BEFORE runtime probes
    # so fullgraph compile, strict export, and check_trace=True stay identical across passes.
    if (
        (hasattr(torch, "compiler") and torch.compiler.is_compiling())
        or torch.jit.is_tracing()
        or torch.autograd.forward_ad._current_level >= 0
        or type(src) is not torch.Tensor
        or type(order) is not torch.Tensor
        or (_ARE_FUNCTORCH_TRANSFORMS_ACTIVE is not None and bool(_ARE_FUNCTORCH_TRANSFORMS_ACTIVE()))
        or (
            _IS_FUNCTIONAL_TENSOR is not None
            and (bool(_IS_FUNCTIONAL_TENSOR(src)) or bool(_IS_FUNCTIONAL_TENSOR(order)))
        )
        or (_IS_TORCH_FUNCTION_MODE_ENABLED is not None and bool(_IS_TORCH_FUNCTION_MODE_ENABLED()))
    ):
        return torch.zeros(src.shape, device=src.device, dtype=src.dtype).index_put((order,), src)
    if not torch.is_grad_enabled() or not src.requires_grad:
        out = torch.empty(src.shape, device=src.device, dtype=src.dtype)
        out.index_copy_(0, order, src)
        return out
    return _UnpermuteRows.apply(src, order)


def clear_capability_cache() -> None:
    with _CAPABILITY_LOCK:
        _CAPABILITY_CACHE.clear()
    with _RUNTIME_DISPATCH_LOCK:
        _RUNTIME_DISPATCH_STATE.clear()
    with _SORT_BOUNDARIES_LOCK:
        _SORT_BOUNDARIES.clear()
    hom_cache = getattr(_HOMOGENEOUS_LOCAL, "cache", None)
    if hom_cache is not None:
        hom_cache.clear()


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
    device, dtype = sorted_expert_ids.device, sorted_expert_ids.dtype
    if (
        device.type == "cuda" and _is_plain_cacheable_tensor(sorted_expert_ids)
        and not torch.is_inference_mode_enabled() and not torch.jit.is_tracing()
        and not (_ARE_FUNCTORCH_TRANSFORMS_ACTIVE is not None and _ARE_FUNCTORCH_TRANSFORMS_ACTIVE())
        and not (_get_current_dispatch_mode is not None and _get_current_dispatch_mode() is not None)
        and not (_IS_TORCH_FUNCTION_MODE_ENABLED is not None and _IS_TORCH_FUNCTION_MODE_ENABLED())
    ):
        # Cache only the contents of an arange, which are independent of the batch.
        stream = torch.cuda.current_stream(device).cuda_stream
        key = (device, dtype, num_experts, stream)
        with _SORT_BOUNDARIES_LOCK:
            boundaries = _SORT_BOUNDARIES.get(key)
            if boundaries is None:
                boundaries = _SORT_BOUNDARIES[key] = torch.arange(1, num_experts + 1, device=device, dtype=dtype)
    else:
        boundaries = torch.arange(1, num_experts + 1, device=device, dtype=dtype)
    return torch.searchsorted(sorted_expert_ids, boundaries, out_int32=True)



def _compute_padded_group_layout(
    sorted_expert_ids: torch.Tensor,
    num_experts: int,
    m_total: int,
    align: int,
    *,
    raw_ends: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute zero-sync padded destination indices and int32 cumulative ``offs``.

    Uses ``torch.searchsorted`` on the already-sorted expert IDs instead of
    ``torch.bincount`` (which triggers a CUDA ``aminmax().item()`` GPU-CPU sync).
    Every expert group is padded to a non-empty multiple of ``align`` and
    ``offs[-1] == m_cap`` holds identically.
    """
    if raw_ends is None:
        raw_ends = _compute_unpadded_group_offs(sorted_expert_ids, num_experts)
    raw_ends = raw_ends.long()
    offs, m_cap = _padded_offs(raw_ends, num_experts, m_total, align)
    raw_start = F.pad(raw_ends[:-1], (1, 0))
    pad_start = F.pad(offs[:-1].long(), (1, 0))
    slots = sorted_expert_ids.long()
    dst_pos = torch.arange(m_total, device=slots.device) - raw_start[slots] + pad_start[slots]
    return dst_pos, offs, m_cap


def _padded_offs(raw_ends, experts, m_total, align):
    raw_starts = F.pad(raw_ends[:-1], (1, 0))
    counts = raw_ends - raw_starts
    padded = ((counts + align - 1) // align * align).clamp_min(align)
    cap = (m_total + experts * align + align - 1) // align * align
    offs = torch.cumsum(padded, dim=0, dtype=torch.int32)
    return torch.cat((offs[:-1], offs.new_full((1,), cap))), cap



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
    scoped = getattr(_HOMOGENEOUS_LOCAL, "step", None)
    if scoped is None or type(experts) is not nn.ModuleList:
        return _validate_homogeneous_experts(experts, device)
    submodules = []
    for expert in experts:
        up, down = getattr(expert, "up_proj", None), getattr(expert, "down_proj", None)
        activation = getattr(expert, "act_fn", None)
        submodules.append((
            expert, up, down, activation, getattr(activation, "approximate", None),
            getattr(up, "bias", None) is None, getattr(down, "bias", None) is None,
            "forward" in getattr(activation, "__dict__", {}),
        ))
    key = (device, torch.utils.hooks.RemovableHandle.next_id, tuple(submodules))
    if scoped.get(experts) == key:
        return True
    eligible = _validate_homogeneous_experts(experts, device)
    if eligible:
        scoped[experts] = key
    return eligible


def _validate_homogeneous_experts(experts: nn.ModuleList, device: torch.device) -> bool:
    # Bypass WeakKeyDictionary caching during graph capture / tracing so fullgraph compile
    # and strict export fall through cleanly to the pure-Python eligibility check.
    is_plain_module_list = (
        type(experts) is nn.ModuleList
        and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
        and not torch.jit.is_tracing()
    )
    hom_cache = None
    if is_plain_module_list:
        hom_cache = getattr(_HOMOGENEOUS_LOCAL, "cache", None)
        if hom_cache is None:
            hom_cache = weakref.WeakKeyDictionary()
            _HOMOGENEOUS_LOCAL.cache = hom_cache
        cached = hom_cache.get(experts)
        if cached is not None:
            (
                submod_refs,
                h_dim,
                i_dim,
                expected_up_shape,
                expected_down_shape,
                has_up_bias,
                has_down_bias,
                act_approx,
                act_is_module,
            ) = cached
            expert_tuple = tuple(experts._modules.values())
            if len(expert_tuple) == len(submod_refs):
                cache_valid = True
                for cur_expert, (e_ref, up_ref, down_ref, act_ref) in zip(expert_tuple, submod_refs):
                    expert = e_ref()
                    up = up_ref()
                    down = down_ref()
                    act = act_ref()
                    if (
                        expert is not cur_expert
                        or up is None
                        or down is None
                        or act is None
                        or expert.up_proj is not up
                        or expert.down_proj is not down
                        or expert.act_fn is not act
                    ):
                        cache_valid = False
                        break
                    if (
                        expert._forward_hooks
                        or expert._forward_pre_hooks
                        or expert._backward_hooks
                        or expert._backward_pre_hooks
                        or up._forward_hooks
                        or up._forward_pre_hooks
                        or up._backward_hooks
                        or up._backward_pre_hooks
                        or down._forward_hooks
                        or down._forward_pre_hooks
                        or down._backward_hooks
                        or down._backward_pre_hooks
                        or (
                            act_is_module
                            and (
                                act._forward_hooks
                                or act._forward_pre_hooks
                                or act._backward_hooks
                                or act._backward_pre_hooks
                                or "forward" in act.__dict__
                            )
                        )
                    ):
                        return False
                    up_w = up.weight
                    down_w = down.weight
                    if up_w.device != device or down_w.device != device:
                        return False
                    up_b = up.bias
                    down_b = down.bias
                    if has_up_bias:
                        if up_b is None or up_b.device != device or up_b.shape != (i_dim,):
                            cache_valid = False
                            break
                    elif up_b is not None:
                        cache_valid = False
                        break
                    if has_down_bias:
                        if down_b is None or down_b.device != device or down_b.shape != (h_dim,):
                            cache_valid = False
                            break
                    elif down_b is not None:
                        cache_valid = False
                        break
                    if (
                        up.in_features != h_dim
                        or up.out_features != i_dim
                        or down.in_features != i_dim
                        or down.out_features != h_dim
                        or up_w.shape != expected_up_shape
                        or down_w.shape != expected_down_shape
                        or getattr(act, "approximate", None) != act_approx
                    ):
                        cache_valid = False
                        break
                if cache_valid:
                    return True
            hom_cache.pop(experts, None)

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
    expected_up_shape = (i_dim, h_dim)
    expected_down_shape = (h_dim, i_dim)
    has_up_bias = first.up_proj.bias is not None
    has_down_bias = first.down_proj.bias is not None
    act_type = type(first.act_fn)
    act_approx = getattr(first.act_fn, "approximate", None)
    act_is_module = isinstance(first.act_fn, nn.Module)

    submod_ref_list = []
    can_weakref_all = is_plain_module_list
    for expert in experts:
        if type(expert) is not MoeMLP or _has_hooks(expert):
            return False
        up = expert.up_proj
        down = expert.down_proj
        act = expert.act_fn
        if not isinstance(up, nn.Linear) or not isinstance(down, nn.Linear):
            return False
        if _has_hooks(up) or _has_hooks(down) or _has_hooks(act) or (
            isinstance(act, nn.Module) and "forward" in act.__dict__
        ):
            return False
        up_b = up.bias
        down_b = down.bias
        if (
            up.in_features != h_dim
            or up.out_features != i_dim
            or down.in_features != i_dim
            or down.out_features != h_dim
            or up.weight.shape != expected_up_shape
            or down.weight.shape != expected_down_shape
            or (up_b is not None) != has_up_bias
            or (down_b is not None) != has_down_bias
            or (has_up_bias and (up_b.device != device or up_b.shape != (i_dim,)))
            or (has_down_bias and (down_b.device != device or down_b.shape != (h_dim,)))
            or type(act) is not act_type
            or getattr(act, "approximate", None) != act_approx
            or up.weight.device != device
            or down.weight.device != device
        ):
            return False
        if can_weakref_all:
            try:
                # Store only weak references in WeakKeyDictionary values so an expert
                # hook closure capturing the owning model can never form a retention cycle.
                submod_ref_list.append((weakref.ref(expert), weakref.ref(up), weakref.ref(down), weakref.ref(act)))
            except TypeError:
                can_weakref_all = False
    if can_weakref_all and hom_cache is not None:
        hom_cache[experts] = (
            tuple(submod_ref_list),
            h_dim,
            i_dim,
            expected_up_shape,
            expected_down_shape,
            has_up_bias,
            has_down_bias,
            act_approx,
            act_is_module,
        )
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


class _SortMoeRows(torch.autograd.Function):
    """Sort unique route slots, even when several slots point to one token."""

    @staticmethod
    def forward(ctx, x, order, repeats, dtype):
        ctx.save_for_backward(order)
        ctx.repeats = repeats
        ctx.input_shape = x.shape
        ctx.input_dtype = x.dtype
        indices = order if repeats == 1 else order // repeats
        return x.index_select(0, indices).to(dtype)

    @staticmethod
    def backward(ctx, grad):
        (order,) = ctx.saved_tensors
        grad = _unpermute_rows(grad.to(ctx.input_dtype), order)
        if ctx.repeats != 1:
            grad = grad.reshape(ctx.input_shape[0], ctx.repeats, *ctx.input_shape[1:]).sum(dim=1)
        return grad, None, None, None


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
    if (
        nn.modules.module._global_forward_hooks or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_backward_hooks or nn.modules.module._global_backward_pre_hooks
        or not experts_are_homogeneous_moe_mlp(experts, hidden_states.device)
    ):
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
    projected_input=None,
    shared_output=None,
    residual=None,
    residual_gate=None,
    routing_layout=None,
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
    has_up_bias = experts[0].up_proj.bias is not None
    has_down_bias = experts[0].down_proj.bias is not None
    act_fn = experts[0].act_fn
    intermediate_size = experts[0].up_proj.weight.shape[0]
    use_triton_epilogue = (
        is_triton_available()
        and (device.type == "cuda" or _is_triton_interpret())
        and os.environ.get("PROMOE_TRITON_FUSED_MOE_EPILOGUE", "1").strip() != "0"
        and compute_dtype in (torch.bfloat16, torch.float16)
        and 0 < hidden_dim <= 4096 and intermediate_size > 0
        and type(act_fn) is nn.GELU and act_fn.approximate == "tanh"
        and "forward" not in act_fn.__dict__ and not _has_hooks(act_fn)
        and not nn.modules.module._global_forward_hooks
        and not nn.modules.module._global_forward_pre_hooks
        and not torch.jit.is_tracing()
        and torch.autograd.forward_ad._current_level < 0
        and not (_ARE_FUNCTORCH_TRANSFORMS_ACTIVE is not None and _ARE_FUNCTORCH_TRANSFORMS_ACTIVE())
        and not (_get_current_dispatch_mode is not None and _get_current_dispatch_mode() is not None)
        and not (_IS_TORCH_FUNCTION_MODE_ENABLED is not None and _IS_TORCH_FUNCTION_MODE_ENABLED())
        and all(_is_plain_non_functional_tensor(t) for t in (flat_input, flat_weights, flat_indices))
    )
    fused_epilogue = use_triton_epilogue and not requires_padding and grouped_mm_fn in (
        triton_grouped_mm_unchecked, triton_grouped_mm,
    )
    padded_bridge = use_triton_epilogue and requires_padding and align == GROUP_ALIGN and (
        grouped_mm_fn is _get_grouped_mm_op() or _is_triton_interpret()
    )
    if use_triton_epilogue:
        id_dtype = torch.uint8 if num_experts <= 255 else torch.int16 if num_experts <= 32767 else torch.int32
        flat_expert_ids = flat_expert_ids.to(id_dtype)
    sorted_expert_ids, order = torch.sort(flat_expert_ids)
    raw_offs = _compute_unpadded_group_offs(sorted_expert_ids, num_experts)
    if routing_layout is not None:
        routing_layout.append((order, raw_offs))
    if padded_bridge:
        offs, m_cap = _padded_offs(raw_offs, num_experts, m_total, align)
    elif requires_padding:
        dst_pos, offs, m_cap = _compute_padded_group_layout(
            sorted_expert_ids, num_experts, m_total, align, raw_ends=raw_offs,
        )
    else:
        offs = raw_offs
    if not (fused_epilogue or padded_bridge):
        sorted_expert_ids = sorted_expert_ids.long()
    fuse_merge = top_k == 1 and (fused_epilogue or padded_bridge)
    fuse_residual = fuse_merge and residual is not None and not torch.is_grad_enabled()
    shared = shared_output.contiguous().view(-1, hidden_dim) if fuse_merge and shared_output is not None else None
    residual_flat = residual.contiguous().view(-1, hidden_dim) if fuse_residual else None
    gate = residual_gate.contiguous() if fuse_residual else None

    def finish(output):
        if top_k != 1:
            output = output.view(total_tokens, top_k, hidden_dim).sum(dim=1)
        if shared_output is not None and not fuse_merge:
            output = output + shared_output.reshape_as(output)
        if residual is not None and not fuse_residual:
            output = fused_gated_residual_add(residual, residual_gate, output.view_as(residual)).reshape_as(output)
        return output

    # Short-circuit compile/JIT before grad/mode probes so compile, export, check_trace=True,
    # Tensor wrapper subclasses, and raw functional tensors use consistent out-of-place ops.
    no_grad_epilogue = (
        not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
        and not torch.jit.is_tracing()
        and not torch.is_grad_enabled()
        and torch.autograd.forward_ad._current_level < 0
        and not (_ARE_FUNCTORCH_TRANSFORMS_ACTIVE is not None and bool(_ARE_FUNCTORCH_TRANSFORMS_ACTIVE()))
        and not (_IS_TORCH_FUNCTION_MODE_ENABLED is not None and bool(_IS_TORCH_FUNCTION_MODE_ENABLED()))
        and _is_plain_non_functional_tensor(flat_input)
        and _is_plain_non_functional_tensor(flat_weights)
        and _is_plain_non_functional_tensor(flat_indices)
    )

    original_up = original_down = ()
    if (fused_epilogue or (padded_bridge and device.type == "cuda")) and torch.is_grad_enabled():
        up_parameters = tuple(e.up_proj.weight for e in experts)
        down_parameters = tuple(e.down_proj.weight for e in experts)
        if all(type(p) is nn.Parameter and p.dtype == torch.float32 for p in (*up_parameters, *down_parameters)):
            original_up, original_down = up_parameters, down_parameters

    # Run grouped GEMMs explicitly in compute_dtype with autocast disabled to avoid
    # PyTorch _grouped_mm autocast dtype-mismatch issues (PyTorch #174763).
    with torch.amp.autocast(device_type=device.type, enabled=False):
        up_mat_b, down_mat_b, up_b, down_b = _get_or_pack_expert_weights(
            experts,
            compute_dtype=compute_dtype,
            contiguous_b=contiguous_b,
            device=device,
            has_up_bias=has_up_bias,
            has_down_bias=has_down_bias,
            **({"detach_weights": True} if original_up else {}),
        )
        if fused_epilogue or padded_bridge:
            source = flat_input if projected_input is None or top_k != 1 else projected_input
            sorted_weights = _SortMoeRows.apply(flat_gate_weights, order, 1, torch.float32)
            if fused_epilogue:
                sorted_x = gather_cast_expert_rows(source, order, top_k, compute_dtype)
                h = triton_moe_up(sorted_x, up_mat_b, up_b, offs, original_weights=original_up)
                output = triton_moe_down(
                    h, down_mat_b, down_b, sorted_weights, order, offs, original_weights=original_down,
                    shared=shared, residual=residual_flat, residual_gate=gate,
                )
            else:
                sorted_x = gather_cast_expert_rows(source, order, top_k, compute_dtype,
                                                   raw=raw_offs, pad=offs, padded_rows=m_cap)
                h = project_padded_experts(grouped_mm_fn, sorted_x, up_mat_b, offs, pass_out_dtype, original_up)
                h = padded_bias_gelu(h, up_b, raw_offs, offs, m_total)
                y = project_padded_experts(grouped_mm_fn, h, down_mat_b, offs, pass_out_dtype, original_down)
                output = unpad_bias_weight_unpermute(
                    y, down_b, sorted_weights, order, raw_offs, offs, shared=shared, residual=residual_flat, gate=gate,
                )
            return finish(output)

        if no_grad_epilogue and not (
            _is_plain_non_functional_tensor(up_mat_b)
            and _is_plain_non_functional_tensor(down_mat_b)
            and (up_b is None or _is_plain_non_functional_tensor(up_b))
            and (down_b is None or _is_plain_non_functional_tensor(down_b))
        ):
            no_grad_epilogue = False

        sorted_x = flat_input[order if top_k == 1 else order // top_k].to(compute_dtype)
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
            if no_grad_epilogue and h_real is not h and _is_plain_non_functional_tensor(h_real):
                h_real.add_(up_b[sorted_expert_ids])
            else:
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
            if no_grad_epilogue and y_real is not y and _is_plain_non_functional_tensor(y_real):
                y_real.add_(down_b[sorted_expert_ids])
            else:
                y_real = y_real + down_b[sorted_expert_ids]

    sorted_weights = flat_gate_weights[order]
    if no_grad_epilogue and y_real is not y and _is_plain_non_functional_tensor(y_real):
        y_real.mul_(sorted_weights.float().unsqueeze(1))
        weighted_output = y_real
    else:
        weighted_output = y_real * sorted_weights.float().unsqueeze(1)
    # Unpermute via 1-to-1 permutation ``order`` (zero atomic races, zero wasted
    # zero-fill/clone) and reduce across top_k in deterministic order.
    unsorted_output = _unpermute_rows(weighted_output, order)
    return finish(unsorted_output)
