"""Zero-sync Triton BF16/FP16/FP32 Grouped GEMM kernels for ProMoE ``SparseMoeBlock``.

Provides a drop-in differentiable ``triton_grouped_mm(mat_a, mat_b, *, offs, out_dtype=None)``
operator matching the 2D x 3D ``torch._grouped_mm`` interface while adding:

- Native SM80 (A100/A800), SM86/SM89, and SM90 (H100/H800/H200) execution
  across PyTorch 2.6+ (Triton 3.2+) and PyTorch 2.9+ (Triton 3.5+), plus
  SM100/SM120 (Blackwell) when running with a Blackwell-capable CUDA/Triton
  toolchain (e.g., PyTorch 2.9+ / Triton 3.5+ / CUDA 12.8+),
- Unpadded variable-length groups ``M_g >= 0`` (including empty zero-token
  experts and partial ``offs[-1] <= M_total`` buffers with deterministic zeroed
  tails) with zero GPU-CPU synchronization on the internal ``triton_grouped_mm_unchecked``
  fast path and zero padding scatter/gather copies,
- Arbitrary 2D/3D strides (zero-copy support for transposed expert weights
  ``W.transpose(-2, -1)``) with full 64-bit pointer offset & loop-step arithmetic,
- Exact FP32 Tensor Core accumulation (``tl.dot(..., out_dtype=tl.float32)``) and
  PyTorch-consistent FP32 IEEE / TF32 precision control,
- Bitwise-deterministic backward (no atomic adds) preserving upstream FP32
  gradient dynamic range and producing exact zero gradients for empty experts
  (DDP-safe without dummy passes).
"""

from __future__ import annotations

import contextlib
import os
import threading

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - optional runtime dependency
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


_SM_COUNT_LOCK = threading.Lock()
_SM_COUNT_CACHE: dict[int, int] = {}

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def is_triton_available() -> bool:
    """Return True if Triton is importable in the current environment."""
    return _TRITON_AVAILABLE


def _is_triton_interpret() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0").strip() == "1"


def _resolve_cuda_device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return int(torch.cuda.current_device())


def _get_num_sms(device: torch.device) -> int:
    if device.type != "cuda":
        return 4
    try:
        dev_idx = _resolve_cuda_device_index(device)
    except Exception:
        return 108
    with _SM_COUNT_LOCK:
        cached = _SM_COUNT_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    try:
        num_sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
    except Exception:
        num_sms = 108
    num_sms = max(num_sms, 1)
    with _SM_COUNT_LOCK:
        _SM_COUNT_CACHE[dev_idx] = num_sms
    return num_sms


def _resolve_dot_input_precision(dtype: torch.dtype, device: torch.device) -> str:
    """Match PyTorch's matmul precision contract for FP32 while keeping BF16/FP16 native.

    On PyTorch 2.9+, reads the new ``matmul.fp32_precision`` attribute first to
    avoid ``Context::allowTF32CuBLAS()`` throwing a ``RuntimeError`` or deprecation
    warning when callers configure TF32 via the PyTorch 2.9 API.
    """
    if dtype == torch.float32 and device.type == "cuda" and not _is_triton_interpret():
        fp32_prec = getattr(torch.backends.cuda.matmul, "fp32_precision", None)
        if fp32_prec is not None:
            return "tf32" if fp32_prec == "tf32" else "ieee"
        if bool(torch.backends.cuda.matmul.allow_tf32):
            return "tf32"
    return "ieee"


def _select_2d_3d_config(
    m_total: int,
    n_dim: int,
    k_dim: int,
    num_experts: int,
) -> tuple[int, int, int, int, int, int]:
    """Return ``(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, ctas_per_sm)``.

    Deterministic shape-based tile selection avoids runtime ``@triton.autotune``
    re-benchmarking stalls when ``m_total`` fluctuates (e.g., Bernoulli reference
    dropout in ``corr_router``) and keeps execution 100% deterministic across ranks.
    """
    if _is_triton_interpret():
        return (16, 16, 16, 4, 2, 1)

    m_avg = m_total // max(num_experts, 1)
    if m_avg >= 256 and n_dim >= 128 and k_dim >= 64:
        return (128, 128, 32, 8, 3, 2)
    if n_dim >= 128 and k_dim >= 32:
        return (64, 128, 32, 4, 4, 2)
    return (64, 64, 32, 4, 4, 2)


def _select_dw_config(
    k_dim: int,
    n_dim: int,
) -> tuple[int, int, int, int, int]:
    """Return ``(BLOCK_K, BLOCK_N, BLOCK_M, num_warps, num_stages)`` for dW."""
    if _is_triton_interpret():
        return (16, 16, 16, 4, 2)

    if k_dim >= 64 and n_dim >= 128:
        return (64, 128, 32, 8, 4)
    if k_dim >= 128 and n_dim >= 64:
        return (128, 64, 32, 8, 4)
    return (64, 64, 32, 4, 4)


if _TRITON_AVAILABLE:

    @triton.jit
    def _grouped_gemm_2d_3d_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        offs_ptr,
        num_experts,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_be,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Persistent zero-sync grouped GEMM: ``C[s:e] = A[s:e] @ B[g]``.

        Clamps group boundaries defensively into ``[0, M]`` and cooperatively
        zeroes any trailing rows ``[offs[-1], M)`` so partial ``offs`` buffers
        never expose uninitialized memory in forward outputs or backward ``dA``.
        """
        pid = tl.program_id(0).to(tl.int64)
        num_pids = tl.num_programs(0).to(tl.int64)
        num_n = tl.cdiv(tl.full((), N, dtype=tl.int64), BLOCK_N)
        tile_idx = pid
        last_end = tl.full((), 0, dtype=tl.int64)
        block_k_i64 = tl.full((), BLOCK_K, dtype=tl.int64)
        m_i64 = tl.full((), M, dtype=tl.int64)
        n_i64 = tl.full((), N, dtype=tl.int64)
        k_i64 = tl.full((), K, dtype=tl.int64)
        num_k_tiles = tl.cdiv(k_i64, BLOCK_K)

        for g in range(0, num_experts):
            raw_start = tl.load(offs_ptr + tl.maximum(g - 1, 0), mask=g > 0, other=0).to(tl.int64)
            raw_end = tl.load(offs_ptr + g).to(tl.int64)
            m_start = tl.minimum(tl.maximum(raw_start, 0), m_i64)
            m_end = tl.minimum(tl.maximum(raw_end, m_start), m_i64)
            gm = m_end - m_start
            num_m = tl.cdiv(gm, BLOCK_M)
            num_tiles = num_m * num_n

            while tile_idx >= last_end and tile_idx < last_end + num_tiles:
                local_t = tile_idx - last_end
                num_pid_in_group = GROUP_SIZE_M * num_n
                group_id = local_t // num_pid_in_group
                first_pid_m = group_id * GROUP_SIZE_M
                group_size_m = tl.minimum(num_m - first_pid_m, GROUP_SIZE_M)
                in_group_id = local_t % num_pid_in_group
                tm = first_pid_m + (in_group_id % group_size_m)
                tn = in_group_id // group_size_m

                offs_m = tm * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
                offs_n = tn * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
                offs_k = tl.arange(0, BLOCK_K)
                m_mask = offs_m < gm
                n_mask = offs_n < n_i64

                row_idx = m_start + offs_m
                g_i64 = tl.full((), g, dtype=tl.int64)
                a_ptrs = (
                    a_ptr
                    + row_idx[:, None] * stride_am
                    + offs_k[None, :].to(tl.int64) * stride_ak
                )
                b_ptrs = (
                    b_ptr
                    + g_i64 * stride_be
                    + offs_k[:, None].to(tl.int64) * stride_bk
                    + offs_n[None, :] * stride_bn
                )

                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for k_tile in range(0, num_k_tiles):
                    if EVEN_K:
                        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
                        if EVEN_N:
                            b = tl.load(b_ptrs)
                        else:
                            b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
                    else:
                        k_mask = (k_tile * BLOCK_K + offs_k.to(tl.int64)) < k_i64
                        a = tl.load(
                            a_ptrs,
                            mask=m_mask[:, None] & k_mask[None, :],
                            other=0.0,
                        )
                        if EVEN_N:
                            b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
                        else:
                            b = tl.load(
                                b_ptrs,
                                mask=k_mask[:, None] & n_mask[None, :],
                                other=0.0,
                            )
                    acc = tl.dot(
                        a,
                        b,
                        acc=acc,
                        input_precision=INPUT_PRECISION,
                        out_dtype=tl.float32,
                    )
                    a_ptrs += block_k_i64 * stride_ak
                    b_ptrs += block_k_i64 * stride_bk

                c_ptrs = (
                    c_ptr
                    + row_idx[:, None] * stride_cm
                    + offs_n[None, :] * stride_cn
                )
                if EVEN_N:
                    tl.store(
                        c_ptrs,
                        acc.to(c_ptr.dtype.element_ty),
                        mask=m_mask[:, None],
                    )
                else:
                    tl.store(
                        c_ptrs,
                        acc.to(c_ptr.dtype.element_ty),
                        mask=m_mask[:, None] & n_mask[None, :],
                    )
                tile_idx += num_pids

            last_end += num_tiles

        # Zero any trailing rows [offs[-1], M) when offs[-1] < M (zero extra tiles
        # and zero global stores on the common offs[-1] == M path).
        tail_start = tl.minimum(
            tl.maximum(tl.load(offs_ptr + (num_experts - 1)).to(tl.int64), 0), m_i64
        )
        tail_m = m_i64 - tail_start
        num_tail_tiles = tl.cdiv(tail_m, BLOCK_M) * num_n
        while tile_idx >= last_end and tile_idx < last_end + num_tail_tiles:
            local_t = tile_idx - last_end
            tm = local_t // num_n
            tn = local_t % num_n
            offs_m = tm * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            offs_n = tn * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            m_mask = offs_m < tail_m
            n_mask = offs_n < n_i64
            row_idx = tail_start + offs_m
            c_ptrs = (
                c_ptr
                + row_idx[:, None] * stride_cm
                + offs_n[None, :] * stride_cn
            )
            zeros = tl.zeros((BLOCK_M, BLOCK_N), dtype=c_ptr.dtype.element_ty)
            if EVEN_N:
                tl.store(c_ptrs, zeros, mask=m_mask[:, None])
            else:
                tl.store(c_ptrs, zeros, mask=m_mask[:, None] & n_mask[None, :])
            tile_idx += num_pids

    @triton.jit
    def _grouped_gemm_dw_kernel(
        a_ptr,
        dy_ptr,
        db_ptr,
        offs_ptr,
        num_experts,
        M,
        K,
        N,
        stride_am,
        stride_ak,
        stride_dym,
        stride_dyn,
        stride_dbe,
        stride_dbk,
        stride_dbn,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        GROUP_SIZE_K: tl.constexpr,
        EVEN_KN: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Deterministic zero-sync grouped weight gradient: ``dB[g] = A[s:e]^T @ dY[s:e]``.

        Uses a bounded 1D grid-stride loop over all ``(expert, tk, tn)`` tiles in
        ``tl.int64`` so CUDA grid-X/grid-Y limits are never exceeded even for huge
        ``num_experts`` or ``(K, N)``. Splits the variable-length M reduction into full
        ``BLOCK_M`` tiles (enabling unmasked ``cp.async`` pipelining on SM80/SM90) plus
        at most one masked tail tile. Empty groups (``gm == 0``) skip all loads and store
        exact ``0.0``.
        """
        pid = tl.program_id(0).to(tl.int64)
        num_pids = tl.num_programs(0).to(tl.int64)
        num_experts_i64 = tl.full((), num_experts, dtype=tl.int64)
        m_i64 = tl.full((), M, dtype=tl.int64)
        k_i64 = tl.full((), K, dtype=tl.int64)
        n_i64 = tl.full((), N, dtype=tl.int64)
        num_k = tl.cdiv(k_i64, BLOCK_K)
        num_n = tl.cdiv(n_i64, BLOCK_N)
        tiles_per_expert = num_k * num_n
        total_tiles = num_experts_i64 * tiles_per_expert
        num_pid_in_group = GROUP_SIZE_K * num_n
        offs_m = tl.arange(0, BLOCK_M)
        block_m_i64 = tl.full((), BLOCK_M, dtype=tl.int64)

        tile_id = pid
        while tile_id < total_tiles:
            g = tile_id // tiles_per_expert
            pid_kn = tile_id % tiles_per_expert

            group_id = pid_kn // num_pid_in_group
            first_pid_k = group_id * GROUP_SIZE_K
            group_size_k = tl.minimum(num_k - first_pid_k, GROUP_SIZE_K)
            in_group_id = pid_kn % num_pid_in_group
            tk = first_pid_k + (in_group_id % group_size_k)
            tn = in_group_id // group_size_k

            offs_k = tk * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
            offs_n = tn * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            k_mask = offs_k < k_i64
            n_mask = offs_n < n_i64

            raw_start = tl.load(
                offs_ptr + tl.maximum(g - 1, 0), mask=g > 0, other=0
            ).to(tl.int64)
            raw_end = tl.load(offs_ptr + g).to(tl.int64)
            m_start = tl.minimum(tl.maximum(raw_start, 0), m_i64)
            m_end = tl.minimum(tl.maximum(raw_end, m_start), m_i64)
            gm = m_end - m_start

            acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
            m_idx = m_start + offs_m.to(tl.int64)
            a_ptrs = (
                a_ptr
                + m_idx[None, :] * stride_am
                + offs_k[:, None] * stride_ak
            )
            dy_ptrs = (
                dy_ptr
                + m_idx[:, None] * stride_dym
                + offs_n[None, :] * stride_dyn
            )

            full_tiles = gm // BLOCK_M
            for _ in range(0, full_tiles):
                if EVEN_KN:
                    a_t = tl.load(a_ptrs)
                    dy = tl.load(dy_ptrs)
                else:
                    a_t = tl.load(a_ptrs, mask=k_mask[:, None], other=0.0)
                    dy = tl.load(dy_ptrs, mask=n_mask[None, :], other=0.0)
                acc = tl.dot(
                    a_t,
                    dy,
                    acc=acc,
                    input_precision=INPUT_PRECISION,
                    out_dtype=tl.float32,
                )
                a_ptrs += block_m_i64 * stride_am
                dy_ptrs += block_m_i64 * stride_dym

            rem = gm - full_tiles * BLOCK_M
            if rem > 0:
                m_mask = offs_m.to(tl.int64) < rem
                if EVEN_KN:
                    a_t = tl.load(a_ptrs, mask=m_mask[None, :], other=0.0)
                    dy = tl.load(dy_ptrs, mask=m_mask[:, None], other=0.0)
                else:
                    a_t = tl.load(
                        a_ptrs,
                        mask=k_mask[:, None] & m_mask[None, :],
                        other=0.0,
                    )
                    dy = tl.load(
                        dy_ptrs,
                        mask=m_mask[:, None] & n_mask[None, :],
                        other=0.0,
                    )
                acc = tl.dot(
                    a_t,
                    dy,
                    acc=acc,
                    input_precision=INPUT_PRECISION,
                    out_dtype=tl.float32,
                )

            db_ptrs = (
                db_ptr
                + g * stride_dbe
                + offs_k[:, None] * stride_dbk
                + offs_n[None, :] * stride_dbn
            )
            if EVEN_KN:
                tl.store(db_ptrs, acc.to(db_ptr.dtype.element_ty))
            else:
                tl.store(
                    db_ptrs,
                    acc.to(db_ptr.dtype.element_ty),
                    mask=k_mask[:, None] & n_mask[None, :],
                )
            tile_id += num_pids


def _ensure_coalesced_2d(x: torch.Tensor) -> torch.Tensor:
    s0, s1 = x.stride(0), x.stride(1)
    if s0 >= 0 and s1 >= 0 and (s1 == 1 or s0 == 1):
        return x
    return x.contiguous()


def _ensure_coalesced_3d(b: torch.Tensor) -> torch.Tensor:
    s0, s1, s2 = b.stride(0), b.stride(1), b.stride(2)
    if s0 >= 0 and s1 >= 0 and s2 >= 0 and (s2 == 1 or s1 == 1):
        return b
    return b.contiguous()


def _device_ctx(device: torch.device):
    if device.type == "cuda":
        return torch.cuda.device(device)
    return contextlib.nullcontext()


def _validate_offs_values(offs: torch.Tensor, m_total: int) -> None:
    """Validate ``0 <= offs[0] <= ... <= offs[-1] <= m_total`` on public calls."""
    if offs.numel() == 0:
        return
    offs_cpu = offs.detach().to(device="cpu", dtype=torch.int64).tolist()
    prev = 0
    for idx, val in enumerate(offs_cpu):
        if val < prev or val > m_total:
            raise ValueError(
                f"offs must satisfy 0 <= offs[0] <= ... <= offs[-1] <= M_total ({m_total}), "
                f"got invalid offs[{idx}]={val} after {prev}"
            )
        prev = val


def _launch_2d_3d(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs_i32: torch.Tensor,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    m_total, k_dim = mat_a.shape
    num_experts, _, n_dim = mat_b.shape
    device = mat_a.device

    if m_total == 0 or n_dim == 0 or num_experts == 0:
        return torch.empty((m_total, n_dim), device=device, dtype=out_dtype)
    if k_dim == 0:
        return torch.zeros((m_total, n_dim), device=device, dtype=out_dtype)

    a_run = _ensure_coalesced_2d(mat_a)
    b_run = _ensure_coalesced_3d(mat_b)
    out = torch.empty((m_total, n_dim), device=device, dtype=out_dtype)

    block_m, block_n, block_k, num_warps, num_stages, ctas_per_sm = _select_2d_3d_config(
        m_total, n_dim, k_dim, num_experts
    )
    num_n_tiles = (n_dim + block_n - 1) // block_n
    # +1 M-tile covers the optional cooperative tail-zeroing block [offs[-1], M_total).
    max_m_tiles = (m_total // block_m) + num_experts + 1
    max_total_tiles = max_m_tiles * num_n_tiles
    target_ctas = _get_num_sms(device) * ctas_per_sm
    grid_size = max(1, min(max_total_tiles, target_ctas))

    even_k = (k_dim % block_k) == 0
    even_n = (n_dim % block_n) == 0
    input_precision = _resolve_dot_input_precision(a_run.dtype, device)

    with _device_ctx(device):
        _grouped_gemm_2d_3d_kernel[(grid_size,)](
            a_run,
            b_run,
            out,
            offs_i32,
            num_experts,
            m_total,
            n_dim,
            k_dim,
            a_run.stride(0),
            a_run.stride(1),
            b_run.stride(0),
            b_run.stride(1),
            b_run.stride(2),
            out.stride(0),
            out.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_SIZE_M=8,
            EVEN_K=even_k,
            EVEN_N=even_n,
            INPUT_PRECISION=input_precision,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


_MAX_DW_GRID_X = 65535


def _launch_dw(
    mat_a: torch.Tensor,
    grad_out: torch.Tensor,
    offs_i32: torch.Tensor,
    *,
    like_b: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    m_total, k_dim = mat_a.shape
    num_experts, _, n_dim = like_b.shape
    device = mat_a.device

    # Match mat_b's column-major (E, N, K).transpose(-2, -1) layout when present so
    # backward through weight.transpose(-2, -1) yields contiguous (E, N, K) weight grads.
    if like_b.stride(1) == 1 and like_b.stride(2) >= k_dim and k_dim > 0 and n_dim > 0:
        grad_b = torch.empty((num_experts, n_dim, k_dim), device=device, dtype=out_dtype).transpose(
            -2, -1
        )
    else:
        grad_b = torch.empty((num_experts, k_dim, n_dim), device=device, dtype=out_dtype)

    if num_experts == 0 or k_dim == 0 or n_dim == 0:
        return grad_b
    if m_total == 0:
        grad_b.zero_()
        return grad_b

    a_run = _ensure_coalesced_2d(mat_a)
    dy_run = _ensure_coalesced_2d(grad_out)

    block_k, block_n, block_m, num_warps, num_stages = _select_dw_config(k_dim, n_dim)
    num_k_tiles = (k_dim + block_k - 1) // block_k
    num_n_tiles = (n_dim + block_n - 1) // block_n
    even_kn = ((k_dim % block_k) == 0) and ((n_dim % block_n) == 0)
    input_precision = _resolve_dot_input_precision(a_run.dtype, device)

    # Cap grid-X at _MAX_DW_GRID_X (<< CUDA's 2^31-1 limit); the kernel loops over
    # all (expert, tk, tn) tiles with tl.int64 arithmetic when total_programs exceeds it.
    total_programs = num_experts * num_k_tiles * num_n_tiles
    grid_size = max(1, min(total_programs, _MAX_DW_GRID_X))
    with _device_ctx(device):
        _grouped_gemm_dw_kernel[(grid_size,)](
            a_run,
            dy_run,
            grad_b,
            offs_i32,
            num_experts,
            m_total,
            k_dim,
            n_dim,
            a_run.stride(0),
            a_run.stride(1),
            dy_run.stride(0),
            dy_run.stride(1),
            grad_b.stride(0),
            grad_b.stride(1),
            grad_b.stride(2),
            BLOCK_K=block_k,
            BLOCK_N=block_n,
            BLOCK_M=block_m,
            GROUP_SIZE_K=8,
            EVEN_KN=even_kn,
            INPUT_PRECISION=input_precision,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return grad_b


class _TritonGroupedMMFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        offs_i32: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        a_run = _ensure_coalesced_2d(mat_a)
        b_run = _ensure_coalesced_3d(mat_b)
        ctx.save_for_backward(a_run, b_run, offs_i32)
        ctx.a_dtype = mat_a.dtype
        ctx.b_dtype = mat_b.dtype
        return _launch_2d_3d(a_run, b_run, offs_i32, out_dtype=out_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        mat_a, mat_b, offs_i32 = ctx.saved_tensors
        need_a = ctx.needs_input_grad[0]
        need_b = ctx.needs_input_grad[1]
        if not need_a and not need_b:
            return None, None, None, None

        # Preserve upstream gradient precision (e.g., FP32 grad_out when forward used
        # out_dtype=float32 on FP16/BF16 inputs, preventing FP16 overflow before matmul).
        # On the BF16 training path (grad_out.dtype == bfloat16 == ctx.a_dtype), this
        # stays 100% BF16 with zero extra casts.
        bwd_dtype = torch.promote_types(ctx.a_dtype, grad_out.dtype)
        if bwd_dtype not in _SUPPORTED_DTYPES:
            bwd_dtype = torch.float32

        grad_out_run = _ensure_coalesced_2d(
            grad_out if grad_out.dtype == bwd_dtype else grad_out.to(dtype=bwd_dtype)
        )
        grad_a = None
        grad_b = None
        if need_a:
            b_bwd = mat_b if mat_b.dtype == bwd_dtype else mat_b.to(dtype=bwd_dtype)
            grad_a = _launch_2d_3d(
                grad_out_run,
                b_bwd.transpose(-2, -1),
                offs_i32,
                out_dtype=ctx.a_dtype,
            )
        if need_b:
            a_bwd = mat_a if mat_a.dtype == bwd_dtype else mat_a.to(dtype=bwd_dtype)
            grad_b = _launch_dw(
                a_bwd,
                grad_out_run,
                offs_i32,
                like_b=mat_b,
                out_dtype=ctx.b_dtype,
            )
        return grad_a, grad_b, None, None


def _triton_grouped_mm_impl(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    *,
    offs: torch.Tensor,
    out_dtype: torch.dtype | None = None,
    validate_offs: bool = True,
) -> torch.Tensor:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not installed in the current Python environment")
    if mat_a.ndim != 2:
        raise ValueError(f"mat_a must be 2D [M_total, K], got shape {tuple(mat_a.shape)}")
    if mat_b.ndim != 3:
        raise ValueError(f"mat_b must be 3D [E, K, N], got shape {tuple(mat_b.shape)}")
    if offs.ndim != 1:
        raise ValueError(f"offs must be 1D [E], got shape {tuple(offs.shape)}")
    if mat_a.shape[1] != mat_b.shape[1]:
        raise ValueError(
            f"Inner dimension K mismatch: mat_a={tuple(mat_a.shape)}, mat_b={tuple(mat_b.shape)}"
        )
    if mat_b.shape[0] < 1:
        raise ValueError(f"mat_b must have at least 1 expert group, got shape {tuple(mat_b.shape)}")
    if offs.shape[0] != mat_b.shape[0]:
        raise ValueError(
            f"offs length ({offs.shape[0]}) must equal num_experts ({mat_b.shape[0]})"
        )
    if mat_a.device != mat_b.device or mat_a.device != offs.device:
        raise ValueError(
            f"Device mismatch: mat_a={mat_a.device}, mat_b={mat_b.device}, offs={offs.device}"
        )
    if mat_a.device.type != "cuda" and not _is_triton_interpret():
        raise ValueError(
            f"triton_grouped_mm requires CUDA tensors (got {mat_a.device}); "
            "set TRITON_INTERPRET=1 for CPU interpreter testing"
        )
    if mat_a.dtype != mat_b.dtype:
        raise ValueError(
            f"mat_a and mat_b dtypes must match, got {mat_a.dtype} vs {mat_b.dtype}"
        )
    if mat_a.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"Unsupported input dtype {mat_a.dtype}; expected one of {_SUPPORTED_DTYPES}"
        )
    resolved_out_dtype = mat_a.dtype if out_dtype is None else out_dtype
    if resolved_out_dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"Unsupported out_dtype {resolved_out_dtype}; expected one of {_SUPPORTED_DTYPES}"
        )
    if offs.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"offs must be int32 or int64, got {offs.dtype}")
    if mat_a.shape[0] > 0x7FFFFFFF:
        raise ValueError(f"M_total ({mat_a.shape[0]}) exceeds int32 offs range")

    if validate_offs:
        _validate_offs_values(offs, mat_a.shape[0])

    offs_i32 = offs.to(dtype=torch.int32).contiguous()
    return _TritonGroupedMMFunction.apply(mat_a, mat_b, offs_i32, resolved_out_dtype)


def triton_grouped_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    *,
    offs: torch.Tensor,
    out_dtype: torch.dtype | None = None,
    validate_offs: bool = True,
) -> torch.Tensor:
    """Differentiable 2D x 3D grouped matrix multiplication powered by Triton.

    Args:
        mat_a: ``[M_total, K]`` 2D tensor of sorted expert token activations.
        mat_b: ``[E, K, N]`` 3D tensor of expert weights (arbitrary strides supported).
        offs: ``[E]`` 1D non-decreasing int32/int64 cumulative group endpoints with
            ``0 <= offs[0] <= ... <= offs[E-1] <= M_total`` (empty groups and
            trailing unused rows allowed; trailing rows are deterministically zeroed).
        out_dtype: Optional output dtype (defaults to ``mat_a.dtype``).
        validate_offs: Validate ``offs`` range & monotonicity before execution
            (default ``True`` on public calls; use ``triton_grouped_mm_unchecked``
            or ``validate_offs=False`` on verified zero-sync internal paths).
    """
    return _triton_grouped_mm_impl(
        mat_a, mat_b, offs=offs, out_dtype=out_dtype, validate_offs=validate_offs
    )


def triton_grouped_mm_unchecked(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    *,
    offs: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Zero-sync internal entrypoint for callers with searchsorted-verified ``offs``."""
    return _triton_grouped_mm_impl(
        mat_a, mat_b, offs=offs, out_dtype=out_dtype, validate_offs=False
    )
