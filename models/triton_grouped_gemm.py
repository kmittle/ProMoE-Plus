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
- Optional FP32 MoE bias, GELU and gate epilogues with deterministic bias gradients,
- Bitwise-deterministic backward (no atomic adds) preserving upstream FP32
  gradient dynamic range and producing exact zero gradients for empty experts
  (DDP-safe without dummy passes).
"""

from __future__ import annotations

import contextlib
import os
import re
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


def _triton_supports_large_epilogues(version: str) -> bool:
    release = re.match(r"v?(\d+)\.(\d+)", version)
    return release is not None and (int(release[1]), int(release[2])) >= (3, 5)


_TRITON_LARGE_EPILOGUES = _triton_supports_large_epilogues(getattr(triton, "__version__", ""))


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
    dtype: torch.dtype = torch.float32,
    *,
    fused_epilogue: bool = False,
    save_aux: bool = False,
    has_shared: bool = False,
    has_residual: bool = False,
) -> tuple[int, int, int, int, int, int]:
    """Return ``(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, ctas_per_sm)``.

    Deterministic shape-based tile selection avoids runtime ``@triton.autotune``
    re-benchmarking stalls when ``m_total`` fluctuates (e.g., Bernoulli reference
    dropout in ``corr_router``) and keeps execution 100% deterministic across ranks.
    """
    if _is_triton_interpret():
        return (16, 16, 16, 4, 2, 1)

    block_k = 64 if dtype != torch.float32 and k_dim >= 64 else 32
    if fused_epilogue and k_dim == 0:
        return (16, 32, block_k, 4, 1, 2)
    if dtype != torch.float32:
        # The masked path has extra live offsets and predicates. The fused
        # path also needs registers for FP32 bias, activation and scatter.
        if k_dim % block_k or n_dim % 32:
            return (32, 32, block_k, 4, 1, 2)
        if n_dim % 64:
            return (32, 32, block_k, 4, 2, 2)
        if fused_epilogue and n_dim % 128 == 0 and block_k == 64:
            if has_residual and not _TRITON_LARGE_EPILOGUES:
                # More warps for the XL residual retain the two-stage K pipeline without spills.
                return (32, 64, block_k, 8 if k_dim >= 2304 else 4, 2, 2)
            if (
                _TRITON_LARGE_EPILOGUES and not save_aux and not has_shared and not has_residual
                and m_total // max(num_experts, 1) >= 256
            ):
                return (128, 128, block_k, 8, 3, 2)
            return (64, 128, block_k, 8, 3, 2)
        if fused_epilogue:
            return (32, 64, block_k, 8 if k_dim == block_k else 4, 2, 2)
        if n_dim % 128 == 0 and k_dim >= 32:
            if m_total // max(num_experts, 1) >= 256 and k_dim >= 64:
                return (128, 128, block_k, 8, 3, 2)
            return (64, 128, block_k, 4, 3, 2)
        return (64, 64, block_k, 4, 2, 2)

    m_avg = m_total // max(num_experts, 1)
    if m_avg >= 256 and n_dim >= 128 and k_dim >= 64:
        return (128, 128, block_k, 8, 3, 2)
    if n_dim >= 128 and k_dim >= 32:
        return (64, 128, block_k, 4, 4, 2)
    return (64, 64, block_k, 4, 4, 2)


def _select_dw_config(
    k_dim: int,
    n_dim: int,
    dtype: torch.dtype = torch.float32,
) -> tuple[int, int, int, int, int]:
    """Return ``(BLOCK_K, BLOCK_N, BLOCK_M, num_warps, num_stages)`` for dW."""
    if _is_triton_interpret():
        return (16, 16, 16, 4, 2)

    if dtype != torch.float32:
        if k_dim % 64 == 0 and n_dim % 128 == 0 and k_dim >= 64 and n_dim >= 128:
            return (64, 128, 64, 8, 3)
        if k_dim % 128 == 0 and n_dim % 64 == 0 and k_dim >= 128 and n_dim >= 64:
            return (128, 64, 64, 8, 3)
        stages = 1 if k_dim % 32 or n_dim % 32 else 2
        return (32, 32, 64, 4, stages)

    if k_dim >= 64 and n_dim >= 128:
        return (64, 128, 32, 8, 4)
    if k_dim >= 128 and n_dim >= 64:
        return (128, 64, 32, 8, 4)
    return (64, 64, 32, 4, 4)


if _TRITON_AVAILABLE:

    @triton.jit
    def _gelu_tanh_sigmoid(x):
        return tl.sigmoid(1.5957691216057308 * (x + 0.044715 * (x * x * x)))

    @triton.jit
    def _gemm_tile(
        a, b, m_mask, n_mask, k_i64, num_k_tiles, stride_ak, stride_bk,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        MASK_M: tl.constexpr, EVEN_K: tl.constexpr, EVEN_N: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        block_k = tl.full((), BLOCK_K, dtype=tl.int64)
        for k_tile in range(num_k_tiles):
            if EVEN_K:
                if MASK_M:
                    a_tile = tl.load(a, m_mask[:, None], other=0.0)
                else:
                    a_tile = tl.load(a)
                if EVEN_N:
                    b_tile = tl.load(b)
                else:
                    b_tile = tl.load(b, n_mask[None, :], other=0.0)
            else:
                k_mask = (k_tile * block_k + offs_k) < k_i64
                a_tile = tl.load(a, m_mask[:, None] & k_mask[None, :], other=0.0)
                if EVEN_N:
                    b_tile = tl.load(b, k_mask[:, None], other=0.0)
                else:
                    b_tile = tl.load(b, k_mask[:, None] & n_mask[None, :], other=0.0)
            acc = tl.dot(a_tile, b_tile, acc=acc, input_precision=INPUT_PRECISION, out_dtype=tl.float32)
            a += block_k * stride_ak
            b += block_k * stride_bk
        return acc

    @triton.jit
    def _merge_down_output(
        value, row, col, live, shared_ptr, residual_ptr, gate_ptr, width, stride_gate_batch,
        TOKENS_PER_IMAGE: tl.constexpr, HAS_SHARED: tl.constexpr, HAS_RESIDUAL: tl.constexpr,
    ):
        if HAS_SHARED or HAS_RESIDUAL:
            dst = row[:, None] * width + col[None, :]
            if HAS_SHARED:
                value += tl.load(shared_ptr + dst, live, other=0.0).to(tl.float32)
            if HAS_RESIDUAL:
                gate_offset = (row // TOKENS_PER_IMAGE)[:, None] * stride_gate_batch + col[None, :]
                gate = tl.load(gate_ptr + gate_offset, live, other=0.0).to(tl.float32)
                value = tl.load(residual_ptr + dst, live, other=0.0).to(tl.float32) + gate * value
        return value

    @triton.jit
    def _grouped_gemm_2d_3d(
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
        bias_ptr,
        weights_ptr,
        order_ptr,
        aux_ptr,
        shared_ptr,
        residual_ptr,
        gate_ptr,
        tokens_per_image: tl.constexpr,
        stride_gate_batch,
        EPILOGUE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SAVE_AUX: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
    ):
        """Persistent zero-sync grouped GEMM: ``C[s:e] = A[s:e] @ B[g]``.

        Clamps group boundaries defensively into ``[0, M]`` and cooperatively
        gives trailing rows ``[offs[-1], M)`` a zero routed contribution, so
        partial ``offs`` buffers never expose uninitialized memory.
        """
        pid = tl.program_id(0).to(tl.int64)
        num_pids = tl.num_programs(0).to(tl.int64)
        num_n = tl.cdiv(tl.full((), N, dtype=tl.int64), BLOCK_N)
        tile_idx = pid
        last_end = tl.full((), 0, dtype=tl.int64)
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

                if EPILOGUE != "":
                    # Group ends are int32. Widen immediately before address arithmetic.
                    offs_m = (tm * BLOCK_M).to(tl.int32) + tl.arange(0, BLOCK_M)
                    offs_n = (tn * BLOCK_N).to(tl.int32) + tl.arange(0, BLOCK_N)
                    m_mask = offs_m < gm.to(tl.int32)
                    n_mask = offs_n < N
                else:
                    offs_m = tm * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
                    offs_n = tn * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
                    m_mask = offs_m < gm
                    n_mask = offs_n < n_i64
                offs_k = tl.arange(0, BLOCK_K)

                a_ptrs = (
                    a_ptr
                    + (m_start + offs_m[:, None].to(tl.int64)) * stride_am
                    + offs_k[None, :].to(tl.int64) * stride_ak
                )
                b_ptrs = (
                    b_ptr
                    + tl.full((), g, dtype=tl.int64) * stride_be
                    + offs_k[:, None].to(tl.int64) * stride_bk
                    + offs_n[None, :].to(tl.int64) * stride_bn
                )

                if EPILOGUE != "" and K == 0:
                    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                # A single 64-wide K tile uses the shared masked load below.
                elif (EVEN_K and EVEN_N) and not (EPILOGUE != "" and (BLOCK_K == 64 and K == BLOCK_K)):
                    if (tm + 1) * BLOCK_M <= gm:
                        acc = _gemm_tile(
                            a_ptrs, b_ptrs, m_mask, n_mask, k_i64, num_k_tiles, stride_ak, stride_bk,
                            BLOCK_M, BLOCK_N, BLOCK_K, False, EVEN_K, EVEN_N, INPUT_PRECISION,
                        )
                    else:
                        acc = _gemm_tile(
                            a_ptrs, b_ptrs, m_mask, n_mask, k_i64, num_k_tiles, stride_ak, stride_bk,
                            BLOCK_M, BLOCK_N, BLOCK_K, True, EVEN_K, EVEN_N, INPUT_PRECISION,
                        )
                else:
                    acc = _gemm_tile(
                        a_ptrs, b_ptrs, m_mask, n_mask, k_i64, num_k_tiles, stride_ak, stride_bk,
                        BLOCK_M, BLOCK_N, BLOCK_K, True, EVEN_K, EVEN_N, INPUT_PRECISION,
                    )

                row_idx = m_start + offs_m.to(tl.int64)
                cols = offs_n.to(tl.int64)
                if HAS_BIAS:
                    bias_rows = bias_ptr + tl.full((), g, tl.int64) * n_i64 + cols
                    if EVEN_N:
                        bias = tl.load(bias_rows)
                    else:
                        bias = tl.load(bias_rows, n_mask, other=0.0)
                    acc = acc + bias[None, :]
                if SAVE_AUX:
                    tl.store(aux_ptr + row_idx[:, None] * n_i64 + cols[None, :],
                             acc, m_mask[:, None] & n_mask[None, :])
                if EPILOGUE == "up":
                    acc = acc * _gelu_tanh_sigmoid(acc)
                if EPILOGUE == "down":
                    weights = tl.load(weights_ptr + row_idx, m_mask, other=0.0)
                    acc = acc * weights[:, None]
                    row_idx = tl.load(order_ptr + row_idx, m_mask, other=0).to(tl.int64)
                    acc = _merge_down_output(
                        acc, row_idx, cols, m_mask[:, None] & n_mask[None, :],
                        shared_ptr, residual_ptr, gate_ptr, n_i64, stride_gate_batch,
                        tokens_per_image, HAS_SHARED, HAS_RESIDUAL,
                    )
                c_ptrs = (
                    c_ptr
                    + row_idx[:, None] * stride_cm
                    + cols[None, :] * stride_cn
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

        # No expert contribution in [offs[-1], M). The common full buffer has no tail tiles.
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
            live = m_mask[:, None] & n_mask[None, :]
            if SAVE_AUX:
                tl.store(aux_ptr + row_idx[:, None] * n_i64 + offs_n[None, :], 0.0, live)
            acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
            if EPILOGUE == "down":
                row_idx = tl.load(order_ptr + row_idx, m_mask, other=0).to(tl.int64)
                acc = _merge_down_output(
                    acc, row_idx, offs_n, live, shared_ptr, residual_ptr, gate_ptr,
                    n_i64, stride_gate_batch, tokens_per_image, HAS_SHARED, HAS_RESIDUAL,
                )
            c_ptrs = (
                c_ptr
                + row_idx[:, None] * stride_cm
                + offs_n[None, :] * stride_cn
            )
            if EVEN_N:
                tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_mask[:, None])
            else:
                tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=live)
            tile_idx += num_pids

    @triton.jit
    def _grouped_gemm_2d_3d_kernel(
        a_ptr, b_ptr, c_ptr, offs_ptr, num_experts, M, N, K,
        stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr, EVEN_K: tl.constexpr, EVEN_N: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        _grouped_gemm_2d_3d(
            a_ptr, b_ptr, c_ptr, offs_ptr, num_experts, M, N, K,
            stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn,
            BLOCK_M, BLOCK_N, BLOCK_K, GROUP_SIZE_M, EVEN_K, EVEN_N, INPUT_PRECISION,
            c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, 1, 1, "", False, False, False, False,
        )

    @triton.jit
    def _grouped_moe_gemm_kernel(
        a_ptr, b_ptr, c_ptr, offs_ptr, num_experts, M, N: tl.constexpr, K: tl.constexpr,
        stride_am: tl.constexpr, stride_ak: tl.constexpr, stride_be: tl.constexpr,
        stride_bk: tl.constexpr, stride_bn: tl.constexpr, stride_cm: tl.constexpr, stride_cn: tl.constexpr,
        bias_ptr, weights_ptr, order_ptr, aux_ptr, shared_ptr, residual_ptr, gate_ptr,
        tokens_per_image: tl.constexpr, stride_gate_batch,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr, EVEN_K: tl.constexpr, EVEN_N: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        EPILOGUE: tl.constexpr, HAS_BIAS: tl.constexpr, SAVE_AUX: tl.constexpr,
        HAS_SHARED: tl.constexpr, HAS_RESIDUAL: tl.constexpr,
    ):
        _grouped_gemm_2d_3d(
            a_ptr, b_ptr, c_ptr, offs_ptr, num_experts, M, N, K,
            stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn,
            BLOCK_M, BLOCK_N, BLOCK_K, GROUP_SIZE_M, EVEN_K, EVEN_N, INPUT_PRECISION,
            bias_ptr, weights_ptr, order_ptr, aux_ptr, shared_ptr, residual_ptr, gate_ptr,
            tokens_per_image, stride_gate_batch, EPILOGUE, HAS_BIAS, SAVE_AUX, HAS_SHARED, HAS_RESIDUAL,
        )

    @triton.jit
    def _grouped_gemm_dw(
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
        SPLITS: tl.constexpr,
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
            if SPLITS > 1:
                split = tl.program_id(1).to(tl.int64)
                m_tiles = tl.cdiv(m_end - m_start, BLOCK_M)
                first = m_tiles * split // SPLITS
                limit = m_tiles * (split + 1) // SPLITS
                m_end = tl.minimum(m_end, m_start + limit * block_m_i64)
                m_start += first * block_m_i64
            gm = tl.maximum(m_end - m_start, 0)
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
            if SPLITS > 1:
                db_ptrs += split * num_experts_i64 * k_i64 * n_i64
            if EVEN_KN:
                tl.store(db_ptrs, acc.to(db_ptr.dtype.element_ty))
            else:
                tl.store(
                    db_ptrs,
                    acc.to(db_ptr.dtype.element_ty),
                    mask=k_mask[:, None] & n_mask[None, :],
                )
            tile_id += num_pids

    @triton.jit
    def _grouped_gemm_dw_kernel(
        a_ptr, dy_ptr, db_ptr, offs_ptr, num_experts, M, K, N,
        stride_am, stride_ak, stride_dym, stride_dyn, stride_dbe, stride_dbk, stride_dbn,
        BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr,
        GROUP_SIZE_K: tl.constexpr, EVEN_KN: tl.constexpr, INPUT_PRECISION: tl.constexpr,
    ):
        _grouped_gemm_dw(
            a_ptr, dy_ptr, db_ptr, offs_ptr, num_experts, M, K, N,
            stride_am, stride_ak, stride_dym, stride_dyn, stride_dbe, stride_dbk, stride_dbn,
            BLOCK_K, BLOCK_N, BLOCK_M, GROUP_SIZE_K, EVEN_KN, INPUT_PRECISION,
            1,
        )

    @triton.jit
    def _grouped_gemm_dw_split_kernel(
        a_ptr, dy_ptr, db_ptr, offs_ptr, num_experts, M, K, N,
        stride_am, stride_ak, stride_dym, stride_dyn, stride_dbe, stride_dbk, stride_dbn,
        BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr,
        GROUP_SIZE_K: tl.constexpr, EVEN_KN: tl.constexpr, INPUT_PRECISION: tl.constexpr,
        SPLITS: tl.constexpr,
    ):
        _grouped_gemm_dw(
            a_ptr, dy_ptr, db_ptr, offs_ptr, num_experts, M, K, N,
            stride_am, stride_ak, stride_dym, stride_dyn, stride_dbe, stride_dbk, stride_dbn,
            BLOCK_K, BLOCK_N, BLOCK_M, GROUP_SIZE_K, EVEN_KN, INPUT_PRECISION, SPLITS,
        )

    @triton.jit
    def _gelu_derivative(x):
        s = _gelu_tanh_sigmoid(x)
        slope = s * (1.0 - s)
        cubic = x * 1.5957691216057308 * (1.0 + 0.134145 * (x * x))
        return s + tl.where(slope == 0.0, 0.0, slope * cubic)


    @triton.jit
    def _moe_epilogue_bwd_kernel(
        grad_ptr, aux_ptr, order_ptr, weights_ptr, offs_ptr, padded_ptr, dy_ptr, db_ptr, dw_ptr,
        M, N, E,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, DOWN: tl.constexpr,
        WRITE_DY: tl.constexpr, WRITE_BIAS: tl.constexpr, WRITE_WEIGHTS: tl.constexpr,
        PADDED: tl.constexpr,
    ):
        g = tl.program_id(0).to(tl.int64)
        col_tile = tl.program_id(1).to(tl.int64)
        col = col_tile * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        col_ok = col < N
        tiles = tl.cdiv(tl.full((), N, dtype=tl.int64), BLOCK_N)
        start = tl.load(offs_ptr + tl.maximum(g - 1, 0), g > 0, other=0).to(tl.int64)
        end = tl.load(offs_ptr + tl.minimum(g, E - 1)).to(tl.int64)
        start = tl.minimum(tl.maximum(start, 0), M)
        end = tl.minimum(tl.maximum(end, start), M)
        raw_start = start
        raw_end = end
        if g == E:
            end = tl.full((), M, dtype=tl.int64)
            raw_end = end
        elif PADDED:
            start = tl.load(padded_ptr + tl.maximum(g - 1, 0), g > 0, other=0).to(tl.int64)
            end = tl.load(padded_ptr + g).to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        row = start + tl.arange(0, BLOCK_M).to(tl.int64)
        for _ in range(tl.cdiv(end - start, BLOCK_M)):
            row_ok = row < end
            slots = row - start + raw_start
            real = row_ok & (slots < raw_end)
            live = real[:, None] & col_ok[None, :]
            store_mask = row_ok[:, None] & col_ok[None, :]
            pos = row[:, None] * N + col[None, :]
            if g < E:
                if DOWN:
                    dst = tl.load(order_ptr + slots, real, other=0).to(tl.int64)
                    grad = tl.load(grad_ptr + dst[:, None] * N + col[None, :], live, other=0.0).to(tl.float32)
                    if WRITE_WEIGHTS:
                        y = tl.load(aux_ptr + slots[:, None] * N + col[None, :], live, other=0.0)
                        tl.store(dw_ptr + slots * tiles + col_tile, tl.sum(grad * y, axis=1), real)
                    if WRITE_DY or WRITE_BIAS:
                        scale = tl.load(weights_ptr + slots, real, other=0.0)
                        dy = grad * scale[:, None]
                else:
                    grad = tl.load(grad_ptr + pos, live, other=0.0).to(tl.float32)
                    x = tl.load(aux_ptr + pos, live, other=0.0)
                    dy = grad * _gelu_derivative(x)
                if WRITE_DY or WRITE_BIAS:
                    if WRITE_DY:
                        tl.store(dy_ptr + pos, tl.where(live, dy, 0.0), store_mask)
                    if WRITE_BIAS:
                        acc += tl.where(live, dy, 0.0)
            else:
                if WRITE_DY and not PADDED:
                    tl.store(dy_ptr + pos, 0.0, live)
                if WRITE_WEIGHTS:
                    tl.store(dw_ptr + row * tiles + col_tile, 0.0, row_ok)
            row += BLOCK_M
        if WRITE_BIAS:
            if g < E:
                tl.store(db_ptr + g * N + col, tl.sum(acc, axis=0), col_ok)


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
    epilogue: str = "",
    bias: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    order: torch.Tensor | None = None,
    aux: torch.Tensor | None = None,
    shared: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    m_total, k_dim = mat_a.shape
    num_experts, _, n_dim = mat_b.shape
    device = mat_a.device

    if m_total == 0 or n_dim == 0 or num_experts == 0:
        return torch.empty((m_total, n_dim), device=device, dtype=out_dtype)
    if k_dim == 0 and not epilogue:
        return torch.zeros((m_total, n_dim), device=device, dtype=out_dtype)

    a_run = _ensure_coalesced_2d(mat_a)
    b_run = _ensure_coalesced_3d(mat_b)
    out = torch.empty((m_total, n_dim), device=device, dtype=out_dtype)

    block_m, block_n, block_k, num_warps, num_stages, ctas_per_sm = _select_2d_3d_config(
        m_total, n_dim, k_dim, num_experts, a_run.dtype,
        fused_epilogue=bool(epilogue), save_aux=aux is not None,
        has_shared=shared is not None, has_residual=residual is not None,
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

    args = (
        a_run, b_run, out, offs_i32, num_experts, m_total, n_dim, k_dim,
        a_run.stride(0), a_run.stride(1), b_run.stride(0), b_run.stride(1), b_run.stride(2),
        out.stride(0), out.stride(1),
    )
    meta = dict(
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_SIZE_M=8,
        EVEN_K=even_k, EVEN_N=even_n, INPUT_PRECISION=input_precision,
        num_warps=num_warps, num_stages=num_stages,
    )
    with _device_ctx(device):
        if epilogue:
            _grouped_moe_gemm_kernel[(grid_size,)](
                *args,
                bias if bias is not None else out,
                weights if weights is not None else out,
                order if order is not None else offs_i32,
                aux if aux is not None else out,
                shared if shared is not None else out, residual if residual is not None else out,
                residual_gate if residual_gate is not None else out,
                m_total // residual_gate.shape[0] if residual_gate is not None else 1,
                residual_gate.stride(0) if residual_gate is not None else 1,
                EPILOGUE=epilogue, HAS_BIAS=bias is not None, SAVE_AUX=aux is not None,
                HAS_SHARED=shared is not None, HAS_RESIDUAL=residual is not None,
                enable_fp_fusion=False, **meta,
            )
        else:
            _grouped_gemm_2d_3d_kernel[(grid_size,)](*args, **meta)
    return out


_MAX_DW_GRID_X = 65535


def _dw_splits(m_total: int, device: torch.device) -> int:
    setting = os.environ.get("PROMOE_TRITON_DW_SPLIT_M", "auto").strip().lower()
    if setting in ("", "auto"):
        return 1
    splits = int(setting)
    if not 1 <= splits <= 65535:
        raise ValueError("PROMOE_TRITON_DW_SPLIT_M must be auto or an integer from 1 to 65535")
    return splits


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
    splits = _dw_splits(m_total, device) if m_total else 1
    prefix = (splits,) if splits > 1 else ()
    storage_dtype = torch.float32 if splits > 1 else out_dtype
    column_major = like_b.stride(1) == 1 and like_b.stride(2) >= k_dim and k_dim > 0 and n_dim > 0
    matrix_shape = (n_dim, k_dim) if column_major else (k_dim, n_dim)
    grad_storage = torch.empty((*prefix, num_experts, *matrix_shape), device=device, dtype=storage_dtype)
    grad_b = grad_storage.transpose(-2, -1) if column_major else grad_storage
    if m_total == 0:
        return grad_b.zero_()

    if num_experts and k_dim and n_dim:
        a_run = _ensure_coalesced_2d(mat_a)
        dy_run = _ensure_coalesced_2d(grad_out)
        block_k, block_n, block_m, num_warps, num_stages = _select_dw_config(k_dim, n_dim, a_run.dtype)
        total_programs = num_experts * triton.cdiv(k_dim, block_k) * triton.cdiv(n_dim, block_n)
        grid_size = max(1, min(total_programs, _MAX_DW_GRID_X))
        # Extract via positive indices as callers may provide lightweight tensor metadata.
        stride = tuple(grad_b.stride(axis + len(prefix)) for axis in range(3))
        args = (
            a_run, dy_run, grad_b, offs_i32, num_experts, m_total, k_dim, n_dim,
            a_run.stride(0), a_run.stride(1), dy_run.stride(0), dy_run.stride(1), *stride,
        )
        meta = dict(
            BLOCK_K=block_k, BLOCK_N=block_n, BLOCK_M=block_m, GROUP_SIZE_K=8,
            EVEN_KN=k_dim % block_k == 0 and n_dim % block_n == 0,
            INPUT_PRECISION=_resolve_dot_input_precision(a_run.dtype, device),
            num_warps=num_warps, num_stages=num_stages,
        )
        with _device_ctx(device):
            if splits > 1:
                _grouped_gemm_dw_split_kernel[(grid_size, splits)](*args, SPLITS=splits, **meta)
            else:
                _grouped_gemm_dw_kernel[(grid_size,)](*args, **meta)
    if splits > 1:
        # Reduce the contiguous backing layout so unpacking each expert stays zero-copy.
        reduced = grad_storage.sum(dim=0).to(out_dtype)
        return reduced.transpose(-2, -1) if column_major else reduced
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


def _projection_grads(mat_a, mat_b, offs, grad, *, need_a, need_b, weight_dtype):
    grad_a = _launch_2d_3d(grad, mat_b.transpose(-2, -1), offs, out_dtype=mat_a.dtype) if need_a else None
    grad_b = _launch_dw(mat_a, grad, offs, like_b=mat_b, out_dtype=weight_dtype) if need_b else None
    return grad_a, grad_b


def _epilogue_grads(grad_out, aux, offs, compute_dtype, *, order=None, weights=None,
                    need_dy, need_bias, need_weights=False, padded=None, real_rows=None, padded_rows=None):
    rows, width = grad_out.shape
    if real_rows is None:
        real_rows = rows
    if padded_rows is None:
        padded_rows = rows
    experts = offs.numel()
    if not rows or not width:
        dy = grad_out.new_zeros((padded_rows, width), dtype=compute_dtype) if need_dy else None
        db = grad_out.new_zeros((experts, width), dtype=torch.float32) if need_bias else None
        dw = grad_out.new_zeros((real_rows,), dtype=torch.float32) if need_weights else None
        return dy, db, dw
    block_cols = 32 if order is not None and padded is None else 64
    ntiles = triton.cdiv(width, block_cols)
    dy = grad_out.new_empty((padded_rows, width), dtype=compute_dtype) if need_dy else None
    db = grad_out.new_empty((experts, width), dtype=torch.float32) if need_bias else None
    dw = grad_out.new_empty((real_rows, ntiles), dtype=torch.float32) if need_weights else None
    with _device_ctx(grad_out.device):
        _moe_epilogue_bwd_kernel[(experts + (padded is None or need_weights), ntiles)](
            grad_out.contiguous(), aux if aux is not None else grad_out,
            order if order is not None else offs,
            weights if weights is not None else grad_out,
            offs, padded if padded is not None else offs, dy if dy is not None else grad_out,
            db if db is not None else grad_out, dw if dw is not None else grad_out, real_rows, width, experts,
            BLOCK_M=16, BLOCK_N=block_cols, DOWN=order is not None,
            WRITE_DY=need_dy, WRITE_BIAS=need_bias, WRITE_WEIGHTS=need_weights, PADDED=padded is not None,
            enable_fp_fusion=False,
        )
    return dy, db, dw.sum(dim=1) if dw is not None else None


class _TritonMoeUp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mat_a, mat_b, bias, offs, *original_weights):
        pre = torch.empty((mat_a.shape[0], mat_b.shape[2]), dtype=torch.float32, device=mat_a.device)
        act = _launch_2d_3d(mat_a, mat_b, offs, out_dtype=mat_a.dtype, epilogue="up", bias=bias, aux=pre)
        ctx.save_for_backward(mat_a, mat_b, offs, pre)
        ctx.weight_dtype = original_weights[0].dtype if original_weights else mat_b.dtype
        return act

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_act):
        mat_a, mat_b, offs, pre = ctx.saved_tensors
        need_a, need_b, need_bias, _, *original = ctx.needs_input_grad
        need_weight = need_b or any(original)
        grad, grad_bias, _ = _epilogue_grads(
            grad_act, pre, offs, mat_a.dtype, need_dy=need_a or need_weight, need_bias=need_bias,
        )
        grad_a, grad_b = _projection_grads(
            mat_a, mat_b, offs, grad, need_a=need_a, need_b=need_weight, weight_dtype=ctx.weight_dtype,
        )
        originals = _unpack_weight_grads(grad_b, original)
        return grad_a, grad_b.to(mat_b.dtype) if need_b else None, grad_bias, None, *originals


class _TritonMoeDown(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mat_a, mat_b, bias, weights, order, offs, shared, *original_weights):
        unweighted = None
        if ctx.needs_input_grad[3]:
            unweighted = torch.empty((mat_a.shape[0], mat_b.shape[2]), dtype=torch.float32, device=mat_a.device)
        out = _launch_2d_3d(
            mat_a, mat_b, offs, out_dtype=torch.float32, epilogue="down",
            bias=bias, weights=weights, order=order, aux=unweighted, shared=shared,
        )
        ctx.save_for_backward(mat_a, mat_b, weights, order, offs, unweighted)
        ctx.shared_dtype = shared.dtype if shared is not None else None
        ctx.weight_dtype = original_weights[0].dtype if original_weights else mat_b.dtype
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        mat_a, mat_b, weights, order, offs, unweighted = ctx.saved_tensors
        need_a, need_b, need_bias, need_weights, _, _, need_shared, *original = ctx.needs_input_grad
        need_weight = need_b or any(original)
        grad, grad_bias, grad_weights = _epilogue_grads(
            grad_out, unweighted, offs, mat_a.dtype, order=order, weights=weights,
            need_dy=need_a or need_weight, need_bias=need_bias, need_weights=need_weights,
        )
        grad_a, grad_b = _projection_grads(
            mat_a, mat_b, offs, grad, need_a=need_a, need_b=need_weight, weight_dtype=ctx.weight_dtype,
        )
        originals = _unpack_weight_grads(grad_b, original)
        return (grad_a, grad_b.to(mat_b.dtype) if need_b else None, grad_bias, grad_weights, None, None,
                grad_out.to(ctx.shared_dtype) if need_shared else None, *originals)


def _unpack_weight_grads(grad, needs):
    if not needs:
        return ()
    if grad is None:
        return (None,) * len(needs)
    return tuple(g if need else None for g, need in zip(grad.transpose(1, 2).unbind(0), needs))


def triton_moe_up(mat_a, mat_b, bias, offs, *, original_weights=()):
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (mat_a, mat_b, bias, *original_weights)):
        return _TritonMoeUp.apply(mat_a, mat_b, bias, offs, *original_weights)
    return _launch_2d_3d(mat_a, mat_b, offs, out_dtype=mat_a.dtype, epilogue="up", bias=bias)


def triton_moe_down(mat_a, mat_b, bias, weights, order, offs, *, original_weights=(),
                    shared=None, residual=None, residual_gate=None):
    if (residual is None) != (residual_gate is None):
        raise ValueError("residual and residual_gate must be provided together")
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad
        for t in (mat_a, mat_b, bias, weights, shared, residual, residual_gate, *original_weights)
    ):
        if residual is not None:
            raise ValueError("fused residual requires no gradients")
        return _TritonMoeDown.apply(mat_a, mat_b, bias, weights, order, offs, shared, *original_weights)
    return _launch_2d_3d(
        mat_a, mat_b, offs, out_dtype=torch.float32, epilogue="down",
        bias=bias, weights=weights, order=order, shared=shared, residual=residual, residual_gate=residual_gate,
    )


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
