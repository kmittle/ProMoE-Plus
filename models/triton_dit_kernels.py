"""Eager DiT pointwise kernels and deterministic modulation gradients."""

import os
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.utils._python_dispatch import _get_current_dispatch_mode

from .triton_grouped_gemm import _device_ctx, _get_num_sms, _is_triton_interpret, is_triton_available, tl, triton


_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_TOKEN_CHUNK = 16
_FEATURE_TILE = 32


if is_triton_available():

    @triton.jit
    def _adaln_fwd(
        X, Shift, Scale, Out, Stats, Half, T, D, ROWS, ss, scs,
        EPS: tl.constexpr, BLOCK_D: tl.constexpr, SAVE_STATS: tl.constexpr, WRITE_HALF: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK_D).to(tl.int64)
        valid = col < D
        x = tl.load(X + row * D + col, valid, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / D
        mean = mean + tl.sum(tl.where(valid, x - mean, 0.0), axis=0) / D
        centered = x - mean
        variance = tl.sum(tl.where(valid, centered * centered, 0.0), axis=0) / D
        rstd = tl.rsqrt(variance + EPS)
        batch = row // T
        shift = tl.load(Shift + batch * ss + col, valid, other=0.0).to(tl.float32)
        scale = tl.load(Scale + batch * scs + col, valid, other=0.0).to(tl.float32)
        # Eager scalar addition rounds in scale.dtype before the FP32 multiply.
        factor = (1.0 + scale).to(Scale.dtype.element_ty).to(tl.float32)
        out = (centered * rstd) * factor + shift
        tl.store(Out + row * D + col, out, valid)
        if WRITE_HALF:
            tl.store(Half + row * D + col, out, valid)
        if SAVE_STATS:
            tl.store(Stats + row, mean)
            tl.store(Stats + ROWS + row, rstd)

    @triton.jit
    def _adaln_dx(
        X, Scale, Stats, Grad, DX, T, D, ROWS, scs,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK_D).to(tl.int64)
        valid = col < D
        offsets = row * D + col
        x = tl.load(X + offsets, valid, other=0.0).to(tl.float32)
        g = tl.load(Grad + offsets, valid, other=0.0).to(tl.float32)
        scale = tl.load(Scale + (row // T) * scs + col, valid, other=0.0).to(tl.float32)
        factor = (1.0 + scale).to(Scale.dtype.element_ty).to(tl.float32)
        mean = tl.load(Stats + row)
        rstd = tl.load(Stats + ROWS + row)
        norm = (x - mean) * rstd
        v = g * factor
        v_mean = tl.sum(v, axis=0) / D
        vn_mean = tl.sum(tl.where(valid, v * norm, 0.0), axis=0) / D
        dx = ((v - v_mean) - norm * vn_mean) * rstd
        tl.store(DX + offsets, dx, valid)

    @triton.jit
    def _adaln_param_grads(
        X, Stats, Grad, DShift, DScale, T, D, ROWS, CHUNKS,
        CHUNK: tl.constexpr, BLOCK_D: tl.constexpr,
        NEED_SHIFT: tl.constexpr, NEED_SCALE: tl.constexpr, DIRECT: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if DIRECT:
            batch = pid
            start = 0
            count = CHUNKS
        else:
            batch = pid // CHUNKS
            start = pid % CHUNKS
            count = 1
        col = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        shift_acc = tl.zeros((CHUNK, BLOCK_D), tl.float32)
        scale_acc = tl.zeros((CHUNK, BLOCK_D), tl.float32)
        token = start * CHUNK + tl.arange(0, CHUNK).to(tl.int64)
        for _ in range(count):
            row = batch * T + token
            offsets = row[:, None] * D + col[None, :]
            live = (token < T)[:, None] & (col < D)[None, :]
            g = tl.load(Grad + offsets, live, other=0.0).to(tl.float32)
            if NEED_SHIFT:
                shift_acc += g
            if NEED_SCALE:
                x = tl.load(X + offsets, live, other=0.0).to(tl.float32)
                mean = tl.load(Stats + row, token < T, other=0.0)
                rstd = tl.load(Stats + ROWS + row, token < T, other=0.0)
                norm = (x - mean[:, None]) * rstd[:, None]
                scale_acc += g * norm
            token += CHUNK
        if NEED_SHIFT:
            tl.store(DShift + pid * D + col, tl.sum(shift_acc, axis=0), col < D)
        if NEED_SCALE:
            tl.store(DScale + pid * D + col, tl.sum(scale_acc, axis=0), col < D)

    @triton.jit
    def _gated_fwd(X, Gate, Y, Out, T, D, gs, BLOCK: tl.constexpr, FP32_PRODUCT: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        i = row * D + col
        live = col < D
        x = tl.load(X + i, live, other=0.0).to(tl.float32)
        y = tl.load(Y + i, live, other=0.0).to(tl.float32)
        gate = tl.load(Gate + (row // T) * gs + col, live, other=0.0).to(tl.float32)
        value = gate * y
        if not FP32_PRODUCT:
            value = value.to(Gate.dtype.element_ty).to(tl.float32)
        tl.store(Out + i, x + value, live)

    @triton.jit
    def _gated_bwd(
        Gate, Y, Grad, DGate, DY, T, D, CHUNKS, gs,
        CHUNK: tl.constexpr, BLOCK_D: tl.constexpr, DIRECT: tl.constexpr,
        FP32_PRODUCT: tl.constexpr, NEED_GATE: tl.constexpr, NEED_Y: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if DIRECT:
            batch = pid
            start = 0
            count = CHUNKS
        else:
            batch = pid // CHUNKS
            start = pid % CHUNKS
            count = 1
        col = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        if NEED_Y:
            gate = tl.load(Gate + batch * gs + col, col < D, other=0.0).to(tl.float32)
        dg_acc = tl.zeros((CHUNK, BLOCK_D), tl.float32)
        token = start * CHUNK + tl.arange(0, CHUNK).to(tl.int64)
        for _ in range(count):
            offsets = (batch * T + token[:, None]) * D + col[None, :]
            live = (token < T)[:, None] & (col < D)[None, :]
            g = tl.load(Grad + offsets, live, other=0.0).to(tl.float32)
            if not FP32_PRODUCT:
                g = g.to(Gate.dtype.element_ty).to(tl.float32)
            if NEED_Y:
                tl.store(DY + offsets, g * gate[None, :], live)
            if NEED_GATE:
                y = tl.load(Y + offsets, live, other=0.0).to(tl.float32)
                dg = g * y
                if not FP32_PRODUCT:
                    dg = dg.to(Gate.dtype.element_ty).to(tl.float32)
                dg_acc += dg
            token += CHUNK
        if NEED_GATE:
            tl.store(DGate + pid * D + col, tl.sum(dg_acc, axis=0), col < D)


@lru_cache(maxsize=None)
def _supports_cuda(device):
    return torch.version.cuda is not None and torch.cuda.get_device_capability(device)[0] >= 8


def _usable(x, *others):
    if type(x) is not torch.Tensor or not (x.is_cuda or (x.device.type == "cpu" and _is_triton_interpret())):
        return False
    return (
        is_triton_available()
        and os.environ.get("PROMOE_TRITON_FUSED_OPS", "1").strip() != "0"
        and x.ndim == 3 and x.numel() > 0 and x.shape[-1] <= 4096
        and x.is_contiguous()
        and torch.autograd.forward_ad._current_level < 0
        and not torch._C._are_functorch_transforms_active()
        and not torch._C._is_torch_function_mode_enabled()
        and _get_current_dispatch_mode() is None
        and not torch.jit.is_tracing()
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and all(
            type(t) in (torch.Tensor, torch.nn.Parameter) and t.device == x.device and t.dtype in _DTYPES
            and t.layout == torch.strided and not torch._is_functional_tensor(t)
            for t in (x, *others)
        )
        and (not x.is_cuda or _supports_cuda(x.device))
    )


def can_fuse_adaln(x, shift, scale):
    return (
        _usable(x, shift, scale) and x.dtype == torch.float32
        and shift.shape == scale.shape == (x.shape[0], x.shape[2])
        and shift.stride(1) == scale.stride(1) == 1
    )


def _launch_adaln(x, shift, scale, eps, out_dtype, save_stats, also_bf16=False):
    batch, tokens, width = x.shape
    rows = batch * tokens
    out = torch.empty_like(x, dtype=out_dtype)
    stats = x.new_empty((2, rows)) if save_stats else None
    half = torch.empty_like(x, dtype=torch.bfloat16) if also_bf16 else None
    with _device_ctx(x.device):
        _adaln_fwd[(rows,)](
            x, shift, scale, out, stats if stats is not None else x, half if half is not None else out,
            tokens, width, rows, shift.stride(0), scale.stride(0),
            EPS=eps, BLOCK_D=triton.next_power_of_2(width), SAVE_STATS=save_stats, WRITE_HALF=also_bf16,
            enable_fp_fusion=False,
        )
    return out, stats, half


class _AdaLNModulate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, shift, scale, eps, out_dtype, also_bf16):
        need_x, _, need_scale = ctx.needs_input_grad[:3]
        out, stats, half = _launch_adaln(x, shift, scale, eps, out_dtype, need_x or need_scale, also_bf16)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, scale if need_x else None, stats)
        ctx.shift_dtype = shift.dtype
        ctx.scale_dtype = scale.dtype
        return (out, half) if also_bf16 else out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, grad_half=None):
        if grad is None and grad_half is None:
            return None, None, None, None, None, None
        x, scale, stats = ctx.saved_tensors
        need_x, need_shift, need_scale = ctx.needs_input_grad[:3]
        batch, tokens, width = x.shape
        rows = batch * tokens
        if grad is None:
            grad = grad_half.float()
        elif grad_half is not None:
            grad = grad.float() + grad_half.float()
        grad = grad.contiguous()
        dx = torch.empty_like(x) if need_x else None
        dshift = dscale = None
        with _device_ctx(x.device):
            if need_x:
                _adaln_dx[(rows,)](
                    x, scale, stats, grad, dx, tokens, width, rows, scale.stride(0),
                    BLOCK_D=triton.next_power_of_2(width), enable_fp_fusion=False,
                )
            if need_shift or need_scale:
                chunks = triton.cdiv(tokens, _TOKEN_CHUNK)
                col_tiles = triton.cdiv(width, _FEATURE_TILE)
                direct = batch * col_tiles >= _get_num_sms(x.device)
                partial_shape = (batch, width) if direct else (batch, chunks, width)
                dshift = x.new_empty(partial_shape) if need_shift else None
                dscale = x.new_empty(partial_shape) if need_scale else None
                _adaln_param_grads[(batch if direct else batch * chunks, col_tiles)](
                    x, stats if stats is not None else x, grad,
                    dshift if dshift is not None else x, dscale if dscale is not None else x,
                    tokens, width, rows, chunks, CHUNK=_TOKEN_CHUNK, BLOCK_D=_FEATURE_TILE,
                    NEED_SHIFT=need_shift, NEED_SCALE=need_scale, DIRECT=direct, enable_fp_fusion=False,
                )
        return (
            dx,
            (dshift if direct else dshift.sum(dim=1)).to(ctx.shift_dtype) if need_shift else None,
            (dscale if direct else dscale.sum(dim=1)).to(ctx.scale_dtype) if need_scale else None,
            None, None, None,
        )


def _apply_adaln(x, shift, scale, eps, out_dtype, also_bf16=False):
    if torch.is_grad_enabled() and (x.requires_grad or shift.requires_grad or scale.requires_grad):
        return _AdaLNModulate.apply(x, shift, scale, eps, out_dtype, also_bf16)
    out, _, half = _launch_adaln(x, shift, scale, eps, out_dtype, False, also_bf16)
    return (out, half) if also_bf16 else out


def fused_adaln_modulate(x, shift, scale, eps=1e-6, out_dtype=None, *, also_bf16=False):
    """Normalize each token and apply per-image shift and scale."""
    if not can_fuse_adaln(x, shift, scale) or (out_dtype is not None and out_dtype not in _DTYPES):
        out = F.layer_norm(x, (x.shape[-1],), eps=eps) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        result = out if out_dtype is None else out.to(out_dtype)
        return (result, out.to(torch.bfloat16)) if also_bf16 else result
    return _apply_adaln(x, shift, scale, eps, out_dtype if out_dtype is not None else x.dtype, also_bf16)


def _launch_gated(x, gate, y, fp32_product):
    out_dtype = torch.promote_types(x.dtype, torch.promote_types(gate.dtype, y.dtype))
    out = torch.empty_like(x, dtype=out_dtype)
    batch, tokens, width = x.shape
    block = min(1024, triton.next_power_of_2(width))
    with _device_ctx(x.device):
        _gated_fwd[(batch * tokens, triton.cdiv(width, block))](
            x, gate, y, out, tokens, width, gate.stride(0),
            BLOCK=block, FP32_PRODUCT=fp32_product, enable_fp_fusion=False,
        )
    return out


class _GatedResidualAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, y):
        ctx.save_for_backward(gate, y)
        ctx.x_dtype = x.dtype
        ctx.fp32_product = torch.promote_types(gate.dtype, y.dtype) == torch.float32
        return _launch_gated(x, gate, y, ctx.fp32_product)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        gate, y = ctx.saved_tensors
        need_x, need_gate, need_y = ctx.needs_input_grad
        dx = grad.to(ctx.x_dtype) if need_x else None
        if not (need_gate or need_y):
            return dx, None, None
        batch, tokens, width = y.shape
        chunks = triton.cdiv(tokens, _TOKEN_CHUNK)
        col_tiles = triton.cdiv(width, _FEATURE_TILE)
        direct = batch * col_tiles >= _get_num_sms(y.device)
        reduction_shape = (batch, width) if direct else (batch, chunks, width)
        dgate = y.new_empty(reduction_shape, dtype=torch.float32) if need_gate else None
        dy = torch.empty_like(y) if need_y else None
        with _device_ctx(y.device):
            _gated_bwd[(batch if direct else batch * chunks, col_tiles)](
                gate, y, grad.contiguous(), dgate if dgate is not None else y, dy if dy is not None else y,
                tokens, width, chunks, gate.stride(0),
                CHUNK=_TOKEN_CHUNK, BLOCK_D=_FEATURE_TILE, DIRECT=direct, FP32_PRODUCT=ctx.fp32_product,
                NEED_GATE=need_gate, NEED_Y=need_y, enable_fp_fusion=False,
            )
        return dx, (dgate if direct else dgate.sum(dim=1)).to(gate.dtype) if need_gate else None, dy


def fused_gated_residual_add(x, gate, y):
    """Add a per-image gated residual with deterministic gate gradients."""
    if not (
        _usable(x, gate, y) and y.shape == x.shape and y.is_contiguous()
        and gate.shape == (x.shape[0], x.shape[2]) and gate.stride(1) == 1
    ):
        return x + gate.unsqueeze(1) * y
    if torch.is_grad_enabled() and (x.requires_grad or gate.requires_grad or y.requires_grad):
        return _GatedResidualAdd.apply(x, gate, y)
    return _launch_gated(x, gate, y, torch.promote_types(gate.dtype, y.dtype) == torch.float32)
