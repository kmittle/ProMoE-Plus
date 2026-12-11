"""Deterministic permutations and epilogues for padded and unpadded MoE."""

import torch
from torch.autograd.function import once_differentiable

from .triton_grouped_gemm import (
    _device_ctx, _epilogue_grads, _launch_dw, _unpack_weight_grads, is_triton_available, tl, triton,
)


if is_triton_available():
    from .triton_grouped_gemm import _gelu_tanh_sigmoid, _merge_down_output

    @triton.jit
    def _padded_rows(raw_ptr, padded_ptr, base, row, experts, BLOCK_E: tl.constexpr):
        e = tl.arange(0, BLOCK_E)
        ends = tl.load(padded_ptr + e, e < experts, other=2147483647)
        g = tl.minimum(tl.sum((ends <= base).to(tl.int32), axis=0), experts - 1).to(tl.int64)
        previous = tl.maximum(g - 1, 0)
        pad_start = tl.load(padded_ptr + previous, g > 0, other=0).to(tl.int64)
        raw_start = tl.load(raw_ptr + previous, g > 0, other=0).to(tl.int64)
        raw_end = tl.load(raw_ptr + g).to(tl.int64)
        slots = row - pad_start + raw_start
        return g, slots, slots < raw_end

    @triton.jit
    def _permute_cast_kernel(
        X, Order, Raw, Pad, Out, Rows, OrderRows, D, Experts, Repeats: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_E: tl.constexpr,
        PADDED: tl.constexpr, REVERSE: tl.constexpr,
    ):
        base = tl.program_id(0).to(tl.int64) * BLOCK_M
        row = base + tl.arange(0, BLOCK_M).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        if PADDED:
            _, slots, real = _padded_rows(Raw, Pad, base, row, Experts, BLOCK_E)
        else:
            slots = row
            real = row < Rows
        real = real & (row < Rows)
        order = tl.load(Order + slots, real, other=0).to(tl.int64)
        live = real[:, None] & (col < D)[None, :]
        if REVERSE:
            data = tl.load(X + row[:, None] * D + col[None, :], live, other=0.0)
            tl.store(Out + order[:, None] * D + col[None, :], data, live)
            if PADDED:
                tail_start = tl.load(Raw + Experts - 1).to(tl.int64)
                if tail_start + base < OrderRows:
                    tail_slots = tail_start + row
                    tail_valid = tail_slots < OrderRows
                    tail_order = tl.load(Order + tail_slots, tail_valid, other=0).to(tl.int64)
                    tl.store(Out + tail_order[:, None] * D + col[None, :], 0.0,
                             tail_valid[:, None] & (col < D)[None, :])
        else:
            data = tl.load(X + (order // Repeats)[:, None] * D + col[None, :], live, other=0.0)
            tl.store(Out + row[:, None] * D + col[None, :], data, (row < Rows)[:, None] & (col < D)[None, :])

    @triton.jit
    def _padded_bias_gelu_kernel(
        H, Bias, Raw, Pad, Pre, Rows, D, Experts,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_E: tl.constexpr,
        HAS_BIAS: tl.constexpr, SAVE_PRE: tl.constexpr,
    ):
        base = tl.program_id(0).to(tl.int64) * BLOCK_M
        row = base + tl.arange(0, BLOCK_M).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        g, _, real = _padded_rows(Raw, Pad, base, row, Experts, BLOCK_E)
        live = real[:, None] & (row < Rows)[:, None] & (col < D)[None, :]
        offsets = row[:, None] * D + col[None, :]
        value = tl.load(H + offsets, live, other=0.0).to(tl.float32)
        if HAS_BIAS:
            value += tl.load(Bias + g * D + col, col < D, other=0.0)[None, :]
        if SAVE_PRE:
            tl.store(Pre + offsets, value, live)
        out = tl.where(live, value * _gelu_tanh_sigmoid(value), 0.0)
        tl.store(H + offsets, out, (row < Rows)[:, None] & (col < D)[None, :])

    @triton.jit
    def _unpad_weight_kernel(
        Y, Bias, Weights, Order, Raw, Pad, Shared, Residual, Gate, Out, Aux,
        Rows, OrderRows, D, Experts, T: tl.constexpr, gs,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_E: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SHARED: tl.constexpr, HAS_RESIDUAL: tl.constexpr, SAVE_AUX: tl.constexpr,
    ):
        base = tl.program_id(0).to(tl.int64) * BLOCK_M
        row = base + tl.arange(0, BLOCK_M).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        g, slots, real = _padded_rows(Raw, Pad, base, row, Experts, BLOCK_E)
        valid = real & (row < Rows)
        live = valid[:, None] & (col < D)[None, :]
        value = tl.load(Y + row[:, None] * D + col[None, :], live, other=0.0).to(tl.float32)
        if HAS_BIAS:
            value += tl.load(Bias + g * D + col, col < D, other=0.0)[None, :]
        if SAVE_AUX:
            tl.store(Aux + slots[:, None] * D + col[None, :], value, live)
        scale = tl.load(Weights + slots, valid, other=0.0)
        order = tl.load(Order + slots, valid, other=0).to(tl.int64)
        out = _merge_down_output(value * scale[:, None], order, col, live, Shared, Residual, Gate,
                                 D, gs, T, HAS_SHARED, HAS_RESIDUAL)
        tl.store(Out + order[:, None] * D + col[None, :], out, live)

        # Inactive sorted slots have no projection, but still have a shared path.
        tail_start = tl.load(Raw + Experts - 1).to(tl.int64)
        if tail_start + base < OrderRows:
            tail_slots = tail_start + row
            tail_valid = tail_slots < OrderRows
            tail_live = tail_valid[:, None] & (col < D)[None, :]
            tail_order = tl.load(Order + tail_slots, tail_valid, other=0).to(tl.int64)
            if SAVE_AUX:
                tl.store(Aux + tail_slots[:, None] * D + col[None, :], 0.0, tail_live)
            out = _merge_down_output(tl.zeros((BLOCK_M, BLOCK_N), tl.float32), tail_order, col, tail_live,
                                     Shared, Residual, Gate, D, gs, T, HAS_SHARED, HAS_RESIDUAL)
            tl.store(Out + tail_order[:, None] * D + col[None, :], out, tail_live)


def _grid(rows, width, block_n=32):
    return triton.cdiv(rows, 16), triton.cdiv(width, block_n)


def _permute_cast(x, order, raw, pad, padded_rows, repeats, dtype, reverse):
    width = x.shape[1]
    block_n = min(128, triton.next_power_of_2(width))
    rows = padded_rows if pad is not None else order.numel()
    out = x.new_empty((order.numel() if reverse else rows, width), dtype=dtype)
    launch_rows = max(rows, order.numel()) if reverse else rows
    with _device_ctx(x.device):
        _permute_cast_kernel[_grid(launch_rows, width, block_n)](
            x.contiguous(), order, raw if raw is not None else order, pad if pad is not None else order,
            out, rows, order.numel(), width, raw.numel() if raw is not None else 1, 1 if reverse else repeats,
            BLOCK_M=16, BLOCK_N=block_n, BLOCK_E=triton.next_power_of_2(raw.numel()) if raw is not None else 1,
            PADDED=pad is not None, REVERSE=reverse,
        )
    return out


class _PermuteCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, order, raw, pad, padded_rows, repeats, dtype):
        ctx.save_for_backward(order, raw, pad)
        ctx.input_shape = x.shape
        ctx.input_dtype = x.dtype
        ctx.repeats = repeats
        ctx.padded_rows = padded_rows
        return _permute_cast(x, order, raw, pad, padded_rows, repeats, dtype, False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        order, raw, pad = ctx.saved_tensors
        dx = _permute_cast(grad, order, raw, pad, ctx.padded_rows, 1, ctx.input_dtype, True)
        if ctx.repeats != 1:
            dx = dx.reshape(ctx.input_shape[0], ctx.repeats, ctx.input_shape[1]).sum(dim=1)
        return dx, None, None, None, None, None, None


def gather_cast_expert_rows(x, order, repeats, dtype, *, raw=None, pad=None, padded_rows=0):
    return _PermuteCast.apply(x, order, raw, pad, padded_rows, repeats, dtype)


def _cutlass_projection(op, x, packed, offs, pass_out_dtype):
    if pass_out_dtype:
        return op(x, packed, offs=offs, out_dtype=x.dtype)
    return op(x, packed, offs=offs)


class _PaddedExpertProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, packed, offs, op, pass_out_dtype, *original_weights):
        ctx.save_for_backward(x, packed, offs)
        ctx.op = op
        ctx.pass_out_dtype = pass_out_dtype
        return _cutlass_projection(op, x, packed, offs, pass_out_dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, packed, offs = ctx.saved_tensors
        needs = ctx.needs_input_grad
        grad = grad.contiguous()
        dx = dw = None
        if needs[0]:
            weights_t = packed.transpose(-2, -1)
            if packed.is_contiguous():
                weights_t = weights_t.contiguous()
            dx = _cutlass_projection(ctx.op, grad, weights_t, offs, ctx.pass_out_dtype)
        if any(needs[5:]):
            dw = _launch_dw(x, grad, offs, like_b=packed, out_dtype=torch.float32)
        return dx, None, None, None, None, *_unpack_weight_grads(dw, needs[5:])


def project_padded_experts(op, x, packed, offs, pass_out_dtype, original_weights):
    if original_weights and (x.requires_grad or any(p.requires_grad for p in original_weights)):
        return _PaddedExpertProjection.apply(x, packed, offs, op, pass_out_dtype, *original_weights)
    return _cutlass_projection(op, x, packed, offs, pass_out_dtype)


def _padded_gelu(h, bias, raw, pad, save):
    rows, width = h.shape
    pre = h.new_empty(h.shape, dtype=torch.float32) if save else None
    with _device_ctx(h.device):
        _padded_bias_gelu_kernel[_grid(rows, width)](
            h, bias if bias is not None else h, raw, pad, pre if pre is not None else h,
            rows, width, raw.numel(), BLOCK_M=16, BLOCK_N=32, BLOCK_E=triton.next_power_of_2(raw.numel()),
            HAS_BIAS=bias is not None, SAVE_PRE=save, enable_fp_fusion=False,
        )
    return pre


class _PaddedBiasGelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, bias, raw, pad, real_rows):
        ctx.mark_dirty(h)
        pre = _padded_gelu(h, bias, raw, pad, True)
        ctx.save_for_backward(pre, raw, pad)
        ctx.real_rows = real_rows
        return h

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        pre, raw, pad = ctx.saved_tensors
        dy, db, _ = _epilogue_grads(
            grad, pre, raw, grad.dtype, padded=pad, real_rows=ctx.real_rows,
            need_dy=ctx.needs_input_grad[0], need_bias=ctx.needs_input_grad[1],
        )
        return dy, db, None, None, None


def padded_bias_gelu(h, bias, raw, pad, real_rows):
    h = h.contiguous()
    if torch.is_grad_enabled() and (h.requires_grad or (bias is not None and bias.requires_grad)):
        return _PaddedBiasGelu.apply(h, bias, raw, pad, real_rows)
    _padded_gelu(h, bias, raw, pad, False)
    return h


def _unpad_weight(y, bias, weights, order, raw, pad, shared, residual, gate, save):
    rows, width = y.shape
    out = y.new_empty((order.numel(), width), dtype=torch.float32)
    aux = torch.empty_like(out) if save else None
    if out.numel() == 0:
        return out, aux
    with _device_ctx(y.device):
        _unpad_weight_kernel[_grid(max(rows, order.numel()), width)](
            y.contiguous(), bias if bias is not None else y, weights, order, raw, pad,
            shared if shared is not None else y, residual if residual is not None else y,
            gate if gate is not None else y, out, aux if aux is not None else out,
            rows, order.numel(), width, raw.numel(), order.numel() // gate.shape[0] if gate is not None else 1,
            gate.stride(0) if gate is not None else 1,
            BLOCK_M=16, BLOCK_N=32, BLOCK_E=triton.next_power_of_2(raw.numel()),
            HAS_BIAS=bias is not None, HAS_SHARED=shared is not None, HAS_RESIDUAL=residual is not None,
            SAVE_AUX=save, enable_fp_fusion=False,
        )
    return out, aux


class _UnpadBiasWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, bias, weights, order, raw, pad, shared):
        out, aux = _unpad_weight(y, bias, weights, order, raw, pad, shared, None, None, ctx.needs_input_grad[2])
        ctx.save_for_backward(aux, weights, order, raw, pad)
        ctx.padded_rows, ctx.y_dtype = y.shape[0], y.dtype
        ctx.shared_dtype = shared.dtype if shared is not None else None
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        aux, weights, order, raw, pad = ctx.saved_tensors
        need_y, need_bias, need_weights, _, _, _, need_shared = ctx.needs_input_grad
        dy, db, dw = _epilogue_grads(
            grad, aux, raw, ctx.y_dtype, order=order, weights=weights, padded=pad,
            padded_rows=ctx.padded_rows, need_dy=need_y, need_bias=need_bias, need_weights=need_weights,
        )
        return dy, db, dw, None, None, None, grad.to(ctx.shared_dtype) if need_shared else None


def unpad_bias_weight_unpermute(y, bias, weights, order, raw, pad, *, shared=None, residual=None, gate=None):
    if (residual is None) != (gate is None):
        raise ValueError("residual and gate must be provided together")
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (y, bias, weights, shared, residual, gate)):
        if residual is not None:
            raise ValueError("fused residual requires no gradients")
        return _UnpadBiasWeight.apply(y, bias, weights, order, raw, pad, shared)
    return _unpad_weight(y, bias, weights, order, raw, pad, shared, residual, gate, False)[0]
