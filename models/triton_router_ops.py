"""FP32 router calculations with exclusive writes in backward."""

import torch
from torch.autograd.function import once_differentiable

from .triton_grouped_gemm import _device_ctx, _is_triton_interpret, is_triton_available, tl, triton


if is_triton_available():
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _cluster_means_kernel(X, Order, Ends, Mean, D, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
        g = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        start = tl.load(Ends + tl.maximum(g - 1, 0), g > 0, other=0).to(tl.int64)
        end = tl.load(Ends + g).to(tl.int64)
        row = start + tl.arange(0, BLOCK_M).to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
        for _ in range(tl.cdiv(end - start, BLOCK_M)):
            source = tl.load(Order + row, row < end, other=0).to(tl.int64)
            value = tl.load(X + source[:, None] * D + col[None, :],
                            (row < end)[:, None] & (col < D)[None, :], other=0.0)
            acc += value
            row += BLOCK_M
        mean = tl.div_rn(tl.sum(acc, axis=0), tl.maximum(end - start, 1).to(tl.float32))
        tl.store(Mean + g * D + col, mean, col < D)

    @triton.jit
    def _cluster_means_bwd_kernel(
        Grad, Order, Ends, DX, M, D, E,
        BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        g = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        start = tl.load(Ends + tl.maximum(g - 1, 0), g > 0, other=0).to(tl.int64)
        end = tl.load(Ends + tl.minimum(g, E - 1)).to(tl.int64)
        grad = tl.full((BLOCK_D,), 0.0, tl.float32)
        if g < E:
            grad = tl.load(Grad + g * D + col, col < D, other=0.0)
            grad = tl.div_rn(grad, tl.maximum(end - start, 1).to(tl.float32))
        else:
            end = tl.full((), M, tl.int64)
        row = start + tl.arange(0, BLOCK_M).to(tl.int64)
        for _ in range(tl.cdiv(end - start, BLOCK_M)):
            dest = tl.load(Order + row, row < end, other=0).to(tl.int64)
            tl.store(DX + dest[:, None] * D + col[None, :], grad[None, :],
                     (row < end)[:, None] & (col < D)[None, :])
            row += BLOCK_M

    @triton.jit
    def _cosine_kernel(
        X, Image, Centers, Scores, InvNorm, Active, T, D, E,
        BLOCK_D: tl.constexpr, ALL_COND: tl.constexpr, SAVE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        source = row
        if not ALL_COND:
            source = tl.load(Image + row // T).to(tl.int64) * T + row % T
        col = tl.arange(0, BLOCK_D).to(tl.int64)
        token = tl.load(X + source * D + col, col < D, other=0.0)
        length = tl.sqrt_rn(tl.sum(token * token, axis=0))
        denominator = tl.maximum(length, 1e-12)
        unit = tl.div_rn(token, denominator)
        if SAVE:
            tl.store(InvNorm + row, tl.div_rn(1.0, denominator))
            tl.store(Active + row, length >= 1e-12)
        for expert in range(E):
            center = tl.load(Centers + tl.full((), expert, tl.int64) * D + col, col < D, other=0.0,
                             cache_modifier=".ca")
            tl.store(Scores + row * E + expert, tl.sum(unit * center, axis=0))

    @triton.jit
    def _corrector_exp(x, INTERPRET: tl.constexpr):
        if INTERPRET:
            # Triton's CPU interpreter maps exp to NumPy and has no libdevice.
            return tl.exp(x)
        return libdevice.exp(x)

    @triton.jit
    def _corrector_silu_fwd(
        Ref, Score, Sample, Token, Out, Pre, T, D,
        BLOCK: tl.constexpr, ADD_TOKEN: tl.constexpr, SAVE: tl.constexpr, INTERPRET: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        i = row * D + col
        live = col < D
        r = tl.load(Ref + i, live, other=0.0).to(tl.float32)
        s = tl.load(Score + i, live, other=0.0).to(tl.float32)
        sample = tl.load(Sample + (row // T) * D + col, live, other=0.0).to(tl.float32)
        pre = (r + s).to(Out.dtype.element_ty).to(tl.float32)
        pre = (pre + sample).to(Out.dtype.element_ty).to(tl.float32)
        if ADD_TOKEN:
            token = tl.load(Token + i, live, other=0.0).to(tl.float32)
            pre = (pre + token).to(Out.dtype.element_ty).to(tl.float32)
        if SAVE:
            tl.store(Pre + i, pre, live)
        tl.store(Out + i, tl.div_rn(pre, 1.0 + _corrector_exp(-pre, INTERPRET)), live)

    @triton.jit
    def _corrector_silu_bwd(
        Grad, Pre, DInputs, DSample, T, D,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
        NEED_INPUTS: tl.constexpr, NEED_SAMPLE: tl.constexpr,
        INTERPRET: tl.constexpr,
    ):
        batch = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        token = tl.arange(0, BLOCK_T).to(tl.int64)
        acc = tl.zeros((BLOCK_T, BLOCK_D), tl.float32)
        for _ in range(tl.cdiv(T, BLOCK_T)):
            i = (batch * T + token[:, None]) * D + col[None, :]
            live = (token < T)[:, None] & (col < D)[None, :]
            pre = tl.load(Pre + i, live, other=0.0).to(tl.float32)
            grad = tl.load(Grad + i, live, other=0.0).to(tl.float32)
            sig = tl.div_rn(1.0, 1.0 + _corrector_exp(-pre, INTERPRET))
            dpre = (grad * (sig * (1.0 + pre * (1.0 - sig)))).to(Pre.dtype.element_ty)
            if NEED_INPUTS:
                tl.store(DInputs + i, dpre, live)
            if NEED_SAMPLE:
                acc += dpre.to(tl.float32)
            token += BLOCK_T
        if NEED_SAMPLE:
            tl.store(DSample + batch * D + col, tl.sum(acc, axis=0), col < D)


class _ClusterMeans(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, order, ends):
        x = x.contiguous()
        experts, width = ends.numel(), x.shape[1]
        mean = x.new_empty((experts, width))
        with _device_ctx(x.device):
            _cluster_means_kernel[(experts, triton.cdiv(width, 32))](
                x, order, ends, mean, width, BLOCK_M=16, BLOCK_D=32, enable_fp_fusion=False,
            )
        ctx.save_for_backward(order, ends)
        ctx.tokens = x.shape[0]
        return mean

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        order, ends = ctx.saved_tensors
        grad = grad.to(torch.float32).contiguous()
        experts, width = grad.shape
        dx = grad.new_empty((ctx.tokens, width))
        with _device_ctx(grad.device):
            _cluster_means_bwd_kernel[(experts + 1, triton.cdiv(width, 32))](
                grad, order, ends, dx, ctx.tokens, width, experts,
                BLOCK_M=16, BLOCK_D=32, enable_fp_fusion=False,
            )
        return dx, None, None


def segmented_cluster_means(x, order, ends):
    return _ClusterMeans.apply(x, order, ends)


def _launch_cosine(x, images, centers, save):
    batch, tokens, width = x.shape
    rows = tokens * (batch if images is None else images.numel())
    scores = x.new_empty((rows, centers.shape[0]))
    inv = x.new_empty(rows) if save else None
    active = x.new_empty(rows, dtype=torch.bool) if save else None
    if rows:
        with _device_ctx(x.device):
            _cosine_kernel[(rows,)](
                x, images if images is not None else x, centers, scores,
                inv if inv is not None else x, active if active is not None else x,
                tokens, width, centers.shape[0], BLOCK_D=triton.next_power_of_2(width),
                ALL_COND=images is None, SAVE=save, enable_fp_fusion=False,
            )
    return scores, inv, active


class _CosineRouter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, images, centers):
        scores, inv, active = _launch_cosine(x, images, centers, True)
        ctx.save_for_backward(x, images, centers, scores, inv, active)
        return scores

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, images, centers, scores, inv, active = ctx.saved_tensors
        grad = grad.to(x.dtype)
        tokens = (x if images is None else x.index_select(0, images)).reshape(-1, x.shape[-1])
        unit = tokens * inv[:, None]
        dx = dc = None
        with torch.autocast(device_type=x.device.type, enabled=False):
            if ctx.needs_input_grad[0]:
                projection = (grad * scores).sum(dim=1) * active.to(grad.dtype)
                part = ((grad @ centers) - unit * projection[:, None]) * inv[:, None]
                part = part.reshape(-1, x.shape[1], x.shape[-1])
                dx = part if images is None else torch.zeros_like(x).index_copy_(0, images, part)
            if ctx.needs_input_grad[2]:
                dc = grad.T @ unit
        return dx, None, dc


def fused_cosine_router(x, images, normalized_centers):
    """Compute IEEE FP32 scores directly from the original conditional rows."""
    if torch.is_grad_enabled() and (x.requires_grad or normalized_centers.requires_grad):
        return _CosineRouter.apply(x, images, normalized_centers)
    return _launch_cosine(x, images, normalized_centers, False)[0]


def _corrector_silu(ref, score, sample, token, tokens, save):
    rows, width = ref.shape
    out = torch.empty_like(ref)
    pre = torch.empty_like(ref) if save else None
    with _device_ctx(ref.device):
        _corrector_silu_fwd[(rows, triton.cdiv(width, 256))](
            ref, score, sample, token if token is not None else ref, out, pre if save else out,
            tokens, width, BLOCK=256, ADD_TOKEN=token is not None, SAVE=save,
            INTERPRET=_is_triton_interpret(), enable_fp_fusion=False,
        )
    return out, pre


class _CorrectorSilu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ref, score, sample, token, tokens):
        out, pre = _corrector_silu(ref, score, sample, token, tokens, True)
        ctx.save_for_backward(pre)
        ctx.tokens = tokens
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (pre,) = ctx.saved_tensors
        need_ref, need_score, need_sample, need_token, _ = ctx.needs_input_grad
        need_inputs = need_ref or need_score or need_token
        rows, width = grad.shape
        batch = rows // ctx.tokens
        di = torch.empty_like(pre) if need_inputs else None
        ds = pre.new_empty((batch, width)) if need_sample else None
        with _device_ctx(grad.device):
            _corrector_silu_bwd[(batch, triton.cdiv(width, 32))](
                grad.contiguous(), pre, di if need_inputs else pre, ds if need_sample else pre,
                ctx.tokens, width, BLOCK_T=16, BLOCK_D=32,
                NEED_INPUTS=need_inputs, NEED_SAMPLE=need_sample,
                INTERPRET=_is_triton_interpret(), enable_fp_fusion=False,
            )
        return di if need_ref else None, di if need_score else None, ds, di if need_token else None, None


def fused_corrector_silu(ref, score, sample, token, tokens):
    operands = (ref, score, sample) if token is None else (ref, score, sample, token)
    if torch.is_grad_enabled() and any(t.requires_grad for t in operands):
        return _CorrectorSilu.apply(ref, score, sample, token, tokens)
    return _corrector_silu(ref, score, sample, token, tokens, False)[0]
