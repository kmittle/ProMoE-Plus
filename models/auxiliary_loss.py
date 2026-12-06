import math
from contextlib import contextmanager
from numbers import Real

import torch
from torch.utils._python_dispatch import (
    TorchDispatchMode,
    _get_current_dispatch_mode_stack,
)


class _AuxiliaryLossBackwardMode(TorchDispatchMode):
    """Carry backward settings in the mode stack copied to autograd workers."""

    def __init__(self, scale, suppressed):
        super().__init__()
        self.scale = scale
        self.suppressed = suppressed

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


def _backward_settings():
    for mode in reversed(_get_current_dispatch_mode_stack()):
        if isinstance(mode, _AuxiliaryLossBackwardMode):
            return mode.scale, mode.suppressed
    return None, False


@contextmanager
def _auxiliary_loss_backward_settings(*, scale=None, suppress=False):
    previous = _backward_settings()
    previous_scale, previous_suppression = previous
    active_scale = 1.0 if previous_scale is None else previous_scale
    settings = (active_scale if scale is None else scale, previous_suppression or suppress)
    if (
        (previous_scale is None and settings == (1.0, False))
        or (previous_scale is not None and settings == previous)
    ):
        yield
        return
    with _AuxiliaryLossBackwardMode(*settings):
        yield


def suppress_auxiliary_loss_backward():
    """Temporarily pass gradients through without injecting auxiliary losses."""
    return _auxiliary_loss_backward_settings(suppress=True)


def scale_auxiliary_loss_backward(scale):
    """Override the auxiliary gradient multiplier for the enclosed backward calls."""
    if isinstance(scale, bool) or not isinstance(scale, Real):
        raise TypeError("auxiliary loss backward scale must be a real number")
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("auxiliary loss backward scale must be finite and positive")
    return _auxiliary_loss_backward_settings(scale=scale)


def backward_with_auxiliary_loss(loss, scaler, grad_mix):
    """Apply the training loss multiplier to both explicit and injected losses."""
    scaled_loss = scaler.scale(loss / grad_mix)
    scale = scaler.get_scale() if scaler.is_enabled() else 1.0
    with scale_auxiliary_loss_backward(scale / grad_mix):
        scaled_loss.backward()


class AddAuxiliaryLoss(torch.autograd.Function):
    """Pass through activations and inject a scalar auxiliary loss in backward."""

    @staticmethod
    def forward(ctx, x, loss):
        assert loss.numel() == 1
        ctx.dtype = loss.dtype
        ctx.required_aux_loss = loss.requires_grad
        return x

    @staticmethod
    def backward(ctx, grad_output):
        grad_loss = None
        if ctx.required_aux_loss:
            scale, suppressed = _backward_settings()
            if scale is None:
                scale = 1.0
            if not suppressed:
                grad_loss = torch.ones(1, dtype=ctx.dtype, device=grad_output.device)
                if scale != 1.0:
                    # Multiplication lets AMP detect overflow in a low-precision loss.
                    grad_loss.mul_(scale)
        return grad_output, grad_loss
