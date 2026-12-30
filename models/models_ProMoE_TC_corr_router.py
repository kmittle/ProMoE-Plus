"""ProMoE-TC whose prototype routing gets an additive correction computed from
the model's own estimate of the clean latent ("correction router").

In every MoE block a small MLP, the corrector, turns four inputs into a
correction ``delta`` of the routed-expert scores:

* ``e``: the patch embedding (``x_embedder`` + ``pos_embed``) of a reference
  estimate of the clean latent, ``x0_hat``, at the token's position;
* ``s``: the block's raw token-prototype cosines;
* ``c``: the sample's conditioning ``t_emb + y_emb`` (the adaLN input);
* ``r``: the timestep embedding of the reference's noise level ``sigma_ref``.

The backbone inputs are detached by default (``detach_inputs: True``); setting
``detach_inputs: False`` keeps the autograd graphs on the active corrector
inputs (``e``, ``s``, ``c``, ``r`` in ``sigma_ref`` mode, and ``h``) so
corrector gradients flow back into the backbone while auxiliary
reference-generation passes remain under ``no_grad``. Optional
``use_token_input`` adds a projection of the current token (detached unless
``detach_inputs: False``). Optional ``use_reference_dwconv`` learns a depthwise
residual on the reference patch embeddings before adding position embeddings.
Optional ``use_reference_embedding``, ``use_score_input``, ``use_condition_input``
and ``use_reference_sigma_input`` (all True by default) mask the corresponding
entire input with zeros in training and sampling. The projections and their
initialization are retained, including the reference projection's bias. Original
cosines still enter actual routing, and the DiT backbone adaLN still receives
the real conditioning ``c = t + y``.
Each input is projected to ``hidden_dim``, the projections are summed, then
SiLU and a linear map to the expert scores; that output layer starts at zero.
Optional affine-free ``input_norm`` normalizes learned embeddings, current
tokens, the sinusoidal ``delta_sigma`` input and each token's vector of
expert cosines. Only the corrector's score projection uses normalized
cosines. Set ``normalize_delta_sigma: false`` (default True) to pass the
raw sinusoidal encoding through while keeping the other input norms.
This flag leaves ``sigma_ref`` and ``log_gap`` unchanged.
Before SiLU, ``hidden_norm`` learns a scale and, for
LayerNorm, a bias. After SiLU, ``post_act_norm`` is affine-free.
Each independently accepts ``none`` (default), ``layernorm``, or ``rmsnorm``.
Optional ``delta_bound`` applies scaled tanh before ``delta_zero_mean`` subtracts
the token's mean correction. Centering can increase the final absolute value
relative to the tanh bound. These four mechanisms are off by default.
Expert selection takes the top-k of ``s + delta``, and the selected expert's
output is weighted by ``s_sel + delta_sel``.  The clean-route KL combination
can opt into raw selected cosines for that output gate while retaining the
corrected selection.  The routing-contrastive loss
groups its clusters by that corrected selection; its InfoNCE matrix
(prototypes against cluster means) is the conference one.

The corrector's reference-time input is the timestep embedding of
``sigma_ref`` by default.  ``reference_time_mode: log_gap`` replaces only
that input with a fixed 66-dimensional encoding of the continuous gap between
the current timestep and ``sigma_ref``; ``reference_time_mode: delta_sigma``
replaces only that input with a fixed ``hidden_size``-dimensional standard
sinusoidal embedding of ``1000 * max(sigma_ref - sigma, 0)`` without passing
through the backbone ``t_embedder`` MLP.

The reference.  By default, at sampling step i it is the previous step's conditional
prediction, ``x0_hat = x_{i-1} - sigma_{i-1} * v_{i-1}`` with
``sigma_ref = sigma_{i-1}`` (sample.py carries it over); the first step has
none (``x0_hat = 0``, ``sigma_ref = 1``). The sampling-only switch
``corr_reference_velocity=cfg`` instead extrapolates with the CFG-fused velocity.
With ``corr_skip_first_step_corrector=True``, the first conditional pass
routes directly by its base scores.
A training step has no previous
step, so the model builds one for each prototype-routed image.  With
probability ``no_reference_prob`` the image gets no reference.  Otherwise a gap
``k`` is drawn uniformly from ``skip_intervals``, in thousandths of sigma (one
Euler step of a ``1000 / k``-step sampler), and ``sigma_ref = min(sigma +
k / 1000, 1)``.  By default (``previous_state_mode: model_velocity``), two
no-grad passes without reference then step back along the model's own velocity:

    v = model(x_t, sigma);   x_prev = x_t + (sigma_ref - sigma) * v
    x0_hat = x_prev - sigma_ref * model(x_prev, sigma_ref)

The optional training flag ``zero_reference_at_t1000`` (default False) also
zeros the student's reference at exactly t=1000, irrespective of the dropout
draw. With ``no_reference_prob: 0`` all other conditional images keep their
reference, including those whose reference sigma was clamped to 1. This does
not mask the estimated teacher input or change the timestep distribution.
Previous-step sampling already starts with no reference at t=1000.

``reference_dropout_mode: null_class`` uses the same draw but gives selected
student images valid references at the original sigma_ref. By default only
the endpoint velocity uses the null class. The independent training flag
``previous_state_null_class`` switches the rollback velocity to the null class.
The ``estimated`` teacher keeps the conditional endpoint estimate, while
``estimated_null`` shares the student's null estimate before endpoint masking.
Because every selected image still receives a valid reference, ``null_class``
allows ``no_reference_prob`` in ``[0, 1]`` (with ``1.0`` switching every
non-endpoint conditional image's reference estimate to the null class), while
``zero`` continues to require ``[0, 1)``.
This option is training-only and supports both previous-state constructions.

``x_prev`` is a function of ``x_t`` alone, as the previous point of a sampling
trajectory is a function of the current one.  Building it from the clean
latent with the same noise instead would put both points on the straight
conditional path, which two points determine together with its clean end, and
the reference would leak the target.

The training-only ablation ``previous_state_mode: same_noise`` deliberately
builds that leaking previous state, from the exact clean latent ``z`` and noise
used for ``x_t``:

    x_prev = (1 - sigma_ref) * z + sigma_ref * noise
    x0_hat = x_prev - sigma_ref * model(x_prev, sigma_ref)

This uses one no-grad pass instead of two. Only the previous-state construction
changes: the gap and no-reference draws, the reference formula
``x0_hat = x_prev - sigma_ref * v(x_prev)``, and the sampling path stay the same.

``reference_mode: current`` instead predicts a no-reference velocity at x_t
and extrapolates directly to the clean endpoint, with one auxiliary training
pass. It retains the image-wise reference dropout. Sampling computes a fresh
preliminary CFG-fused velocity at every current x,t, then runs the corrected
conditional prediction. Its unconditional prediction can be reused in both
CFG fusions. Gap draws are retained for RNG parity but do not affect this mode.

``reference_mode: current_history`` first builds the previous-mode reference
in training, then uses it in a no-grad prediction at the current x,t to form
the final current-point reference (three auxiliary passes). Sampling instead
seeds this current prediction with the previous step's final CFG estimate.
``reference_mode: current_refined`` makes a no-reference current prediction,
then one more current prediction conditioned on that estimate (two auxiliary
passes). Sampling follows the same two-round construction at unchanged x,t.
Both modes retain student reference dropout, detach all auxiliary estimates,
and run a final student prediction. All current modes use sigma_ref=sigma for
the final reference. Their sampling starts from an empty seed at the first
step, then builds a current reference as the original current mode does.

The coin and the gaps come from a generator train.py seeds from the run's
seed and the micro-batch's position (step, micro-step, rank) alone, so the
global RNG stream (data, noise, sigma and label dropout) is the conference
model's, and a resumed run draws what an uninterrupted one does.  Dropped
labels must go to the uncond expert (``use_uncond_expert``), which never
routes with a reference, in training as in sampling.
The corrector is built and initialised without touching the global RNG and
outputs exactly zero at step 0, so the first training step of a fresh model
routes, predicts and updates the conference weights exactly as
``ProMoE_TC_B``'s does; from then on the corrector learns.
"""

import contextlib
from dataclasses import dataclass
import math
from numbers import Real
import threading

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import PatchEmbed

from .models_ProMoE_TC import (
    AddAuxiliaryLoss,
    _dit_partition_map,
    _moe_runtime_state,
    _select_all_batch,
    _select_batch,
    _tensor_version,
    moe_ffn_forward,
    build_all_cond_label_partition,
    build_contiguous_split_label_partition,
    build_label_partition,
    build_label_partition_from_tensors,
)
from .models_ProMoE_TC import SparseMoeBlock as ConferenceSparseMoeBlock
from .models_ProMoE_TC_clean_route import independent_teacher_tail
from .moe_grouped_gemm import grouped_moe_nograd_weight_cache, reuse_packed_weights_in_student
from .modules import (
    Attention, FinalLayer, LabelEmbedder, Mlp, MoeMLP, TimestepEmbedder, adaln_modulate,
    get_2d_sincos_pos_embed, has_forward_hooks, has_module_hooks, modulation_from_condition, precompute_modulation_silu,
)
from .triton_dit_kernels import fused_gated_residual_add
from .triton_dit_kernels import _usable as _can_use_triton_ops
from .triton_router_ops import fused_corrector_silu

try:
    from torch.utils._python_dispatch import _get_current_dispatch_mode
except Exception:  # pragma: no cover
    _get_current_dispatch_mode = None

_ARE_FUNCTORCH_TRANSFORMS_ACTIVE = getattr(torch._C, "_are_functorch_transforms_active", None)
_IS_FUNCTIONAL_TENSOR = getattr(torch, "_is_functional_tensor", None)
_IS_TORCH_FUNCTION_MODE_ENABLED = getattr(torch._C, "_is_torch_function_mode_enabled", None)

_SKIP_INTERVAL_CACHE_LOCK = threading.Lock()
_SKIP_INTERVAL_CACHE: dict[tuple[tuple[int, ...], torch.device], torch.Tensor] = {}
_REFERENCE_INDEX_LOCAL = threading.local()


def _upload_reference_indices(indices, device):
    if device.type != "cuda":
        return torch.tensor(indices, device=device, dtype=torch.long)
    slots = getattr(_REFERENCE_INDEX_LOCAL, "slots", None)
    if slots is None:
        slots = _REFERENCE_INDEX_LOCAL.slots = {}
    buffer, finished = slots.get(device, (None, None))
    count = len(indices)
    if finished is not None and not finished.query():
        # The preceding DMA may still be reading the cached buffer.
        buffer = torch.empty(count, dtype=torch.long, pin_memory=True)
        finished = None
    elif buffer is None or buffer.numel() < count:
        buffer = torch.empty(count, dtype=torch.long, pin_memory=True)
        finished = torch.cuda.Event()
        slots[device] = buffer, finished
    buffer = buffer[:count]
    buffer.copy_(torch.tensor(indices, dtype=torch.long))
    result = buffer.to(device, non_blocking=True)
    if finished is not None:
        finished.record(torch.cuda.current_stream(device))
    return result


def _get_skip_interval_gaps(
    skip_intervals: tuple[int, ...],
    device: torch.device,
    *,
    allow_cache: bool = True,
) -> torch.Tensor:
    # Short-circuit compiler/JIT checks before runtime mode probes so
    # torch.compile(fullgraph=True), torch.export, and torch.jit.trace stay graph-break-free.
    if (
        not allow_cache
        or device.type == "meta"
        or (hasattr(torch, "compiler") and torch.compiler.is_compiling())
        or torch.jit.is_tracing()
        or (_get_current_dispatch_mode is not None and _get_current_dispatch_mode() is not None)
        or (_IS_TORCH_FUNCTION_MODE_ENABLED is not None and bool(_IS_TORCH_FUNCTION_MODE_ENABLED()))
        or (_ARE_FUNCTORCH_TRANSFORMS_ACTIVE is not None and bool(_ARE_FUNCTORCH_TRANSFORMS_ACTIVE()))
    ):
        return torch.tensor(skip_intervals, dtype=torch.float32, device=device) / NUM_TRAIN_TIMESTEPS
    cache_key = (skip_intervals, device)
    with _SKIP_INTERVAL_CACHE_LOCK:
        gaps = _SKIP_INTERVAL_CACHE.get(cache_key)
    if gaps is None:
        with torch.inference_mode(False), torch.no_grad():
            gaps = torch.tensor(skip_intervals, dtype=torch.float32, device=device) / NUM_TRAIN_TIMESTEPS
        is_plain_tensor = (
            type(gaps) is torch.Tensor
            and not (_IS_FUNCTIONAL_TENSOR is not None and bool(_IS_FUNCTIONAL_TENSOR(gaps)))
        )
        if is_plain_tensor:
            if device.type == "cuda":
                # One-time sync on cold CUDA publication so other streams
                # never observe an in-flight skip-interval tensor.
                torch.cuda.current_stream(device).synchronize()
            with _SKIP_INTERVAL_CACHE_LOCK:
                gaps = _SKIP_INTERVAL_CACHE.setdefault(cache_key, gaps)
    return gaps


@dataclass(frozen=True)
class _ReferenceStepPlan:
    student_partition: object
    routed: torch.Tensor
    use_reference: torch.Tensor
    previous_sigmas: torch.Tensor
    null_reference: torch.Tensor | None
    routed_ids: tuple[int, ...]
    estimate_ids: tuple[int, ...]
    dropped_local_ids: tuple[int, ...]
    estimate_idx: torch.Tensor
    dropped_local_idx: torch.Tensor
    ref_cond_local_idx: torch.Tensor
    null_ref_idx: torch.Tensor


CORR_ROUTER_CONFIG_KEYS = ("hidden_dim", "skip_intervals", "no_reference_prob")
CORRECTOR_NORM_KEYS = ("input_norm", "hidden_norm", "post_act_norm")
CORRECTOR_NORMS = ("none", "layernorm", "rmsnorm")
CURRENT_REFERENCE_MODES = ("current", "current_history", "current_refined")
GATE_SCORE_SOURCES = ("corrected", "base", "decoupled")
REFERENCE_TIME_MODES = ("sigma_ref", "log_gap", "delta_sigma")
LOG_GAP_EMBED_DIM = 66
# The conference block sends the dropped class label to the unconditional expert.
UNCOND_LABEL = 1000
# train.py and sample.py both use t = 1000 * sigma.
NUM_TRAIN_TIMESTEPS = 1000
# Diagnostics bin the image's sigma into this many equal-width bins on [0, 1].
NUM_SIGMA_BINS = 5
# Rows of a block's per-sigma-bin diagnostic sums (``last_corr_bins``), over its
# prototype-routed tokens: |delta| averaged over the experts, token count,
# switched-expert count and token count for images with / without a reference,
# summed gate, and the count of negative gates.  A token "switched" when the
# top-1 of s + delta differs from the top-1 of s.
CORR_BIN_ROWS = (
    "delta_abs",
    "tokens",
    "switch_ref",
    "ref_tokens",
    "switch_noref",
    "noref_tokens",
    "gate",
    "gate_negative",
    "delta_mean",
    "switch_cond_ref",
    "cond_ref_tokens",
    "switch_null_ref",
    "null_ref_tokens",
)
# Seed of the private generator that initialises the correctors.
CORRECTOR_INIT_SEED = 20261022


def sampling_reference(latents, prediction, sigma):
    """The reference the next sampling step routes with, as ``forward`` keyword arguments.

    It is this step's estimate of the clean latent,
    ``x0_hat = x_t - sigma_t * v_t``, at noise level ``sigma_t``.
    latents: (N, C, ...) the step's input x_t; prediction: the model's
    conditional or CFG-fused output, whose first C channels are the velocity; sigma: the
    step's noise level (a scalar).
    """
    sigma = torch.as_tensor(sigma, device=latents.device, dtype=torch.float32).reshape(())
    velocity = prediction[:, : latents.shape[1]].float().reshape(latents.shape)
    return {
        "corr_reference_x0": latents.float() - sigma * velocity,
        "corr_reference_sigma": sigma.expand(latents.shape[0]),
    }


def draw_reference_plan(sigma, labels, skip_intervals, no_reference_prob, generator):
    """Draw image-wise dropout and gaps without advancing the global RNG."""
    batch, device = labels.shape[0], labels.device
    coin = torch.rand(batch, generator=generator, device=generator.device).to(device)
    gap_index = torch.randint(
        len(skip_intervals), (batch,), generator=generator, device=generator.device
    ).to(device)
    gaps = _get_skip_interval_gaps(
        tuple(skip_intervals),
        device,
        allow_cache=(type(gap_index) is torch.Tensor),
    )[gap_index]
    use_reference = (labels != UNCOND_LABEL) & (coin >= no_reference_prob)
    return use_reference, (sigma + gaps).clamp(max=1.0)


def _previous_reference_latent(predict_velocity, x, timestep, sigma, reference_sigma, y, labels,
                               *, previous_state_mode, z, noise):
    shape = (-1,) + (1,) * (x.dim() - 1)
    if previous_state_mode == "same_noise":
        return (1.0 - reference_sigma).view(shape) * z + reference_sigma.view(shape) * noise
    velocity = predict_velocity(x, timestep, y, labels)
    return x + (reference_sigma - sigma).view(shape) * velocity


@torch.no_grad()
def estimate_clean_latent(predict_velocity, x, timestep, sigma, reference_sigma, y, labels,
                          *, reference_mode="previous", previous_state_mode="model_velocity",
                          z=None, noise=None, endpoint_velocity_fn=None):
    """Estimate clean latents from model velocities; inputs already select valid images.

    The callable predicts a velocity with no reference. Neither the teacher
    nor the student backpropagates through these auxiliary predictions.
    """
    final_velocity = predict_velocity if endpoint_velocity_fn is None else endpoint_velocity_fn
    shape = (-1,) + (1,) * (x.dim() - 1)
    if reference_mode == "current":
        return x - sigma.view(shape) * final_velocity(x, timestep, y, labels)
    previous = _previous_reference_latent(
        predict_velocity, x, timestep, sigma, reference_sigma, y, labels,
        previous_state_mode=previous_state_mode, z=z, noise=noise,
    )
    previous_velocity = final_velocity(previous, reference_sigma * NUM_TRAIN_TIMESTEPS, y, labels)
    return previous - reference_sigma.view(shape) * previous_velocity


def _require_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"corr_router_config.{name} must be an integer, got {value!r}")
    return value


def _validate_optional_positive_bound(value, key_name):
    if value is None:
        return None
    error = f"corr_router_config.{key_name} must be None or a positive finite real number"
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(error)
    try:
        bound = float(value)
    except OverflowError as exc:
        raise ValueError(error) from exc
    if not math.isfinite(bound) or bound <= 0.0:
        raise ValueError(error)
    return bound


def _apply_tanh_bound(values, bound):
    values = values.float()
    if 1e-12 <= bound <= 1e12:
        return (bound * torch.tanh(values / bound)).float()
    # Clamp bound into [1e-100, 1e100] before float64 evaluation: for every
    # float32 input and upstream gradient (min subnormal ~1.4e-45, max finite
    # ~3.4e38, plus +/-inf), clamping beyond this range is bit-identical in
    # float32 forward outputs and exact in 1st/2nd derivatives (including +/-inf
    # saturation and max-scale double-backward where 2 * max^3 / b^2 < 1e-84),
    # while keeping b, b^2, 1/b, grad*b, and grad/b strictly normal in float64
    # across backward, JVP, vmap, hessian, compile, and strict export.
    v64 = values.double()
    b_eff = min(max(bound, 1e-100), 1e100)
    return (b_eff * torch.tanh(v64 / b_eff)).float()


def _zero_grad_scalar(tensor):
    """Zero-copy empty-slice reduction: attaches a DDP graph edge without overflowing fwd or bwd."""
    return tensor.unsqueeze(0)[:0].sum()


def _validate_corrector_norm(name, mode):
    if not isinstance(mode, str) or mode not in CORRECTOR_NORMS:
        raise ValueError(f"corr_router_config.{name} must be one of {CORRECTOR_NORMS}")
    return mode


def _corrector_norm(x, mode):
    """Normalize the last feature dimension without affine parameters."""
    if mode == "none":
        return x
    if mode == "layernorm":
        return F.layer_norm(x, (x.shape[-1],), eps=1e-6)
    if getattr(F, "rms_norm", None) is not None:
        return F.rms_norm(x, (x.shape[-1],), eps=1e-6)
    # Older PyTorch lacks F.rms_norm. Accumulate half-precision squares in float.
    values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    return (values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)


class _FallbackRMSNorm(nn.Module):
    """Keep the same hidden_norm.weight checkpoint key on older PyTorch."""
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def reset_parameters(self):
        nn.init.ones_(self.weight)

    def forward(self, x):
        return _corrector_norm(x, "rmsnorm") * self.weight


def parse_corr_router_config(corr_router_config):
    """Validate required settings, reference construction and input ablations."""
    if corr_router_config is None:
        raise ValueError(
            "corr_router models need DiT_*_config.corr_router_config with keys "
            + ", ".join(CORR_ROUTER_CONFIG_KEYS)
        )
    config = dict(corr_router_config)
    missing = [key for key in CORR_ROUTER_CONFIG_KEYS if key not in config]
    optional = {
        "previous_state_mode", "reference_mode", "use_reference_embedding", "use_score_input",
        "use_condition_input", "use_reference_sigma_input",
        "zero_reference_at_t1000", "reference_dropout_mode",
        "delta_bound", "delta_zero_mean", "use_reference_dwconv", "use_token_input",
        "reference_velocity_use_corrector", "previous_state_null_class",
        "gate_score_source", "gate_delta_bound", "reference_time_mode",
        "detach_inputs", "normalize_delta_sigma", *CORRECTOR_NORM_KEYS,
    }
    unknown = sorted(set(config) - set(CORR_ROUTER_CONFIG_KEYS) - optional)
    if missing or unknown:
        raise ValueError(f"corr_router_config: missing keys {missing}, unknown keys {unknown}")

    norms = {name: _validate_corrector_norm(name, config.get(name, "none")) for name in CORRECTOR_NORM_KEYS}
    hidden_dim = _require_int(config["hidden_dim"], "hidden_dim")
    if hidden_dim < 1:
        raise ValueError("corr_router_config.hidden_dim must be >= 1")
    skip_intervals = config["skip_intervals"]
    if isinstance(skip_intervals, (str, bytes)) or not hasattr(skip_intervals, "__iter__"):
        raise ValueError("corr_router_config.skip_intervals must be a list of integers")
    skip_intervals = tuple(_require_int(value, "skip_intervals") for value in skip_intervals)
    if not skip_intervals:
        raise ValueError("corr_router_config.skip_intervals must not be empty")
    if any(not 1 <= value < NUM_TRAIN_TIMESTEPS for value in skip_intervals):
        raise ValueError(f"corr_router_config.skip_intervals must lie in [1, {NUM_TRAIN_TIMESTEPS})")
    if len(set(skip_intervals)) != len(skip_intervals):
        raise ValueError("corr_router_config.skip_intervals must not repeat a value")
    reference_dropout_mode = config.get("reference_dropout_mode", "zero")
    if not isinstance(reference_dropout_mode, str) or reference_dropout_mode not in ("zero", "null_class"):
        raise ValueError("corr_router_config.reference_dropout_mode must be 'zero' or 'null_class'")
    raw_no_reference_prob = config["no_reference_prob"]
    if isinstance(raw_no_reference_prob, bool) or not isinstance(raw_no_reference_prob, Real):
        raise ValueError(
            f"corr_router_config.no_reference_prob must be a real number, got {raw_no_reference_prob!r}"
        )
    try:
        no_reference_prob = float(raw_no_reference_prob)
    except OverflowError as exc:
        raise ValueError(
            f"corr_router_config.no_reference_prob must be finite, got {raw_no_reference_prob!r}"
        ) from exc
    if reference_dropout_mode == "null_class":
        if not (math.isfinite(no_reference_prob) and 0.0 <= no_reference_prob <= 1.0):
            raise ValueError(
                "corr_router_config.no_reference_prob must lie in [0, 1] when reference_dropout_mode is 'null_class'"
            )
    elif not (math.isfinite(no_reference_prob) and 0.0 <= no_reference_prob < 1.0):
        raise ValueError("corr_router_config.no_reference_prob must lie in [0, 1)")
    zero_reference_at_t1000 = config.get("zero_reference_at_t1000", False)
    if not isinstance(zero_reference_at_t1000, bool):
        raise ValueError("corr_router_config.zero_reference_at_t1000 must be a boolean")
    previous_state_mode = config.get("previous_state_mode", "model_velocity")
    if not isinstance(previous_state_mode, str) or previous_state_mode not in ("model_velocity", "same_noise"):
        raise ValueError("corr_router_config.previous_state_mode must be 'model_velocity' or 'same_noise'")
    reference_mode = config.get("reference_mode", "previous")
    if reference_mode not in ("previous", *CURRENT_REFERENCE_MODES):
        raise ValueError(
            "corr_router_config.reference_mode must be 'previous', 'current', "
            "'current_history' or 'current_refined'"
        )
    if reference_mode in CURRENT_REFERENCE_MODES and previous_state_mode != "model_velocity":
        raise ValueError("current reference_mode requires previous_state_mode: model_velocity")
    if reference_dropout_mode == "null_class" and reference_mode != "previous":
        raise ValueError("reference_dropout_mode: null_class requires reference_mode: previous")
    flags = {}
    for name, default in (
        ("use_reference_embedding", True), ("use_score_input", True),
        ("use_condition_input", True), ("use_reference_sigma_input", True),
        ("delta_zero_mean", False), ("use_reference_dwconv", False), ("use_token_input", False),
        ("reference_velocity_use_corrector", True), ("previous_state_null_class", False),
        ("detach_inputs", True), ("normalize_delta_sigma", True),
    ):
        value = config.get(name, default)
        if not isinstance(value, bool):
            raise ValueError(f"corr_router_config.{name} must be a boolean")
        flags[name] = value
    if flags["previous_state_null_class"] and (
        reference_mode != "previous" or previous_state_mode != "model_velocity"
    ):
        raise ValueError(
            "previous_state_null_class requires reference_mode: previous and previous_state_mode: model_velocity"
        )
    if flags["use_reference_dwconv"] and not flags["use_reference_embedding"]:
        raise ValueError("use_reference_dwconv requires use_reference_embedding: true")

    gate_score_source = config.get("gate_score_source", "corrected")
    if not isinstance(gate_score_source, str) or gate_score_source not in GATE_SCORE_SOURCES:
        raise ValueError(
            "corr_router_config.gate_score_source must be one of "
            f"{GATE_SCORE_SOURCES} and must be a string"
        )
    reference_time_mode = config.get("reference_time_mode", "sigma_ref")
    if not isinstance(reference_time_mode, str) or reference_time_mode not in REFERENCE_TIME_MODES:
        raise ValueError(
            "corr_router_config.reference_time_mode must be one of "
            f"{REFERENCE_TIME_MODES} and must be a string"
        )
    if reference_time_mode != "sigma_ref" and not flags["use_reference_sigma_input"]:
        raise ValueError(
            f"corr_router_config.reference_time_mode={reference_time_mode!r} requires use_reference_sigma_input: true"
        )

    delta_bound = _validate_optional_positive_bound(config.get("delta_bound"), "delta_bound")
    gate_delta_bound = _validate_optional_positive_bound(config.get("gate_delta_bound"), "gate_delta_bound")
    if gate_delta_bound is not None and gate_score_source != "decoupled":
        raise ValueError("corr_router_config.gate_delta_bound requires gate_score_source: decoupled")
    return {
        "hidden_dim": hidden_dim,
        "skip_intervals": skip_intervals,
        "no_reference_prob": no_reference_prob,
        "zero_reference_at_t1000": zero_reference_at_t1000,
        "reference_dropout_mode": reference_dropout_mode,
        "previous_state_mode": previous_state_mode,
        "reference_mode": reference_mode,
        "delta_bound": delta_bound,
        "gate_score_source": gate_score_source,
        "gate_delta_bound": gate_delta_bound,
        "reference_time_mode": reference_time_mode,
        **norms,
        **flags,
    }


#################################################################################
#                                 ProMoE Layer                                  #
#################################################################################
class RoutingCorrector(nn.Module):
    """Two-layer MLP from the corrector inputs to a correction of the expert scores.

    The per-token inputs (the reference embedding and the raw cosines) and the
    per-sample inputs (the conditioning and the reference-time embedding) are
    each projected to ``hidden_dim`` and summed; SiLU; then a linear map to the
    ``num_routed_experts`` scores.  ``reset_parameters`` zeroes that output
    layer, so a fresh corrector returns exactly zero.
    """

    def __init__(self, hidden_size, num_routed_experts, hidden_dim,
                 use_reference_embedding=True, use_score_input=True, *,
                 use_condition_input=True, use_reference_sigma_input=True,
                 delta_bound=None, delta_zero_mean=False, use_token_input=False,
                 reference_time_mode="sigma_ref",
                 use_gate_head=False, gate_delta_bound=None,
                 input_norm="none", hidden_norm="none", post_act_norm="none"):
        super().__init__()
        self.input_norm = _validate_corrector_norm("input_norm", input_norm)
        _validate_corrector_norm("hidden_norm", hidden_norm)
        self.post_act_norm = _validate_corrector_norm("post_act_norm", post_act_norm)
        if reference_time_mode not in REFERENCE_TIME_MODES:
            raise ValueError(f"unknown corr_router reference time mode {reference_time_mode!r}")
        if not isinstance(use_condition_input, bool):
            raise ValueError("use_condition_input must be a boolean")
        if not isinstance(use_reference_sigma_input, bool):
            raise ValueError("use_reference_sigma_input must be a boolean")
        if reference_time_mode != "sigma_ref" and not use_reference_sigma_input:
            raise ValueError(
                f"corr_router_config.reference_time_mode={reference_time_mode!r} requires use_reference_sigma_input: true"
            )
        if not isinstance(use_gate_head, bool):
            raise ValueError("use_gate_head must be a boolean")
        delta_bound = _validate_optional_positive_bound(delta_bound, "delta_bound")
        gate_delta_bound = _validate_optional_positive_bound(gate_delta_bound, "gate_delta_bound")
        if gate_delta_bound is not None and not use_gate_head:
            raise ValueError("corr_router_config.gate_delta_bound requires gate_score_source: decoupled")
        self.use_reference_embedding = use_reference_embedding
        self.use_score_input = use_score_input
        self.use_condition_input = use_condition_input
        self.use_reference_sigma_input = use_reference_sigma_input
        self.delta_bound = delta_bound
        self.delta_zero_mean = delta_zero_mean
        self.reference_time_mode = reference_time_mode
        self.use_gate_head = use_gate_head
        self.gate_delta_bound = gate_delta_bound
        self.reference_proj = nn.Linear(hidden_size, hidden_dim)
        self.score_proj = nn.Linear(num_routed_experts, hidden_dim, bias=False)
        self.condition_proj = nn.Linear(hidden_size, hidden_dim, bias=False)
        reference_time_dim = LOG_GAP_EMBED_DIM if reference_time_mode == "log_gap" else hidden_size
        self.reference_sigma_proj = nn.Linear(reference_time_dim, hidden_dim, bias=False)
        self.out = nn.Linear(hidden_dim, num_routed_experts)
        self.gate_out = nn.Linear(hidden_dim, num_routed_experts) if use_gate_head else None
        self.token_proj = nn.Linear(hidden_size, hidden_dim, bias=False) if use_token_input else None
        self.hidden_norm = None
        if hidden_norm == "layernorm":
            self.hidden_norm = nn.LayerNorm(hidden_dim, eps=1e-6, elementwise_affine=True)
        elif hidden_norm == "rmsnorm":
            if getattr(nn, "RMSNorm", None) is not None and getattr(F, "rms_norm", None) is not None:
                self.hidden_norm = nn.RMSNorm(hidden_dim, eps=1e-6, elementwise_affine=True)
            else:
                self.hidden_norm = _FallbackRMSNorm(hidden_dim)

    @torch.no_grad()
    def reset_parameters(self, generator):
        """Xavier-uniform inputs (DiT's Linear init) drawn from ``generator``, zero output."""
        projections = (self.reference_proj, self.score_proj, self.condition_proj, self.reference_sigma_proj)
        if self.token_proj is not None:
            projections += (self.token_proj,)
        for linear in projections:
            fan_out, fan_in = linear.weight.shape
            bound = math.sqrt(6.0 / (fan_in + fan_out))
            weight = torch.rand(linear.weight.shape, generator=generator) * (2.0 * bound) - bound
            linear.weight.copy_(weight)
            if linear.bias is not None:
                linear.bias.zero_()
        self.out.weight.zero_()
        self.out.bias.zero_()
        if self.gate_out is not None:
            self.gate_out.weight.zero_()
            self.gate_out.bias.zero_()
        if self.hidden_norm is not None:
            self.hidden_norm.reset_parameters()

    def sample_hidden(self, condition, reference_sigma_embed):
        """The per-sample part of the hidden layer, (N, hidden_dim)."""
        if not self.use_condition_input:
            condition = torch.zeros_like(condition)
        else:
            condition = _corrector_norm(condition, self.input_norm)
        if not self.use_reference_sigma_input:
            reference_sigma_embed = torch.zeros_like(reference_sigma_embed)
        elif self.reference_time_mode == "sigma_ref":
            reference_sigma_embed = _corrector_norm(reference_sigma_embed, self.input_norm)
        return self.condition_proj(condition) + self.reference_sigma_proj(reference_sigma_embed)

    def _activate(self, hidden):
        if self.hidden_norm is not None:
            hidden = self.hidden_norm(hidden)
        return _corrector_norm(F.silu(hidden), self.post_act_norm)

    def forward(self, reference_embed, scores, sample_hidden, hidden_tokens=None, *,
                return_gate=False, tokens_per_image=None):
        if return_gate and self.gate_out is None:
            raise ValueError("return_gate requires use_gate_head=True")
        # Mask the entire input, including reference positional information.
        # Keep the projections in the graph (zero weight gradients) for DDP;
        # their parameters, initialization and the reference bias stay intact.
        if not self.use_reference_embedding:
            reference_embed = torch.zeros_like(reference_embed)
        if not self.use_score_input:
            scores = torch.zeros_like(scores)
        else:
            scores = _corrector_norm(scores, self.input_norm)
        # _corr_context prepares the shared reference once, before any BF16 cast.
        ref_out = self.reference_proj(reference_embed)
        score_out = self.score_proj(scores)
        token_out = None
        if self.token_proj is not None:
            if hidden_tokens is None:
                raise ValueError("use_token_input requires hidden_tokens")
            token_out = self.token_proj(_corrector_norm(hidden_tokens, self.input_norm))
        if tokens_per_image is None:
            hidden = ref_out + score_out + sample_hidden
            act = self._activate(hidden if token_out is None else hidden + token_out)
        else:
            width = ref_out.shape[-1]
            expanded_shape = (-1, tokens_per_image, width)
            other = (score_out, sample_hidden) if token_out is None else (score_out, sample_hidden, token_out)
            if (
                self.hidden_norm is None and self.post_act_norm == "none"
                and ref_out.ndim == 2 and ref_out.is_contiguous()
                and tokens_per_image > 0
                and sample_hidden.shape == (ref_out.shape[0] // tokens_per_image, width)
                and score_out.shape == ref_out.shape
                and (token_out is None or token_out.shape == ref_out.shape)
                and all(part.is_contiguous() and part.dtype == ref_out.dtype for part in other)
                and _can_use_triton_ops(ref_out.reshape(expanded_shape), *other)
            ):
                act = fused_corrector_silu(ref_out, score_out, sample_hidden, token_out, tokens_per_image)
            else:
                hidden = ((ref_out + score_out).reshape(expanded_shape) + sample_hidden[:, None, :]).reshape(-1, width)
                act = self._activate(hidden if token_out is None else hidden + token_out)
        if self.delta_bound is None and not self.delta_zero_mean:
            delta = self.out(act)
        else:
            delta = self.out(act).float()
            limits = torch.finfo(delta.dtype)
            if self.delta_bound is not None:
                delta = _apply_tanh_bound(delta, self.delta_bound)
            if self.delta_zero_mean:
                mean = delta.mean(dim=-1, keepdim=True)
                if self.delta_bound is None or self.delta_bound >= limits.max / (2 * delta.shape[-1]):
                    # The float32 reduction can overflow even if the mean fits.
                    values = delta.detach()
                    scale = values.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
                    scaled_mean = (values / scale).mean(dim=-1, keepdim=True) * scale
                    # Give the fallback the same averaging derivative without
                    # multiplying the upstream gradient by the large scale.
                    mean_gradient = (delta - values).mean(dim=-1, keepdim=True)
                    mean = torch.where(torch.isfinite(mean), mean, scaled_mean + mean_gradient)
                delta = delta - mean
        if not return_gate:
            return delta
        gate_delta = self.gate_out(act)
        if self.gate_delta_bound is not None:
            gate_delta = _apply_tanh_bound(gate_delta, self.gate_delta_bound)
        return delta, gate_delta


class CorrRouterBlockMixin:
    """Routing correction for a token-choice SparseMoeBlock with identity weights.

    Mixed in before a conference-compatible block class.  The model hands the
    block its corrector inputs with ``set_corr_context`` around each pass; a
    block without a context routes exactly as its base class.  ``last_corr_bins``
    holds the per-sigma-bin diagnostic sums (rows ``CORR_BIN_ROWS``) of the
    latest recorded pass.
    """

    last_corr_bins = None
    last_corr_extrema = None
    gate_score_source = "corrected"
    gate_delta_bound = None
    detach_inputs = True

    @property
    def _corr_context(self):
        return _moe_runtime_state(self)["corr_context"]

    @_corr_context.setter
    def _corr_context(self, value):
        _moe_runtime_state(self)["corr_context"] = value

    @property
    def _corr_record(self):
        return _moe_runtime_state(self)["corr_record"]

    @_corr_record.setter
    def _corr_record(self, value):
        _moe_runtime_state(self)["corr_record"] = bool(value)

    @property
    def _corr_delta(self):
        return _moe_runtime_state(self)["corr_delta"]

    @_corr_delta.setter
    def _corr_delta(self, value):
        _moe_runtime_state(self)["corr_delta"] = value

    def init_corr_router(self, hidden_dim, generator, use_reference_embedding=True, use_score_input=True,
                         *, use_condition_input=True, use_reference_sigma_input=True,
                         delta_bound=None, delta_zero_mean=False, use_token_input=False,
                         gate_score_source="corrected", gate_delta_bound=None,
                         reference_time_mode="sigma_ref", detach_inputs=True,
                         input_norm="none", hidden_norm="none", post_act_norm="none"):
        if self.router_weight_mode != "identity":
            raise ValueError("corr_router needs router_weight_mode: identity (the gate is the corrected score)")
        if self.phase_metric is not None:
            raise ValueError("corr_router does not support phase_metric_config.enabled")
        if self.alpha > 0:
            raise ValueError("corr_router does not support load_balance_loss_coef > 0")
        if not self.use_uncond_expert:
            # sample.py gives the uncond pass no reference; without the uncond
            # expert its tokens would be prototype-routed and miss one.
            raise ValueError("corr_router needs use_uncond_expert: True (dropped labels go to the uncond expert)")
        if gate_score_source not in GATE_SCORE_SOURCES:
            raise ValueError(f"unknown corr_router gate score source {gate_score_source!r}")
        gate_delta_bound = _validate_optional_positive_bound(gate_delta_bound, "gate_delta_bound")
        if gate_delta_bound is not None and gate_score_source != "decoupled":
            raise ValueError("corr_router_config.gate_delta_bound requires gate_score_source: decoupled")
        if not isinstance(detach_inputs, bool):
            raise ValueError("corr_router_config.detach_inputs must be a boolean")
        # Built inside fork_rng and initialised from ``generator``: adding the
        # corrector leaves the global RNG, and with it every later draw,
        # exactly as the conference model leaves it.
        with torch.random.fork_rng(devices=[]):
            self.corrector = RoutingCorrector(
                self.hidden_size, self.num_routed_experts, hidden_dim,
                use_reference_embedding=use_reference_embedding, use_score_input=use_score_input,
                use_condition_input=use_condition_input,
                use_reference_sigma_input=use_reference_sigma_input,
                delta_bound=delta_bound, delta_zero_mean=delta_zero_mean, use_token_input=use_token_input,
                reference_time_mode=reference_time_mode,
                input_norm=input_norm, hidden_norm=hidden_norm, post_act_norm=post_act_norm,
                use_gate_head=(gate_score_source == "decoupled"),
                gate_delta_bound=gate_delta_bound,
            )
        self.corrector.reset_parameters(generator)
        self.gate_score_source = gate_score_source
        self.gate_delta_bound = gate_delta_bound
        self.detach_inputs = detach_inputs

    def set_corr_context(self, context, record=False):
        """Enter a pass with corrector inputs ``context`` (a dict built by the model), or leave it (``None``)."""
        self._corr_context = context
        self._corr_record = bool(record) and context is not None
        self._corr_delta = None

    def compute_router(self, hidden_states, labels, timestep=None):
        context = self._corr_context
        if context is None:
            return super().compute_router(hidden_states, labels, timestep)

        batch_size, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        corrector_batch_limit = context.get("corrector_batch_limit")
        if corrector_batch_limit is not None:
            if torch.is_grad_enabled() or self._corr_record:
                raise RuntimeError("corrector_batch_limit is only supported for non-recorded no-grad passes")
            if (
                not isinstance(corrector_batch_limit, int)
                or isinstance(corrector_batch_limit, bool)
                or not 0 <= corrector_batch_limit <= batch_size
            ):
                raise ValueError(
                    f"invalid corrector_batch_limit {corrector_batch_limit!r} for batch_size={batch_size}"
                )
        flat_input = hidden_states.view(-1, self.hidden_size)
        # use_uncond_expert is required (init_corr_router).
        partition = self._get_label_partition(
            labels,
            batch_size,
            uncond_label=UNCOND_LABEL,
            prefix_limit=corrector_batch_limit,
        )

        weights_dtype = torch.get_default_dtype()
        delta = None
        if partition.has_cond and seq_len > 0:
            if partition.all_cond:
                conditional_tokens = flat_input
            else:
                conditional_tokens = flat_input.view(
                    batch_size, seq_len, self.hidden_size
                ).index_select(0, partition.cond_image_idx).reshape(-1, self.hidden_size)
            # The conference cosines, operation for operation.
            _, _, cos_sim = self._routing_cosines(conditional_tokens, hidden_states, labels)
            use_decoupled_gate = self.gate_score_source == "decoupled"
            gate_delta = None
            corr_gate_delta = None
            prefix_token_count = 0
            if corrector_batch_limit is None:
                correction_context = context
                if isinstance(self.corrector, RoutingCorrector) and self.corrector.token_proj is not None:
                    hidden_tokens = conditional_tokens.detach() if self.detach_inputs else conditional_tokens
                    correction_context = {**context, "hidden_tokens": hidden_tokens}
                if use_decoupled_gate:
                    delta, gate_delta = self._correction_for_images(
                        cos_sim,
                        partition.cond_image_idx,
                        seq_len,
                        correction_context,
                        all_cond=partition.all_cond,
                        return_gate=True,
                    )
                else:
                    delta = self._correction_for_images(
                        cos_sim,
                        partition.cond_image_idx,
                        seq_len,
                        correction_context,
                        all_cond=partition.all_cond,
                    )
                routing_scores = cos_sim + delta.to(cos_sim.dtype)
            else:
                prefix_cond_count = partition.prefix_cond_count
                if prefix_cond_count > 0:
                    prefix_token_count = prefix_cond_count * seq_len
                    prefix_cond_idx = partition.cond_image_idx[:prefix_cond_count]
                    corr_cos = cos_sim[:prefix_token_count]
                    correction_context = context
                    if isinstance(self.corrector, RoutingCorrector) and self.corrector.token_proj is not None:
                        hidden_tokens = conditional_tokens[:prefix_token_count]
                        if self.detach_inputs:
                            hidden_tokens = hidden_tokens.detach()
                        correction_context = {
                            **context,
                            "hidden_tokens": hidden_tokens,
                        }
                    if use_decoupled_gate:
                        corr_delta, corr_gate_delta = self._correction_for_images(
                            corr_cos,
                            prefix_cond_idx,
                            seq_len,
                            correction_context,
                            all_cond=(prefix_cond_count == corrector_batch_limit),
                            return_gate=True,
                        )
                    else:
                        corr_delta = self._correction_for_images(
                            corr_cos,
                            prefix_cond_idx,
                            seq_len,
                            correction_context,
                            all_cond=(prefix_cond_count == corrector_batch_limit),
                        )
                    if prefix_token_count == cos_sim.shape[0]:
                        routing_scores = corr_cos + corr_delta.to(cos_sim.dtype)
                    else:
                        routing_scores = torch.cat(
                            (corr_cos + corr_delta.to(cos_sim.dtype), cos_sim[prefix_token_count:]),
                            dim=0,
                        )
                else:
                    routing_scores = cos_sim
            topk_scores, topk_idx = torch.topk(routing_scores, k=self.top_k, dim=1)
            if self.gate_score_source == "base":
                gate_scores = cos_sim.gather(1, topk_idx)
            elif use_decoupled_gate:
                if corrector_batch_limit is None:
                    gate_scores = cos_sim.gather(1, topk_idx) + gate_delta.to(cos_sim.dtype).gather(1, topk_idx)
                elif prefix_token_count == 0:
                    gate_scores = topk_scores
                elif prefix_token_count == cos_sim.shape[0]:
                    gate_scores = cos_sim.gather(1, topk_idx) + corr_gate_delta.to(cos_sim.dtype).gather(1, topk_idx)
                else:
                    prefix_gate = (
                        corr_cos.gather(1, topk_idx[:prefix_token_count])
                        + corr_gate_delta.to(cos_sim.dtype).gather(1, topk_idx[:prefix_token_count])
                    )
                    gate_scores = torch.cat((prefix_gate, topk_scores[prefix_token_count:]), dim=0)
            else:
                gate_scores = topk_scores
            if partition.all_cond:
                router_weights = gate_scores.to(weights_dtype).view(batch_size, seq_len, self.top_k)
                expert_indices = topk_idx.view(batch_size, seq_len, self.top_k).clone()
            else:
                router_weights = torch.zeros(batch_size, seq_len, self.top_k, device=device, dtype=weights_dtype)
                expert_indices = torch.zeros(batch_size, seq_len, self.top_k, device=device, dtype=torch.long)
                router_weights[partition.uncond_image_idx, :, 0] = 1.0
                expert_indices[partition.uncond_image_idx] = self.num_experts - 1
                num_cond = int(partition.cond_image_idx.shape[0])
                selected_weights = gate_scores.to(router_weights.dtype)
                self._save_routing_choices(topk_idx, selected_weights)
                router_weights[partition.cond_image_idx] = selected_weights.view(num_cond, seq_len, self.top_k)
                expert_indices[partition.cond_image_idx] = topk_idx.view(num_cond, seq_len, self.top_k)
            if self._corr_record:
                sample_index = partition.cond_image_idx.repeat_interleave(seq_len)
                self._record_correction(
                    cos_sim, delta, gate_scores, topk_idx, None, seq_len, context, sample_index=sample_index
                )
            if self.gate_score_source in ("base", "decoupled") and torch.is_grad_enabled():
                # Base and decoupled gates remove the FM path through route delta.
                # An empty-slice sum keeps every route-head parameter in the DDP
                # graph with exact zero gradients and zero FP16/BF16 overflow risk.
                router_weights = router_weights + _zero_grad_scalar(delta).to(router_weights.dtype)
        else:
            router_weights = torch.zeros(batch_size, seq_len, self.top_k, device=device, dtype=weights_dtype)
            expert_indices = torch.zeros(batch_size, seq_len, self.top_k, device=device, dtype=torch.long)
            if partition.has_uncond:
                router_weights[:, :, 0] = 1.0
                expert_indices.fill_(self.num_experts - 1)
            if torch.is_grad_enabled():
                # No prototype-routed token here: keep the prototypes and the
                # corrector in the graph with zero weight, since DDP expects a
                # gradient for every parameter on every rank without overflowing
                # forward or backward reductions in FP16/BF16.
                router_weights = router_weights + (
                    _zero_grad_scalar(self.cluster_centers).to(router_weights.dtype)
                    + sum(
                        _zero_grad_scalar(parameter).to(router_weights.dtype)
                        for parameter in self.corrector.parameters()
                    )
                )
                # The DWConv is shared and reaches routing through this embedding.
                reference_embed = context.get("reference_embed")
                if reference_embed is not None and reference_embed.requires_grad:
                    router_weights = router_weights + _zero_grad_scalar(reference_embed).to(router_weights.dtype)
            if self._corr_record:
                self.last_corr_bins = torch.zeros(len(CORR_BIN_ROWS), NUM_SIGMA_BINS, device=device)
                self.last_corr_extrema = torch.tensor(
                    [-float("inf"), float("inf"), -float("inf")], device=device
                )

        router_output = (router_weights, expert_indices, None)
        # The corrections of the prototype-routed tokens, in flat order, for a
        # subclass loss on the corrected scores (the clean-route alignment).
        self._corr_delta = delta
        if getattr(self, "_phase", None) is not None:
            # A clean-route pass reads its exact routing back (see models_ProMoE_TC_clean_route).
            self._router_output = router_output
        return router_output

    def _correction_for_images(
        self,
        cos_sim,
        cond_image_idx,
        seq_len,
        context,
        *,
        all_cond=False,
        return_gate=False,
    ):
        sample_hidden = self.corrector.sample_hidden(context["condition"], context["reference_sigma_embed"])
        standard_corrector = type(self.corrector) is RoutingCorrector and "forward" not in self.corrector.__dict__
        prestaged = context.get("conditional_reference")
        if prestaged is not None and (
            not standard_corrector or has_module_hooks(self.corrector) or has_module_hooks(self.corrector.reference_proj)
        ):
            prestaged = None
        if all_cond:
            reference_embed = (
                prestaged[1] if prestaged is not None and prestaged[0] is None
                else context["reference_embed"].reshape(-1, self.hidden_size)
            )
            sample_hidden_cond = sample_hidden
        else:
            reference_embed = (
                prestaged[1] if prestaged is not None and prestaged[0] is cond_image_idx
                else context["reference_embed"].index_select(0, cond_image_idx).reshape(-1, self.hidden_size)
            )
            sample_hidden_cond = sample_hidden.index_select(0, cond_image_idx)
        kwargs = {}
        if standard_corrector and not has_module_hooks(self.corrector):
            kwargs["tokens_per_image"] = seq_len
        else:
            sample_hidden_cond = sample_hidden_cond[:, None, :].expand(-1, seq_len, -1).reshape(
                -1, sample_hidden_cond.shape[-1]
            )
        if return_gate:
            kwargs["return_gate"] = True
        return self.corrector(
            reference_embed,
            cos_sim.detach() if self.detach_inputs else cos_sim,
            sample_hidden_cond,
            hidden_tokens=context.get("hidden_tokens"),
            **kwargs,
        )

    @torch.no_grad()
    def _record_correction(self, cos_sim, delta, topk_scores, topk_idx, cond_positions, seq_len, context, *, sample_index=None):
        device = cos_sim.device
        if sample_index is None:
            sample_index = torch.div(cond_positions, seq_len, rounding_mode="floor")
        sigma = context["sample_sigma"].to(device=device, dtype=torch.float32)[sample_index]
        referenced = context["has_reference"].to(device=device)[sample_index].float()
        is_null_reference = context.get("is_null_reference")
        if is_null_reference is None:
            null_reference = torch.zeros_like(referenced, dtype=torch.bool)
        else:
            null_reference = is_null_reference.to(device=device)[sample_index].bool()
        bins = (sigma * NUM_SIGMA_BINS).long().clamp_(0, NUM_SIGMA_BINS - 1)
        # The same selection call on both sides, so a tie cannot read as a switch.
        uncorrected_top1 = torch.topk(cos_sim, k=self.top_k, dim=1).indices[:, 0]
        switched = (topk_idx[:, 0] != uncorrected_top1).float()
        gate = topk_scores[:, 0].float()
        rows = torch.stack([
            delta.float().abs().mean(dim=1),
            torch.ones_like(gate),
            switched * referenced,
            referenced,
            switched * (1.0 - referenced),
            1.0 - referenced,
            gate,
            (gate < 0).float(),
            delta.float().mean(dim=1),
            switched * referenced * (~null_reference).float(),
            referenced * (~null_reference).float(),
            switched * referenced * null_reference.float(),
            referenced * null_reference.float(),
        ])
        table = torch.zeros(len(CORR_BIN_ROWS), NUM_SIGMA_BINS, device=device)
        table.index_add_(1, bins, rows)
        self.last_corr_bins = table
        self.last_corr_extrema = torch.stack([
            delta.float().abs().max(),
            gate.min(),
            gate.max(),
        ])


class SparseMoeBlock(CorrRouterBlockMixin, ConferenceSparseMoeBlock):
    """The conference TC block with the routing correction."""


#################################################################################
#                                 Core ProMoE Model                             #
#################################################################################

class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning; its MoE
    layer is an instance of ``moe_block_class``.
    """
    def __init__(self, hidden_size, num_heads, moe_block_class, head_dim=None, mlp_ratio=4.0,
                 use_swiglu=False, MoE_config=None,
                 use_moe=False,
                 **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, head_dim=head_dim, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.use_moe = use_moe
        if use_moe:
            self.mlp = moe_block_class(hidden_size=hidden_size, **MoE_config)
        elif use_swiglu:
            self.mlp = MoeMLP(hidden_size=hidden_size, intermediate_size=mlp_hidden_dim)
        else:
            approx_gelu = lambda: nn.GELU(approximate="tanh")
            self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, label, *, teacher_only=False, c_silu=None, teacher_prefix=False):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation_from_condition(
            self.adaLN_modulation, c, c_silu
        ).chunk(6, dim=1)
        attn_input = adaln_modulate(self.norm1, x, shift_msa, scale_msa, linear_consumer=self.attn)
        x = fused_gated_residual_add(x, gate_msa, self.attn(attn_input))
        if self.use_moe:
            return moe_ffn_forward(self.mlp, self.norm2, x, shift_mlp, scale_mlp, gate_mlp, label,
                                   teacher_only=teacher_only, teacher_prefix=teacher_prefix)
        mlp_input = adaln_modulate(self.norm2, x, shift_mlp, scale_mlp, linear_consumer=self.mlp)
        return fused_gated_residual_add(x, gate_mlp, self.mlp(mlp_input))


class DiT(nn.Module):
    """
    Diffusion model with a Transformer backbone and the routing correction.
    """
    moe_block_class = SparseMoeBlock
    allow_base_gate_score_source = False

    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        qk_norm=False,
        class_dropout_prob=0.1,
        num_classes=1000,
        learn_sigma=True,
        use_swiglu=False,
        MoE_config=None,
        head_dim=None,
        corr_router_config=None,
    ):
        super().__init__()
        if MoE_config.init_MoeMLP:
            raise ValueError("init_MoeMLP is not supported: MoeMLP has no gate_proj")
        if num_classes != UNCOND_LABEL:
            raise ValueError(f"corr_router assumes {UNCOND_LABEL} classes: the dropped label is the uncond label")
        settings = parse_corr_router_config(corr_router_config)
        if settings["gate_score_source"] in ("base", "decoupled") and not self.allow_base_gate_score_source:
            raise ValueError(
                f"corr_router_config.gate_score_source: {settings['gate_score_source']} requires the clean-route KL combination model"
            )
        if settings["reference_dropout_mode"] == "null_class" and not class_dropout_prob > 0:
            raise ValueError("reference_dropout_mode: null_class requires the null class embedding (class_dropout_prob > 0)")
        if settings["previous_state_null_class"] and not class_dropout_prob > 0:
            raise ValueError("previous_state_null_class requires the null class embedding (class_dropout_prob > 0)")
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads

        self.MoE_config = MoE_config
        use_moe_flag = [True] * depth
        if self.MoE_config.interleave:
            use_moe_flag = [i % 2 == 1 for i in range(depth)]

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob, return_labels=True)
        num_patches = self.x_embedder.num_patches
        # Will use fixed sin-cos embedding:
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, self.moe_block_class, head_dim=head_dim, mlp_ratio=mlp_ratio,
                     qk_norm=qk_norm, use_swiglu=use_swiglu, MoE_config=MoE_config, use_moe=use_moe_flag[i])
            for i in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()
        self.corr_ref_dwconv = None
        if settings["use_reference_dwconv"]:
            with torch.random.fork_rng(devices=[]):
                self.corr_ref_dwconv = nn.Conv2d(
                    hidden_size, hidden_size, kernel_size=3, padding=1, groups=hidden_size, bias=True,
                )
            nn.init.zeros_(self.corr_ref_dwconv.weight)
            nn.init.zeros_(self.corr_ref_dwconv.bias)

        if not self.moe_blocks():
            raise ValueError("corr_router needs at least one MoE block")
        # The correctors come after the conference initialisation, so that one
        # draws exactly what it draws in ProMoE_TC_B.
        generator = torch.Generator().manual_seed(CORRECTOR_INIT_SEED)
        for block in self.moe_blocks():
            block.init_corr_router(
                settings["hidden_dim"], generator,
                use_reference_embedding=settings["use_reference_embedding"],
                use_score_input=settings["use_score_input"],
                use_condition_input=settings["use_condition_input"],
                use_reference_sigma_input=settings["use_reference_sigma_input"],
                delta_bound=settings["delta_bound"],
                delta_zero_mean=settings["delta_zero_mean"],
                use_token_input=settings["use_token_input"],
                gate_score_source=settings["gate_score_source"],
                gate_delta_bound=settings["gate_delta_bound"],
                reference_time_mode=settings["reference_time_mode"],
                detach_inputs=settings["detach_inputs"],
                input_norm=settings["input_norm"], hidden_norm=settings["hidden_norm"],
                post_act_norm=settings["post_act_norm"],
            )
        self.skip_intervals = settings["skip_intervals"]
        self.no_reference_prob = settings["no_reference_prob"]
        self.zero_reference_at_t1000 = settings["zero_reference_at_t1000"]
        self.reference_dropout_mode = settings["reference_dropout_mode"]
        self.previous_state_mode = settings["previous_state_mode"]
        self.previous_state_null_class = settings["previous_state_null_class"]
        self.reference_mode = settings["reference_mode"]
        self.reference_velocity_use_corrector = settings["reference_velocity_use_corrector"]
        self.gate_score_source = settings["gate_score_source"]
        self.gate_delta_bound = settings["gate_delta_bound"]
        self.reference_time_mode = settings["reference_time_mode"]
        self.normalize_delta_sigma = settings["normalize_delta_sigma"]
        self.detach_inputs = settings["detach_inputs"]
        self.use_reference_embedding = settings["use_reference_embedding"]
        self.use_reference_sigma_input = settings["use_reference_sigma_input"]
        self.input_norm = settings["input_norm"]
        # [reference images, prototype-routed images, summed sigma_ref - sigma
        # of the reference images] of the latest training step, for train.py.
        self.last_corr_reference = None
        self.last_corr_null_ref_count = None
        self._last_corr_null_reference_mask = None
        self.is_corr_router_model = True

    def moe_blocks(self):
        """The MoE blocks, in depth order."""
        return [block.mlp for block in self.blocks if block.use_moe]

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def _no_reference(self, x, sample_sigma=None):
        """The reference of an image without one: x0_hat = 0, sigma_ref = 1."""
        batch = x.shape[0]
        return (
            torch.zeros_like(x),
            torch.ones(batch, device=x.device),
            torch.zeros(batch, dtype=torch.bool, device=x.device),
            sample_sigma,
        )

    def _velocity(self, output, like):
        """The predicted velocity (the first ``in_channels`` output channels), shaped like ``like``."""
        return output[:, : self.in_channels].reshape(like.shape)

    def _corr_context(self, reference, c, timestep=None, *, partition=None):
        reference_x0, reference_sigma, has_reference, sample_sigma = reference
        is_null_reference = torch.zeros_like(has_reference, dtype=torch.bool)
        if reference_x0.dim() != 4:
            reference_x0 = reference_x0.squeeze(2)
        # Embedded with gradient and then detached: autocast caches a weight's
        # low-precision copy whatever the grad mode, and a copy cast under
        # no_grad would cut the weight's gradient in every later use.
        if self.corr_ref_dwconv is None:
            reference_embed = self.x_embedder(reference_x0) + self.pos_embed
            if self.detach_inputs:
                reference_embed = reference_embed.detach()
        else:
            patch_ref = self.x_embedder(reference_x0)
            if self.detach_inputs:
                patch_ref = patch_ref.detach()
            batch, seq_len, hidden_size = patch_ref.shape
            grid_h = reference_x0.shape[-2] // self.patch_size
            grid_w = reference_x0.shape[-1] // self.patch_size
            if grid_h * grid_w != seq_len:
                raise ValueError("corr_router reference patch grid does not match the token sequence")
            patch_grid = patch_ref.transpose(1, 2).reshape(batch, hidden_size, grid_h, grid_w)
            dw_out = self.corr_ref_dwconv(patch_grid).flatten(2).transpose(1, 2)
            reference_embed = patch_ref + dw_out + self.pos_embed
        if self.use_reference_embedding:
            reference_embed = _corrector_norm(reference_embed, self.input_norm)
        if self.reference_time_mode == "sigma_ref":
            # Keep the original expression unchanged for the default mode.
            reference_sigma_embed = self.t_embedder(reference_sigma * NUM_TRAIN_TIMESTEPS)
            if self.detach_inputs:
                reference_sigma_embed = reference_sigma_embed.detach()
        else:
            if timestep is None:
                raise ValueError(f"corr_router {self.reference_time_mode} reference time needs the current timestep")
            current_sigma = timestep.reshape(-1).to(device=reference_sigma.device, dtype=torch.float32)
            if self.reference_mode in ("current", "current_refined"):
                delta_sigma = torch.zeros_like(reference_sigma.reshape(-1), dtype=torch.float32)
            else:
                delta_sigma = (
                    reference_sigma.reshape(-1).float() - current_sigma / NUM_TRAIN_TIMESTEPS
                ).clamp_min(0.0)
            if self.reference_time_mode == "delta_sigma":
                reference_sigma_embed = TimestepEmbedder.timestep_embedding(
                    delta_sigma * NUM_TRAIN_TIMESTEPS, dim=c.shape[-1]
                ).detach()
                # Normalize the batch once, before casting and sharing it across blocks.
                if self.use_reference_sigma_input and self.input_norm != "none" and self.normalize_delta_sigma:
                    reference_sigma_embed = _corrector_norm(reference_sigma_embed, self.input_norm)
                reference_sigma_embed = reference_sigma_embed.to(dtype=c.dtype)
            else:
                u = torch.log1p(delta_sigma * NUM_TRAIN_TIMESTEPS)
                positional = TimestepEmbedder.timestep_embedding(u * 4.0, dim=64, max_period=100)
                normalized = torch.stack(
                    (delta_sigma, u / math.log(NUM_TRAIN_TIMESTEPS + 1.0)), dim=1
                )
                reference_sigma_embed = torch.cat((positional, normalized), dim=1).to(dtype=c.dtype).detach()
        context = {
            "reference_embed": reference_embed,
            "condition": c.detach() if self.detach_inputs else c,
            "reference_sigma_embed": reference_sigma_embed,
            "has_reference": has_reference,
            "is_null_reference": is_null_reference,
            "sample_sigma": sample_sigma,
        }
        if (
            partition is not None and partition.has_cond and self.corr_ref_dwconv is None
            and not reference_embed.requires_grad
            and reference_embed.is_cuda and torch.is_autocast_enabled("cuda")
            and all(
                type(block.corrector) is RoutingCorrector
                and "forward" not in block.corrector.__dict__
                and not has_forward_hooks(block.corrector)
                and not has_forward_hooks(block.corrector.reference_proj)
                for block in self.moe_blocks()
            )
        ):
            indices = None if partition.all_cond else partition.cond_image_idx
            selected = reference_embed if indices is None else reference_embed.index_select(0, indices)
            context["conditional_reference"] = (
                indices, selected.flatten(0, 1).to(torch.get_autocast_dtype("cuda"))
            )
        return context

    @contextlib.contextmanager
    def _use_label_partition(self, partition):
        mapping = _dit_partition_map()
        prev = mapping.get(self)
        if partition is None:
            mapping.pop(self, None)
        else:
            mapping[self] = partition
        try:
            yield
        finally:
            if prev is None:
                mapping.pop(self, None)
            else:
                mapping[self] = prev

    def _active_label_partition(self):
        return _dit_partition_map().get(self)

    def _resolve_label_partition(self, labels, batch_size, prefix_limit, explicit_partition=None):
        for candidate in (explicit_partition, self._active_label_partition()):
            if (
                candidate is not None
                and candidate.labels is labels
                and candidate.labels_version is not None
                and candidate.labels_version == _tensor_version(labels)
                and candidate.batch_size == batch_size
                and candidate.uncond_label == UNCOND_LABEL
                and candidate.prefix_limit == prefix_limit
            ):
                return candidate
        return build_label_partition(
            labels,
            uncond_label=UNCOND_LABEL,
            prefix_limit=prefix_limit,
            expected_batch_size=batch_size,
        )

    def _run(self, x, timestep, y, labels, reference=None, record=False, final_layer=True,
             *, output_batch_limit=None, corrector_batch_limit=None, label_partition=None):
        """The conference forward after the label embedding.

        ``reference`` = (x0_hat, sigma_ref, has_reference, sample_sigma) feeds
        every corrector; ``None`` routes without correction.  ``record`` keeps
        the correction diagnostics of this pass.  ``output_batch_limit`` slices
        the final output head to a batch prefix (for fused reference+teacher
        no-grad passes), and ``corrector_batch_limit`` restricts ``reference``
        corrections to that prefix while routing the suffix with raw cosines.
        """
        if len(x.shape) != 4:
            x = x.squeeze(2)
        batch_size = x.shape[0]
        if output_batch_limit is not None:
            if (
                not isinstance(output_batch_limit, int)
                or isinstance(output_batch_limit, bool)
                or not 0 < output_batch_limit <= batch_size
            ):
                raise ValueError(f"invalid output_batch_limit {output_batch_limit!r} for batch_size={batch_size}")
        if corrector_batch_limit is not None:
            if reference is None:
                raise ValueError("corrector_batch_limit requires a non-None reference")
            if torch.is_grad_enabled() or record:
                raise RuntimeError("corrector_batch_limit is only supported for non-recorded no-grad passes")
            if (
                not isinstance(corrector_batch_limit, int)
                or isinstance(corrector_batch_limit, bool)
                or not 0 <= corrector_batch_limit <= batch_size
            ):
                raise ValueError(
                    f"invalid corrector_batch_limit {corrector_batch_limit!r} for batch_size={batch_size}"
                )

        x = self.x_embedder(x) + self.pos_embed  # (N, T, D), where T = H * W / patch_size ** 2
        t = self.t_embedder(timestep)                   # (N, D)
        c = t + y                                # (N, D)
        blocks = self.moe_blocks()
        partition_prefix_limit = (
            corrector_batch_limit
            if corrector_batch_limit is not None
            else output_batch_limit
        )
        partition = (
            self._resolve_label_partition(
                labels,
                batch_size,
                partition_prefix_limit,
                explicit_partition=label_partition,
            )
            if blocks
            else None
        )
        skip_contrastive = (
            not torch.is_grad_enabled()
            and not record
            and all(getattr(block, "_phase", None) is None for block in blocks)
        )
        context = None
        if reference is not None:
            if corrector_batch_limit is None:
                context = self._corr_context(reference, c, timestep, partition=partition)
            else:
                context = self._corr_context(reference, c[:corrector_batch_limit], timestep[:corrector_batch_limit])
                context["corrector_batch_limit"] = corrector_batch_limit
            if (
                record
                and self._last_corr_null_reference_mask is not None
                and self._last_corr_null_reference_mask.shape == context["has_reference"].shape
            ):
                context["is_null_reference"] = self._last_corr_null_reference_mask
                self._last_corr_null_reference_mask = None
        prev_state = [
            (
                block._label_partition,
                block._skip_contrastive_loss,
                block._zero_sync_contrastive,
                block._corr_context,
                block._corr_record,
                block._corr_delta,
            )
            for block in blocks
        ]
        teacher_tail = independent_teacher_tail(self.blocks, final_layer) if context is None else None
        try:
            for block in blocks:
                block.set_label_partition(partition)
                block._skip_contrastive_loss = skip_contrastive
                block._zero_sync_contrastive = True
                block.set_corr_context(context, record=record)
            c_silu = precompute_modulation_silu(c)
            for block in self.blocks:
                standard_block = getattr(block.forward, "__func__", None) is DiTBlock.forward
                kwargs = {"c_silu": c_silu} if (
                    c_silu is not None and standard_block and not has_forward_hooks(block)
                ) else {}
                if block is teacher_tail and standard_block:
                    block(x, c, labels, teacher_only=True, **kwargs)
                    break
                if (
                    x.is_cuda and standard_block and output_batch_limit is not None
                    and block is self.blocks[-1] and block.use_moe
                    and not torch.is_grad_enabled() and not has_forward_hooks(block)
                    and getattr(block.mlp, "_phase", None) == "teacher"
                    and getattr(block.mlp, "_teacher_batch_offset", 0) == output_batch_limit
                    and not any(has_forward_hooks(module) for module in block.mlp.modules())
                ):
                    kwargs["teacher_prefix"] = True
                x = block(x, c, labels, **kwargs)
        finally:
            for block, (prev_partition, prev_skip, prev_zero_sync, prev_ctx, prev_rec, prev_delta) in zip(blocks, prev_state):
                block.set_label_partition(prev_partition)
                block._skip_contrastive_loss = prev_skip
                block._zero_sync_contrastive = prev_zero_sync
                block._corr_context = prev_ctx
                block._corr_record = prev_rec
                block._corr_delta = prev_delta
        if not final_layer:
            return None
        if output_batch_limit is not None:
            x = x[:output_batch_limit]
            c = c[:output_batch_limit]
        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
        x = self.unpatchify(x)                   # (N, out_channels, H, W)
        return x

    def _training_reference(self, x, timestep, sigma, y, labels, generator, *, z=None, noise=None,
                            record_diagnostics=True, plan=None, validate_timestep_sigma=True):
        """The reference of every image of a training batch (see the module docstring)."""
        reference, _ = self._training_reference_with_estimate(
            x, timestep, sigma, y, labels, generator, z=z, noise=noise,
            record_diagnostics=record_diagnostics, plan=plan,
            validate_timestep_sigma=validate_timestep_sigma,
        )
        return reference

    def _reference_velocity(self, x, timestep, y, labels):
        if self.reference_velocity_use_corrector:
            return self._velocity(self._run(x, timestep, y, labels, self._no_reference(x)), x)
        return self._velocity(self._run(x, timestep, y, labels, None), x)

    def _null_class_inputs(self, count, labels):
        null_input = torch.full((count,), UNCOND_LABEL, device=labels.device, dtype=labels.dtype)
        version = _tensor_version(null_input)
        null_y, null_labels = self.y_embedder(null_input, False)
        # A hook may have relabelled the batch. Only trust a known, unchanged split.
        unchanged = null_labels is null_input and version is not None and _tensor_version(null_labels) == version
        return null_y, null_labels, unchanged

    def _null_reference_velocity(self, x, timestep, y, labels):
        """Predict an entire auxiliary batch with fresh null-class inputs."""
        n_est = x.shape[0]
        null_y, null_labels, unchanged = self._null_class_inputs(n_est, labels)
        partition = None
        if unchanged:
            partition = build_label_partition_from_tensors(
                null_labels,
                cond_image_idx=torch.empty(0, device=labels.device, dtype=torch.long),
                uncond_image_idx=torch.arange(n_est, device=labels.device, dtype=torch.long),
                all_cond=False, has_cond=False, has_uncond=(n_est > 0),
                uncond_label=UNCOND_LABEL, expected_batch_size=n_est,
            )
        with self._use_label_partition(partition):
            return self._reference_velocity(x, timestep, null_y, null_labels)

    def _rollback_velocity(self, x, timestep, y, labels):
        if self.previous_state_null_class:
            return self._null_reference_velocity(x, timestep, y, labels)
        return self._reference_velocity(x, timestep, y, labels)

    def _uses_multi_nograd_passes(self) -> bool:
        """True when training runs >=2 no-grad auxiliary passes that can reuse packed weights."""
        if self.reference_mode in ("current_history", "current_refined"):
            return True
        return self.reference_mode == "previous" and self.previous_state_mode == "model_velocity"

    def _plan_training_reference(self, x, timestep, sigma, labels, generator, *,
                                 z=None, noise=None, estimate_all=False,
                                 validate_timestep_sigma=True):
        batch = x.shape[0]
        device = x.device
        if not isinstance(validate_timestep_sigma, bool):
            raise ValueError("validate_timestep_sigma must be a boolean")
        if validate_timestep_sigma and not torch.allclose(
            timestep.float(), sigma * NUM_TRAIN_TIMESTEPS, rtol=1e-4, atol=1e-3
        ):
            raise ValueError(f"corr_router assumes timestep = {NUM_TRAIN_TIMESTEPS} * sigma")
        if self.previous_state_mode == "same_noise":
            for name, value in (("clean latent", z), ("noise", noise)):
                if not isinstance(value, torch.Tensor):
                    raise ValueError(f"corr_router same_noise training requires the original {name} tensor")
                if value.shape != x.shape or value.device != x.device:
                    raise ValueError(f"corr_router same_noise {name} must match x's shape and device")
        routed = labels != UNCOND_LABEL
        use_reference, previous_sigmas = draw_reference_plan(
            sigma, labels, self.skip_intervals, self.no_reference_prob, generator
        )
        null_reference = routed & ~use_reference if self.reference_dropout_mode == "null_class" else None
        if self.zero_reference_at_t1000:
            # Test the current timestep, not the reference's clamped sigma.
            # Keep the draws unchanged and leave estimate_all's teacher intact.
            not_endpoint = timestep.reshape(-1) != NUM_TRAIN_TIMESTEPS
            use_reference = use_reference & not_endpoint
            if null_reference is not None:
                null_reference = null_reference & not_endpoint
        if null_reference is not None:
            use_reference = use_reference | null_reference
        if self.reference_mode in ("current", "current_refined"):
            previous_sigmas = sigma
        # Keep every conditional previous point in the null ablation. The
        # optional endpoint mask applies to the student reference, not the roll-back.
        estimate_mask = routed if estimate_all or null_reference is not None else use_reference

        # Pack all image-level boolean flags into one tiny D2H transfer (2*B or 3*B bools)
        # and upload all needed index tensors in at most one packed H2D copy BEFORE fwd1,
        # so zero D2H or blocking H2D transfers occur between fwd1/fwd2/fwd3/fwd4.
        if null_reference is None:
            routed_flags, estimate_flags = torch.stack(
                (routed.reshape(-1), estimate_mask.reshape(-1)), dim=0
            ).tolist()
            null_flags = None
        else:
            routed_flags, estimate_flags, null_flags = torch.stack(
                (routed.reshape(-1), estimate_mask.reshape(-1), null_reference.reshape(-1)),
                dim=0,
            ).tolist()

        routed_ids = tuple(idx for idx, flag in enumerate(routed_flags) if flag)
        uncond_ids = tuple(idx for idx, flag in enumerate(routed_flags) if not flag)
        estimate_ids = tuple(idx for idx, flag in enumerate(estimate_flags) if flag)
        n_est = len(estimate_ids)
        if null_flags is None:
            null_ref_ids = ()
            dropped_local_ids = ()
            ref_cond_local_ids = ()
        else:
            null_ref_ids = tuple(idx for idx, flag in enumerate(null_flags) if flag)
            dropped_local_ids = tuple(
                pos for pos, batch_idx in enumerate(estimate_ids) if null_flags[batch_idx]
            )
            if dropped_local_ids:
                dropped_set = set(dropped_local_ids)
                ref_cond_local_ids = tuple(pos for pos in range(n_est) if pos not in dropped_set)
            else:
                ref_cond_local_ids = ()

        # Build all non-trivial index lists in ONE packed H2D tensor before fwd1 launches.
        packed_host: list[int] = []
        slices: dict[str, tuple[int, int]] = {}

        def _stage(name: str, items: tuple[int, ...]) -> None:
            start = len(packed_host)
            packed_host.extend(items)
            slices[name] = (start, len(packed_host))

        student_all_cond = len(uncond_ids) == 0
        student_has_cond = len(routed_ids) > 0
        student_has_uncond = len(uncond_ids) > 0
        if student_has_cond and student_has_uncond:
            _stage("routed", routed_ids)
            _stage("uncond", uncond_ids)
        if estimate_ids and estimate_ids != routed_ids and n_est != batch:
            _stage("estimate", estimate_ids)
        if dropped_local_ids:
            n_drop = len(dropped_local_ids)
            if n_drop != n_est:
                _stage("dropped_local", dropped_local_ids)
                _stage("ref_cond_local", ref_cond_local_ids)
            if len(null_ref_ids) != batch and null_ref_ids != routed_ids:
                _stage("null_ref", null_ref_ids)

        packed_dev = (
            _upload_reference_indices(packed_host, device)
            if packed_host
            else None
        )
        empty_idx = torch.empty(0, device=device, dtype=torch.long)

        def _take(name: str) -> torch.Tensor:
            start, end = slices[name]
            return packed_dev[start:end]

        if student_all_cond:
            routed_idx = torch.arange(batch, device=device, dtype=torch.long)
            uncond_idx = empty_idx
        elif not student_has_cond:
            routed_idx = empty_idx
            uncond_idx = torch.arange(batch, device=device, dtype=torch.long)
        else:
            routed_idx = _take("routed")
            uncond_idx = _take("uncond")

        student_partition = build_label_partition_from_tensors(
            labels,
            cond_image_idx=routed_idx,
            uncond_image_idx=uncond_idx,
            all_cond=student_all_cond,
            has_cond=student_has_cond,
            has_uncond=student_has_uncond,
            uncond_label=UNCOND_LABEL,
            expected_batch_size=batch,
        )

        if not estimate_ids:
            estimate_idx = empty_idx
        elif estimate_ids == routed_ids:
            estimate_idx = routed_idx
        elif n_est == batch:
            estimate_idx = torch.arange(batch, device=device, dtype=torch.long)
        else:
            estimate_idx = _take("estimate")

        if not dropped_local_ids:
            dropped_local_idx = empty_idx
            ref_cond_local_idx = empty_idx
            null_ref_idx = empty_idx
        else:
            if len(dropped_local_ids) == n_est:
                dropped_local_idx = torch.arange(n_est, device=device, dtype=torch.long)
                ref_cond_local_idx = empty_idx
            else:
                dropped_local_idx = _take("dropped_local")
                ref_cond_local_idx = _take("ref_cond_local")
            if len(null_ref_ids) == batch:
                null_ref_idx = torch.arange(batch, device=device, dtype=torch.long)
            elif null_ref_ids == routed_ids:
                null_ref_idx = routed_idx
            else:
                null_ref_idx = _take("null_ref")

        return _ReferenceStepPlan(
            student_partition=student_partition,
            routed=routed,
            use_reference=use_reference,
            previous_sigmas=previous_sigmas,
            null_reference=null_reference,
            routed_ids=routed_ids,
            estimate_ids=estimate_ids,
            dropped_local_ids=dropped_local_ids,
            estimate_idx=estimate_idx,
            dropped_local_idx=dropped_local_idx,
            ref_cond_local_idx=ref_cond_local_idx,
            null_ref_idx=null_ref_idx,
        )

    @torch.no_grad()
    def _estimate_with_null_references(self, x, timestep, sigma, reference_sigma, y, labels,
                                       dropped, *, z, noise, estimate_all, endpoint_velocity_fn=None,
                                       dropped_idx=None, ref_cond_local_idx=None):
        """Select null-class endpoints independently of the rollback conditioning."""
        n_est = int(x.shape[0])
        labels_ver_before_fwd1 = _tensor_version(labels)
        fwd1_partition = build_all_cond_label_partition(
            labels, uncond_label=UNCOND_LABEL, expected_batch_size=n_est
        )
        with self._use_label_partition(fwd1_partition):
            previous = _previous_reference_latent(
                self._rollback_velocity, x, timestep, sigma, reference_sigma, y, labels,
                previous_state_mode=self.previous_state_mode, z=z, noise=noise,
            )
        labels_mutated_in_fwd1 = (
            labels_ver_before_fwd1 is None
            or _tensor_version(labels) != labels_ver_before_fwd1
        )
        reference_t = reference_sigma * NUM_TRAIN_TIMESTEPS
        if dropped_idx is None:
            dropped_flags = dropped.reshape(-1).tolist()
            dropped_local_ids = tuple(idx for idx, flag in enumerate(dropped_flags) if flag)
            ref_cond_ids = tuple(idx for idx, flag in enumerate(dropped_flags) if not flag)
            n_drop = len(dropped_local_ids)
            if n_drop == n_est:
                dropped_idx = torch.arange(n_est, device=x.device, dtype=torch.long)
                ref_cond_local_idx = dropped_idx.new_empty(0)
            elif n_drop == 0:
                dropped_idx = torch.empty(0, device=x.device, dtype=torch.long)
                ref_cond_local_idx = torch.arange(n_est, device=x.device, dtype=torch.long)
            else:
                packed = torch.tensor(dropped_local_ids + ref_cond_ids, device=x.device, dtype=torch.long)
                dropped_idx = packed[:n_drop]
                ref_cond_local_idx = packed[n_drop:]
        else:
            n_drop = int(dropped_idx.numel())
            if ref_cond_local_idx is None:
                if n_drop == n_est:
                    ref_cond_local_idx = dropped_idx.new_empty(0)
                elif n_drop == 0:
                    ref_cond_local_idx = torch.arange(n_est, device=x.device, dtype=torch.long)
                else:
                    dropped_flags = dropped.reshape(-1).tolist()
                    ref_cond_ids = tuple(idx for idx, flag in enumerate(dropped_flags) if not flag)
                    ref_cond_local_idx = torch.tensor(ref_cond_ids, device=x.device, dtype=torch.long)
        null_y, null_labels, null_labels_unchanged = self._null_class_inputs(n_drop, labels)
        partition_valid = (not labels_mutated_in_fwd1) and null_labels_unchanged
        shape = (-1,) + (1,) * (x.dim() - 1)
        if not estimate_all:
            # y and labels are indexed copies, leaving the formal student's input intact.
            y[dropped_idx] = null_y
            labels[dropped_idx] = null_labels
            if not partition_valid:
                ref_partition = None
            else:
                n_ref_cond = int(ref_cond_local_idx.numel())
                ref_partition = build_label_partition_from_tensors(
                    labels,
                    cond_image_idx=ref_cond_local_idx,
                    uncond_image_idx=dropped_idx,
                    all_cond=(n_drop == 0),
                    has_cond=(n_ref_cond > 0),
                    has_uncond=(n_drop > 0),
                    uncond_label=UNCOND_LABEL,
                    expected_batch_size=n_est,
                )
            final_velocity = self._reference_velocity if endpoint_velocity_fn is None else endpoint_velocity_fn
            with self._use_label_partition(ref_partition):
                velocity = final_velocity(previous, reference_t, y, labels)
            return previous - reference_sigma.view(shape) * velocity, None

        # The teacher needs every conditional estimate. Append the null copies
        # of the same previous points to estimate both sets in a single call.
        null_previous = (
            _select_all_batch(previous, dropped_idx, expected_batch_size=n_est)
            if n_drop == n_est
            else _select_batch(previous, dropped_idx, expected_batch_size=n_est)
        )
        null_ref_t = (
            _select_all_batch(reference_t, dropped_idx, expected_batch_size=n_est)
            if n_drop == n_est
            else _select_batch(reference_t, dropped_idx, expected_batch_size=n_est)
        )
        null_ref_sigma = (
            _select_all_batch(reference_sigma, dropped_idx, expected_batch_size=n_est)
            if n_drop == n_est
            else _select_batch(reference_sigma, dropped_idx, expected_batch_size=n_est)
        )
        cat_labels = torch.cat((labels, null_labels))
        fwd2_partition = (
            None
            if not partition_valid
            else build_contiguous_split_label_partition(
                cat_labels,
                cond_count=n_est,
                uncond_count=n_drop,
                uncond_label=UNCOND_LABEL,
                expected_batch_size=n_est + n_drop,
            )
        )
        with self._use_label_partition(fwd2_partition):
            velocity = self._reference_velocity(
                torch.cat((previous, null_previous)), torch.cat((reference_t, null_ref_t)),
                torch.cat((y, null_y)), cat_labels,
            )
        cond_velocity, null_velocity = velocity.split((previous.shape[0], null_previous.shape[0]))
        return (
            previous - reference_sigma.view(shape) * cond_velocity,
            null_previous - null_ref_sigma.view(shape) * null_velocity,
        )

    def _training_reference_with_estimate(self, x, timestep, sigma, y, labels, generator,
                                         *, z=None, noise=None, estimate_all=False,
                                         final_reference_run=None, record_diagnostics=True,
                                         plan=None, validate_timestep_sigma=True):
        """Return (student reference, unmasked estimate).

        With estimate_all, every conditional image gets a meaningful teacher
        estimate. The dropout draw replaces only the student's reference.
        Absent references (including the optional t=1000 rule) have sigma_ref=1.
        When ``final_reference_run`` is provided (and ``estimate_all`` is False),
        it replaces the single final auxiliary ``self._run(...)`` call so a
        caller with independent teacher inputs (e.g. clean teacher at t=0) can
        batch them into that pass.
        """
        if final_reference_run is not None and estimate_all:
            raise ValueError("final_reference_run is not supported when estimate_all=True")
        batch = x.shape[0]
        device = x.device
        if plan is None:
            plan = self._plan_training_reference(
                x, timestep, sigma, labels, generator,
                z=z, noise=noise, estimate_all=estimate_all,
                validate_timestep_sigma=validate_timestep_sigma,
            )
        routed = plan.routed
        use_reference = plan.use_reference
        previous_sigmas = plan.previous_sigmas
        null_reference = plan.null_reference

        reference_x0 = torch.zeros_like(x)
        reference_sigma = torch.ones(batch, device=device)
        null_estimate = None
        if plan.estimate_ids:
            n_est = len(plan.estimate_ids)
            index = plan.estimate_idx
            x_est = _select_batch(x, index, expected_batch_size=batch)
            t_est = _select_batch(timestep, index, expected_batch_size=batch)
            current_sigma = _select_batch(sigma, index, expected_batch_size=batch)
            prev_sigmas_est = _select_batch(previous_sigmas, index, expected_batch_size=batch)
            y_est = _select_batch(y.detach(), index, expected_batch_size=batch)
            labels_est = _select_batch(labels, index, expected_batch_size=batch)
            dropped = None if null_reference is None else _select_batch(null_reference, index, expected_batch_size=batch)
            inputs = (x_est, t_est, current_sigma, prev_sigmas_est, y_est, labels_est)
            original = {
                "z": None if z is None else _select_batch(z, index, expected_batch_size=batch),
                "noise": None if noise is None else _select_batch(noise, index, expected_batch_size=batch),
            }
            is_refinement = self.reference_mode in ("current_history", "current_refined")
            # The shared teacher needs every null endpoint, even if t=1000
            # leaves no student null references. Never append a conditional
            # batch here. Only the student is masked below, after full_estimate.
            shared_null = estimate_all and getattr(self, "teacher_input", None) == "estimated_null"
            endpoint_velocity_fn = self._reference_velocity
            if shared_null:
                endpoint_velocity_fn = self._null_reference_velocity
            elif final_reference_run is not None and not is_refinement:
                def endpoint_velocity_fn(ref_x, ref_t, ref_y, ref_labels):
                    ref_arg = self._no_reference(ref_x) if self.reference_velocity_use_corrector else None
                    return self._velocity(final_reference_run(ref_x, ref_t, ref_y, ref_labels, ref_arg), ref_x)
            if plan.dropped_local_ids and not shared_null:
                estimate, null_estimate = self._estimate_with_null_references(
                    *inputs, dropped=dropped, estimate_all=estimate_all,
                    endpoint_velocity_fn=endpoint_velocity_fn,
                    dropped_idx=plan.dropped_local_idx,
                    ref_cond_local_idx=plan.ref_cond_local_idx, **original,
                )
            else:
                seed_mode = "current" if self.reference_mode in ("current", "current_refined") else "previous"
                est_partition = build_all_cond_label_partition(
                    labels_est, uncond_label=UNCOND_LABEL, expected_batch_size=n_est
                )
                with self._use_label_partition(est_partition):
                    estimate = estimate_clean_latent(
                        self._rollback_velocity, *inputs, reference_mode=seed_mode,
                        previous_state_mode=self.previous_state_mode,
                        endpoint_velocity_fn=endpoint_velocity_fn, **original,
                    )
            if is_refinement:
                # Refine at the unchanged current input, with either a simulated
                # past reference or the first current-point estimate as seed.
                with torch.no_grad():
                    current = _select_batch(x, index, expected_batch_size=batch)
                    t_ref = _select_batch(timestep, index, expected_batch_size=batch)
                    y_ref = _select_batch(y.detach(), index, expected_batch_size=batch)
                    labels_ref = _select_batch(labels, index, expected_batch_size=batch)
                    prev_sigmas_ref = _select_batch(previous_sigmas, index, expected_batch_size=batch)
                    seed = (
                        estimate.to(x.dtype), prev_sigmas_ref,
                        torch.ones(n_est, dtype=torch.bool, device=device), current_sigma,
                    )
                    run_fn = self._run if final_reference_run is None else final_reference_run
                    refine_partition = (
                        build_all_cond_label_partition(
                            labels_ref, uncond_label=UNCOND_LABEL, expected_batch_size=n_est
                        )
                        if (
                            plan.student_partition.labels_version is not None
                            and _tensor_version(labels) == plan.student_partition.labels_version
                        )
                        else None
                    )
                    with self._use_label_partition(refine_partition):
                        velocity = self._velocity(
                            run_fn(current, t_ref, y_ref, labels_ref, seed), current
                        )
                    shape = (-1,) + (1,) * (x.dim() - 1)
                    estimate = current - current_sigma.view(shape) * velocity
            reference_x0[index] = estimate.to(reference_x0.dtype)
        full_estimate = reference_x0
        if estimate_all or null_reference is not None:
            mask_shape = (-1,) + (1,) * (x.dim() - 1)
            reference_x0 = torch.where(use_reference.view(mask_shape), full_estimate, 0.0)
        if null_estimate is not None:
            reference_x0[plan.null_ref_idx] = null_estimate.to(reference_x0.dtype)
        final_sigmas = sigma if self.reference_mode in CURRENT_REFERENCE_MODES else previous_sigmas
        reference_sigma = torch.where(use_reference, final_sigmas.to(reference_sigma.dtype), reference_sigma)
        if record_diagnostics:
            self.last_corr_reference = torch.stack([
                use_reference.sum().float(),
                routed.sum().float(),
                ((reference_sigma - sigma) * use_reference.float()).sum(),
            ]).detach()
            self.last_corr_null_ref_count = (
                reference_sigma.new_zeros(()) if null_reference is None else null_reference.sum().float()
            )
            self._last_corr_null_reference_mask = None if null_reference is None else null_reference.detach()
        else:
            self.last_corr_reference = None
            self.last_corr_null_ref_count = None
            self._last_corr_null_reference_mask = None
        return (reference_x0, reference_sigma, use_reference, sigma), full_estimate

    def _eval_reference(self, x, reference_x0, reference_sigma, *, skip_when_none=False):
        """Prepare the previous estimate or the first step's reference context."""
        if reference_x0 is None and reference_sigma is None:
            return None if skip_when_none else self._no_reference(x)
        if skip_when_none:
            raise ValueError("corr_skip_no_ref_corrector requires both reference inputs to be absent")
        if reference_x0 is None or reference_sigma is None:
            raise ValueError("corr_reference_x0 and corr_reference_sigma go together")
        batch = x.shape[0]
        reference_sigma = reference_sigma.reshape(-1).to(device=x.device, dtype=torch.float32)
        if reference_sigma.numel() != batch or reference_x0.reshape(batch, -1).shape != x.reshape(batch, -1).shape:
            raise ValueError("corr_reference_x0 / corr_reference_sigma do not match the batch")
        return reference_x0, reference_sigma, torch.ones(batch, dtype=torch.bool, device=x.device), None

    @reuse_packed_weights_in_student
    def forward(self, x, timestep, context, corr_router_sigma=None, corr_router_generator=None,
                corr_reference_x0=None, corr_reference_sigma=None, corr_router_z=None, corr_router_noise=None,
                corr_skip_no_ref_corrector=False, record_diagnostics=True,
                validate_timestep_sigma=True, **kwargs):
        """
        Forward pass of DiT.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        timestep: (N,) tensor of diffusion timesteps
        context: (N,) tensor of class labels
        corr_router_sigma / corr_router_generator: (N, ...) noise level of ``x`` and the
            generator of the reference draws; required in training (train.py passes them).
        corr_router_z / corr_router_noise: the original clean latent and noise used to
            construct ``x``; required in training only for ``previous_state_mode: same_noise``.
        corr_reference_x0 / corr_reference_sigma: eval only, the previous sampling step's
            estimate of the clean latent and its noise level; omitted at the first step.
        corr_skip_no_ref_corrector: eval only, use base routing when both reference inputs are absent.
        record_diagnostics: when False during training, skip detached logging stats.
        """
        if not isinstance(corr_skip_no_ref_corrector, bool):
            raise ValueError("corr_skip_no_ref_corrector must be a boolean")
        if not isinstance(record_diagnostics, bool):
            raise ValueError("record_diagnostics must be a boolean")
        if not isinstance(validate_timestep_sigma, bool):
            raise ValueError("validate_timestep_sigma must be a boolean")
        if self.training and corr_skip_no_ref_corrector:
            raise ValueError("corr_skip_no_ref_corrector is for sampling only")
        if not self.training:
            y, labels = self.y_embedder(context, False)
            reference = self._eval_reference(
                x, corr_reference_x0, corr_reference_sigma, skip_when_none=corr_skip_no_ref_corrector
            )
            return self._run(x, timestep, y, labels, reference)
        if corr_router_sigma is None or corr_router_generator is None:
            raise ValueError(
                "corr_router training needs corr_router_sigma and corr_router_generator "
                "(train.py passes them for CORR_ROUTER_MODELS)"
            )
        if corr_reference_x0 is not None or corr_reference_sigma is not None:
            raise ValueError("corr_router builds its own training reference; corr_reference_* is for sampling")

        if not record_diagnostics:
            for block in self.moe_blocks():
                block.last_corr_bins = None
                block.last_corr_extrema = None

        y, labels = self.y_embedder(context, True)
        sigma = corr_router_sigma.reshape(-1).float()
        plan = self._plan_training_reference(
            x, timestep, sigma, labels, corr_router_generator,
            z=corr_router_z, noise=corr_router_noise, estimate_all=False,
            validate_timestep_sigma=validate_timestep_sigma,
        )
        try:
            cache_ctx = (
                grouped_moe_nograd_weight_cache()
                if (bool(plan.estimate_ids) and self._uses_multi_nograd_passes())
                else contextlib.nullcontext()
            )
            with cache_ctx:
                reference = self._training_reference(
                    x, timestep, sigma, y, labels, corr_router_generator,
                    z=corr_router_z, noise=corr_router_noise,
                    record_diagnostics=record_diagnostics, plan=plan,
                )
            # The no-grad passes above left history-free weight casts in the
            # autocast cache; drop them so this pass casts afresh (see _corr_context).
            torch.clear_autocast_cache()
            with self._use_label_partition(plan.student_partition):
                return self._run(x, timestep, y, labels, reference, record=record_diagnostics)
        finally:
            self._last_corr_null_reference_mask = None

    def forward_with_cfg(self, x, t, y, cfg_scale):
        """
        Forward pass of DiT, but also batches the unconditional forward pass for classifier-free guidance.
        """
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, y)
        if isinstance(model_out, tuple):
            model_out = model_out[0]
        eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)


__all__ = [
    "CORR_BIN_ROWS",
    "CorrRouterBlockMixin",
    "DiT",
    "DiTBlock",
    "RoutingCorrector",
    "SparseMoeBlock",
    "parse_corr_router_config",
    "sampling_reference",
]
