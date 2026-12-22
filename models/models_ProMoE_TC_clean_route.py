"""ProMoE-TC whose noisy-input routing is distilled from the routing of the
same images at lower noise ("clean route").

Every training step runs the network twice on the same batch:

1. a teacher pass, without gradient, on the same latents at noise
   ``sigma_a = teacher_sigma_ratio * sigma`` with the student's own noise
   sample -- ratio 0 feeds the clean latents at t = 0;
2. the normal student pass at the sampled ``sigma``.

By default, in every MoE block the student's routing distribution over the prototypes,
``p = softmax(cos(h_S, P) / tau)``, is pulled toward the teacher's
``q = softmax(cos(h_T, P) / tau)`` by ``align_lam * KL(q || p)`` (soft labels;
``q`` is a fixed target).  With ``align_loss_type="mse"`` the loss instead averages
the squared L2 distance between score vectors over tokens.  ``centered_mse``
subtracts each vector's mean over experts before computing that squared L2
distance, and ``centered_l1`` computes the L1 distance after the same per-token
centering.  None of these score-regression objectives use temperature scaling.
``hard_ce`` uses the teacher's top-1 expert as the target for the
temperature-scaled student scores.  Diagnostics still report KL in all modes.
``P`` is the block's ``cluster_centers``: both passes
use the same ``P`` and it is never detached, so it receives the alignment
gradient through the student's cosines.  ``contrastive_source`` chooses the
tokens of the conference routing-contrastive loss: ``student`` keeps it on the
student's tokens and assignments (conference behaviour); ``teacher`` computes
it on the teacher's tokens and assignments instead.  The teacher's tokens carry
no gradient, so that loss updates only ``P``.

Class-label dropout is drawn once and shared by both passes, and the teacher
pass runs only on the images whose tokens are prototype-routed, so the i-th
prototype-routed token of the two passes is the same position of the same
image.

Evaluation and sampling (eval mode) run the conference forward unchanged.
Optional ``align_start_step`` / ``align_warmup_steps`` schedule the selected alignment
coefficient, using the absolute optimizer ``training_step`` supplied by train.py.
Both default to zero (the original constant coefficient). Teacher diagnostics
remain available while the coefficient is zero; FM and contrastive are unchanged.
With ``align_lam: 0`` and ``contrastive_source: student`` a training step is
bit-identical to the conference model, also under bf16 autocast: the teacher
pass draws no random numbers, creates no gradient, and its weight casts are
dropped from the autocast cache before the student pass.  Only the MoE block inherits from the
conference model; the parameters, and so the checkpoints, are the conference
model's.
"""

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import PatchEmbed

from .models_ProMoE_TC import (
    AddAuxiliaryLoss,
    _dit_partition_map,
    _select_all_batch,
    _select_batch,
    _tensor_version,
    moe_ffn_forward,
    build_all_cond_label_partition,
    build_label_partition,
)
from .models_ProMoE_TC import SparseMoeBlock as ConferenceSparseMoeBlock
from .modules import get_2d_sincos_pos_embed, Attention, adaln_modulate, has_forward_hooks, modulation_from_condition, precompute_modulation_silu, TimestepEmbedder, LabelEmbedder, FinalLayer, MoeMLP, Mlp
from .triton_dit_kernels import fused_gated_residual_add
from .triton_dit_kernels import _usable as _can_use_triton_ops
from .triton_router_ops import fused_cosine_router


CLEAN_ROUTE_CONFIG_KEYS = (
    "contrastive_source",
    "teacher_sigma_ratio",
    "align_lam",
    "align_temperature",
)
CLEAN_ROUTE_SCHEDULE_KEYS = ("align_start_step", "align_warmup_steps")
CLEAN_ROUTE_OPTIONAL_KEYS = ("align_block_reduction", "align_loss_type")
CONTRASTIVE_SOURCES = ("student", "teacher")
ALIGN_BLOCK_REDUCTIONS = ("sum", "mean")
ALIGN_LOSS_TYPES = ("kl", "mse", "centered_mse", "centered_l1", "hard_ce")
# The conference block sends the dropped class label to the unconditional expert.
UNCOND_LABEL = 1000
# Diagnostics bin the student's sigma into this many equal-width bins on [0, 1].
NUM_SIGMA_BINS = 5


def parse_clean_route_config(clean_route_config):
    """Validate the clean-route objective, schedule and block reduction."""
    if clean_route_config is None:
        raise ValueError(
            "ProMoE_TC_B_clean_route needs DiT_*_config.clean_route_config with keys "
            + ", ".join(CLEAN_ROUTE_CONFIG_KEYS)
        )
    config = dict(clean_route_config)
    missing = [key for key in CLEAN_ROUTE_CONFIG_KEYS if key not in config]
    unknown = sorted(
        set(config) - set(CLEAN_ROUTE_CONFIG_KEYS) - set(CLEAN_ROUTE_SCHEDULE_KEYS)
        - set(CLEAN_ROUTE_OPTIONAL_KEYS)
    )
    if missing or unknown:
        raise ValueError(f"clean_route_config: missing keys {missing}, unknown keys {unknown}")

    contrastive_source = str(config["contrastive_source"])
    if contrastive_source not in CONTRASTIVE_SOURCES:
        raise ValueError(f"clean_route_config.contrastive_source must be one of {CONTRASTIVE_SOURCES}")
    teacher_sigma_ratio = float(config["teacher_sigma_ratio"])
    if not 0.0 <= teacher_sigma_ratio < 1.0:
        raise ValueError("clean_route_config.teacher_sigma_ratio must lie in [0, 1)")
    align_lam = float(config["align_lam"])
    if not (math.isfinite(align_lam) and align_lam >= 0.0):
        raise ValueError("clean_route_config.align_lam must be a finite value >= 0")
    align_temperature = float(config["align_temperature"])
    if not (math.isfinite(align_temperature) and align_temperature > 0.0):
        raise ValueError("clean_route_config.align_temperature must be a finite value > 0")
    align_block_reduction = config.get("align_block_reduction", "sum")
    if not isinstance(align_block_reduction, str) or align_block_reduction not in ALIGN_BLOCK_REDUCTIONS:
        raise ValueError(
            "clean_route_config.align_block_reduction must be one of "
            f"{ALIGN_BLOCK_REDUCTIONS} and must be a string"
        )
    align_loss_type = config.get("align_loss_type", "kl")
    if not isinstance(align_loss_type, str) or align_loss_type not in ALIGN_LOSS_TYPES:
        raise ValueError(
            "clean_route_config.align_loss_type must be one of "
            f"{ALIGN_LOSS_TYPES} and must be a string"
        )
    schedule = {key: config.get(key, 0) for key in CLEAN_ROUTE_SCHEDULE_KEYS}
    for key, value in schedule.items():
        if type(value) is not int or value < 0:
            raise ValueError(f"clean_route_config.{key} must be a nonnegative integer")
    return {
        "contrastive_source": contrastive_source,
        "teacher_sigma_ratio": teacher_sigma_ratio,
        "align_lam": align_lam,
        "align_temperature": align_temperature,
        "align_block_reduction": align_block_reduction,
        "align_loss_type": align_loss_type,
        **schedule,
    }


def clean_route_align_scale(training_step, start_step, warmup_steps):
    """Alignment multiplier at an absolute optimizer step, with validated settings.

    Before start_step it is zero. With no warmup it switches to one at
    start_step; otherwise it rises linearly from zero there to one at
    start_step + warmup_steps. No state/counter is saved in model checkpoints.
    """
    if training_step is None:
        if start_step or warmup_steps:
            raise ValueError("scheduled clean_route training requires training_step (train.py supplies it)")
        return 1.0
    if type(training_step) is not int or training_step < 0:
        raise ValueError("clean_route training_step must be a nonnegative integer")
    if training_step < start_step:
        return 0.0
    if warmup_steps == 0:
        return 1.0
    return min((training_step - start_step) / warmup_steps, 1.0)


#################################################################################
#                                 ProMoE Layer                                  #
#################################################################################
class SparseMoeBlock(ConferenceSparseMoeBlock):
    """Conference TC block with a teacher phase and a student phase.

    The parent model sets ``_phase`` around its two passes.  ``None`` (eval,
    sampling) is the conference block.  In the teacher pass the block records
    the teacher's routing of its prototype-routed tokens and returns no loss.
    In the student pass it adds the alignment loss and, for
    ``contrastive_source: teacher``, moves the routing-contrastive loss onto the
    recorded teacher tokens.  ``last_*`` attributes hold detached diagnostics of
    the latest student pass for ``train.py``.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.phase_metric is not None:
            raise ValueError("clean_route does not support phase_metric_config.enabled")
        if self.alpha > 0:
            raise ValueError("clean_route does not support load_balance_loss_coef > 0")
        self.contrastive_source = "student"
        self.align_lam = 0.0
        self.align_scale = 1.0
        self.align_temperature = 1.0
        self.align_block_reduction = "sum"
        self.align_block_count = 1
        self.align_loss_type = "kl"
        # Analysis only: keep the float32 cosines of both passes.
        self.keep_cosines = False
        self._phase = None
        self._record_diagnostics = True
        self._sample_sigma = None
        self._teacher = None
        self._router_output = None
        self.reset_clean_route_stats()

    def configure_clean_route(
        self, contrastive_source, align_lam, align_temperature,
        align_block_reduction="sum", align_block_count=1, align_loss_type="kl",
    ):
        self.contrastive_source = contrastive_source
        self.align_lam = float(align_lam)
        self.align_temperature = float(align_temperature)
        if align_block_reduction not in ALIGN_BLOCK_REDUCTIONS:
            raise ValueError(f"unknown clean_route block reduction {align_block_reduction!r}")
        if type(align_block_count) is not int or align_block_count < 1:
            raise ValueError("clean_route block count must be a positive integer")
        if align_loss_type not in ALIGN_LOSS_TYPES:
            raise ValueError(f"unknown clean_route align_loss_type {align_loss_type!r}")
        self.align_block_reduction = align_block_reduction
        self.align_block_count = align_block_count
        self.align_loss_type = align_loss_type

    def set_phase(self, phase, sample_sigma=None, record_diagnostics=True):
        """Enter ``teacher``/``student``, or return to the conference block (``None``)."""
        if phase not in (None, "teacher", "student"):
            raise ValueError(f"unknown clean_route phase {phase!r}")
        if not isinstance(record_diagnostics, bool):
            raise ValueError("record_diagnostics must be a boolean")
        self._phase = phase
        self._record_diagnostics = record_diagnostics
        self._sample_sigma = sample_sigma
        self._router_output = None
        if phase != "student":
            # A student pass consumes the record of the teacher pass before it;
            # any other transition starts without one.
            self._teacher = None

    def reset_clean_route_stats(self):
        self.last_kl = None
        self.last_align_loss = None
        self.last_align_weight = None
        self.last_contrastive_loss = None
        self.last_agreement = None
        self.last_student_entropy = None
        self.last_teacher_entropy = None
        self.last_gate_mean = None
        self.last_gate_sum = None
        self.last_gate_count = None
        self.last_student_load = None
        self.last_teacher_load = None
        self.last_student_image_dominance = None
        self.last_teacher_image_dominance = None
        self.last_sigma_bins = None
        self.last_student_cosines = None
        self.last_teacher_cosines = None
        self.last_token_sigma = None

    def compute_router(self, hidden_states, labels, timestep=None):
        router_output = super().compute_router(hidden_states, labels, timestep)
        if self._phase is not None:
            # The conference forward does not return its routing; keep it so
            # the diagnostics and the teacher assignments use the exact routing.
            self._router_output = router_output
        return router_output

    def compute_routing_contrastive_loss(self, token_embeddings, cluster_assignments, use_top_k=False):
        # The conference forward calls this on the current pass's own tokens.
        # The teacher pass needs no loss, and contrastive_source "teacher"
        # replaces it by the loss on the teacher's tokens (_student_losses).
        if self._phase == "teacher" or (self._phase == "student" and self.contrastive_source == "teacher"):
            return torch.zeros((), device=self.cluster_centers.device)
        return super().compute_routing_contrastive_loss(token_embeddings, cluster_assignments, use_top_k=use_top_k)

    _segmented_contrastive_impl = compute_routing_contrastive_loss

    def forward(self, hidden_states, labels, timestep=None):
        if self._phase is None:
            return super().forward(hidden_states, labels, timestep)

        final_output, conference_loss = super().forward(hidden_states, labels, timestep)
        router_weights, expert_indices, _ = self._router_output
        self._router_output = None

        batch_size, seq_len, _ = hidden_states.shape
        if self.use_uncond_expert:
            partition = self._get_label_partition(labels, batch_size, uncond_label=UNCOND_LABEL)
            if partition.all_cond:
                tokens = hidden_states.reshape(-1, self.hidden_size)
                indices = expert_indices.reshape(-1, self.top_k)
                weights = router_weights.reshape(-1, self.top_k)
                routed_ref = None
            elif partition.has_cond:
                cond_idx = partition.cond_image_idx
                cached = self._cached_routing_inputs(hidden_states, labels)
                tokens = cached.tokens if cached is not None else hidden_states.index_select(
                    0, cond_idx
                ).reshape(-1, self.hidden_size)
                if cached is not None and cached.indices is not None:
                    indices, weights = cached.indices, cached.weights
                else:
                    indices = expert_indices.index_select(0, cond_idx).reshape(-1, self.top_k)
                    weights = router_weights.index_select(0, cond_idx).reshape(-1, self.top_k)
                routed_ref = cond_idx
            else:
                tokens = hidden_states.reshape(-1, self.hidden_size)[:0]
                indices = expert_indices.reshape(-1, self.top_k)[:0]
                weights = router_weights.reshape(-1, self.top_k)[:0]
                routed_ref = partition.cond_image_idx
        else:
            tokens = hidden_states.reshape(-1, self.hidden_size)
            indices = expert_indices.reshape(-1, self.top_k)
            weights = router_weights.reshape(-1, self.top_k)
            routed_ref = None
        cosines = self._alignment_from_hidden(hidden_states, labels, tokens)

        if self._phase == "teacher":
            self._record_teacher(tokens, indices, cosines, seq_len)
            return final_output, None
        loss = self._student_losses(conference_loss, indices, weights, cosines, routed_ref, seq_len)
        return final_output, loss

    _can_merge_block_residual = forward

    def _alignment_from_hidden(self, hidden_states, labels, tokens, *, cond_image_idx=None):
        detached = self._phase == "student" and getattr(self, "align_detach_base", False)
        guard = torch.no_grad() if detached else contextlib.nullcontext()
        with guard:
            # Use the same FP32 teacher scores whether routing ran for diagnostics
            # or the last block skipped its experts altogether.
            if (
                self._phase == "teacher" and not torch.is_grad_enabled()
                and hidden_states.dtype == self.cluster_centers.dtype == torch.float32
                and hidden_states.shape[-1] <= 2048 and self.num_routed_experts <= 16
                and _can_use_triton_ops(hidden_states, self.cluster_centers)
            ):
                batch_size = hidden_states.shape[0]
                if cond_image_idx is None and self.use_uncond_expert:
                    cond_image_idx = self._get_label_partition(labels, batch_size).cond_image_idx
                images = cond_image_idx if cond_image_idx is not None and cond_image_idx.numel() < batch_size else None
                with torch.autocast(device_type=hidden_states.device.type, enabled=False):
                    centers = F.normalize(self.cluster_centers, p=2, dim=1).contiguous()
                    return fused_cosine_router(hidden_states, images, centers)
            cached = self._cached_routing_inputs(hidden_states, labels)
            if cached is not None and tokens.dtype == self.cluster_centers.dtype == torch.float32:
                if cached.scores.dtype == torch.float32:
                    return cached.scores.detach() if detached else cached.scores
                with torch.autocast(device_type=hidden_states.device.type, enabled=False):
                    return cached.unit @ cached.centers.T
            return self._alignment_cosines(tokens)

    def _alignment_cosines(self, tokens):
        """Token-prototype cosines in float32, outside autocast."""
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            token_norm = F.normalize(tokens.float(), p=2, dim=1)
            center_norm = F.normalize(self.cluster_centers.float(), p=2, dim=1)
            return token_norm @ center_norm.T

    def _image_dominance(self, top1, seq_len):
        """Mean share of an image's tokens that its most used expert receives."""
        if top1.numel() == 0:
            return torch.zeros((), device=top1.device)
        counts = F.one_hot(top1, num_classes=self.num_routed_experts).view(-1, seq_len, self.num_routed_experts)
        return (counts.sum(dim=1).max(dim=1).values.float() / seq_len).mean()

    def _load(self, top1):
        counts = torch.zeros(self.num_routed_experts, device=top1.device, dtype=torch.float32)
        if top1.numel() > 0:
            counts.scatter_add_(
                0,
                top1.long(),
                torch.ones(top1.numel(), device=top1.device, dtype=torch.float32),
            )
        return counts

    def _record_teacher(self, tokens, indices, cosines, seq_len):
        log_q = F.log_softmax(cosines / self.align_temperature, dim=1)
        need_indices = (
            self._record_diagnostics
            or self.contrastive_source == "teacher"
            or self.align_loss_type == "hard_ce"
        )
        need_cosines = self.keep_cosines or self.align_loss_type in ("mse", "centered_mse", "centered_l1")
        self._teacher = {
            "log_q": log_q,
            "indices": indices if need_indices else None,
            # Only contrastive_source "teacher" needs the tokens themselves.
            "tokens": tokens if self.contrastive_source == "teacher" else None,
            "cosines": cosines if need_cosines else None,
        }
        if self._record_diagnostics:
            top1 = indices[:, 0]
            self.last_teacher_entropy = (
                -(log_q.exp() * log_q).sum(dim=1).mean() if top1.numel() > 0 else torch.zeros((), device=top1.device)
            )
            self.last_teacher_load = self._load(top1)
            self.last_teacher_image_dominance = self._image_dominance(top1, seq_len)
        else:
            self.last_teacher_entropy = None
            self.last_teacher_load = None
            self.last_teacher_image_dominance = None

    def _record_teacher_only(self, hidden_states, labels):
        indices = None
        if (
            self._record_diagnostics
            or self.contrastive_source == "teacher"
            or self.align_loss_type == "hard_ce"
        ):
            _, indices, _ = self.compute_router(hidden_states, labels)
        self._router_output = None
        batch_size, seq_len, _ = hidden_states.shape
        cached = self._cached_routing_inputs(hidden_states, labels)
        if cached is not None and cached.indices is not None:
            cosines = self._alignment_from_hidden(hidden_states, labels, cached.tokens)
            self._record_teacher(cached.tokens, cached.indices, cosines, seq_len)
            return
        tokens = hidden_states
        if self.use_uncond_expert:
            partition = self._get_label_partition(labels, batch_size, uncond_label=UNCOND_LABEL)
            if not partition.all_cond:
                tokens = hidden_states.index_select(0, partition.cond_image_idx)
                if indices is not None:
                    indices = indices.index_select(0, partition.cond_image_idx)
        tokens = tokens.reshape(-1, self.hidden_size)
        if indices is not None:
            indices = indices.reshape(-1, self.top_k)
        self._record_teacher(tokens, indices, self._alignment_from_hidden(hidden_states, labels, tokens), seq_len)

    def _student_losses(self, conference_loss, indices, weights, cosines, routed, seq_len):
        teacher = self._teacher
        self._teacher = None
        device = cosines.device
        num_tokens = cosines.shape[0]
        zero = torch.zeros((), device=device)
        align_weight = self.align_lam * self.align_scale
        if self.align_block_reduction == "mean":
            align_weight = align_weight / self.align_block_count
        if self._record_diagnostics:
            self.last_align_weight = zero.new_tensor(align_weight)

        if num_tokens == 0:
            # No prototype-routed token (every image dropped): nothing to align.
            if self._record_diagnostics:
                self._record_empty_student(zero, conference_loss)
            else:
                self.reset_clean_route_stats()
            return conference_loss
        if teacher is None:
            raise RuntimeError("clean_route student pass ran without a teacher pass")
        log_q = teacher["log_q"]
        if log_q.shape != cosines.shape:
            raise RuntimeError(
                f"clean_route teacher records {tuple(log_q.shape)} routing rows but the student has "
                f"{tuple(cosines.shape)}; the passes are not aligned"
            )

        if self.align_loss_type == "kl":
            log_p = F.log_softmax(cosines / self.align_temperature, dim=1)
            kl_per_token = self._alignment_kl(log_p, teacher)
            kl = kl_per_token.mean()
            align_obj = kl
        elif self.align_loss_type in ("mse", "centered_mse", "centered_l1"):
            teacher_cosines = teacher["cosines"]
            if teacher_cosines is None or teacher_cosines.shape != cosines.shape:
                raise RuntimeError("clean_route score alignment requires aligned teacher cosines")
            if self.align_loss_type == "centered_mse":
                student_centered = cosines - cosines.mean(dim=1, keepdim=True)
                teacher_centered = teacher_cosines - teacher_cosines.mean(dim=1, keepdim=True)
                align_obj = (student_centered - teacher_centered).square().sum(dim=1).mean()
            elif self.align_loss_type == "centered_l1":
                student_centered = cosines - cosines.mean(dim=1, keepdim=True)
                teacher_centered = teacher_cosines - teacher_cosines.mean(dim=1, keepdim=True)
                align_obj = (student_centered - teacher_centered).abs().sum(dim=1).mean()
            else:
                align_obj = (cosines - teacher_cosines).square().sum(dim=1).mean()
            if self._record_diagnostics:
                with torch.no_grad():
                    log_p = F.log_softmax(cosines.detach() / self.align_temperature, dim=1)
                    kl_per_token = self._alignment_kl(log_p, teacher)
                    kl = kl_per_token.mean()
        elif self.align_loss_type == "hard_ce":
            teacher_indices = teacher["indices"]
            if teacher_indices is None or teacher_indices.shape[0] != cosines.shape[0]:
                raise RuntimeError("clean_route hard_ce alignment requires aligned teacher indices")
            log_p = F.log_softmax(cosines / self.align_temperature, dim=1)
            align_obj = F.nll_loss(log_p, teacher_indices[:, 0])
            if self._record_diagnostics:
                with torch.no_grad():
                    kl_per_token = self._alignment_kl(log_p.detach(), teacher)
                    kl = kl_per_token.mean()
        else:
            raise RuntimeError(f"unknown clean_route align_loss_type {self.align_loss_type!r}")
        align_loss = align_weight * align_obj

        if self.contrastive_source == "teacher":
            contrastive_loss = zero
            if self.training and self.routing_contrastive_lam > 0:
                teacher_indices = teacher["indices"]
                assignments = teacher_indices if self.use_top_k_for_routing_contrastive else teacher_indices[:, 0]
                contrastive_loss = ConferenceSparseMoeBlock.compute_routing_contrastive_loss(
                    self,
                    teacher["tokens"],
                    assignments,
                    use_top_k=self.use_top_k_for_routing_contrastive,
                ) * self.routing_contrastive_lam
            loss = contrastive_loss
        else:
            contrastive_loss = conference_loss
            loss = conference_loss
        if align_weight > 0:
            loss = align_loss if loss is None else loss + align_loss

        if self._record_diagnostics:
            with torch.no_grad():
                top1 = indices[:, 0]
                teacher_top1 = teacher["indices"][:, 0]
                agreement = (top1 == teacher_top1).float()
                self.last_kl = kl.detach()
                self.last_align_loss = align_loss.detach()
                self.last_contrastive_loss = (
                    contrastive_loss.detach().float().reshape(()) if torch.is_tensor(contrastive_loss) else zero
                )
                self.last_agreement = agreement.mean()
                self.last_student_entropy = -(log_p.exp() * log_p).sum(dim=1).mean()
                self.last_gate_mean = weights[:, 0].float().mean()
                self.last_gate_sum = weights[:, 0].float().sum()
                self.last_gate_count = zero.new_tensor(float(weights.shape[0]))
                self.last_student_load = self._load(top1)
                self.last_student_image_dominance = self._image_dominance(top1, seq_len)
                token_sigma = self._token_sigma(routed, seq_len, device)
                bins = (token_sigma * NUM_SIGMA_BINS).long().clamp_(0, NUM_SIGMA_BINS - 1)
                sigma_bins = torch.zeros(3, NUM_SIGMA_BINS, device=device)
                sigma_bins[0].index_add_(0, bins, kl_per_token.detach())
                sigma_bins[1].index_add_(0, bins, agreement)
                sigma_bins[2].index_add_(0, bins, torch.ones_like(agreement))
                self.last_sigma_bins = sigma_bins
                if self.keep_cosines:
                    self.last_student_cosines = cosines.detach()
                    self.last_teacher_cosines = teacher["cosines"]
                    self.last_token_sigma = token_sigma
        else:
            self.reset_clean_route_stats()
            if self.keep_cosines:
                with torch.no_grad():
                    self.last_student_cosines = cosines.detach()
                    self.last_teacher_cosines = teacher["cosines"]
                    self.last_token_sigma = self._token_sigma(routed, seq_len, device)
        return loss

    def _alignment_kl(self, log_p, teacher):
        """Per-token KL; subclasses may combine separately recorded teachers."""
        log_q = teacher["log_q"]
        return (log_q.exp() * (log_q - log_p)).sum(dim=1)

    def _token_sigma(self, routed, seq_len, device):
        if self._sample_sigma is None:
            raise RuntimeError("clean_route student pass needs the per-sample sigma")
        sample_sigma = self._sample_sigma.to(device=device, dtype=torch.float32)
        if routed is None:
            return sample_sigma.repeat_interleave(seq_len)
        if routed.dtype == torch.bool:
            return sample_sigma.repeat_interleave(seq_len)[routed]
        return sample_sigma.index_select(0, routed).repeat_interleave(seq_len)

    def _record_empty_student(self, zero, conference_loss):
        self.last_kl = zero
        self.last_align_loss = zero
        self.last_contrastive_loss = (
            conference_loss.detach().float().reshape(()) if torch.is_tensor(conference_loss) else zero
        )
        self.last_agreement = zero
        self.last_student_entropy = zero
        self.last_teacher_entropy = zero
        self.last_gate_mean = zero
        self.last_gate_sum = zero
        self.last_gate_count = zero
        self.last_student_load = zero.new_zeros(self.num_routed_experts)
        self.last_teacher_load = zero.new_zeros(self.num_routed_experts)
        self.last_student_image_dominance = zero
        self.last_teacher_image_dominance = zero
        self.last_sigma_bins = zero.new_zeros(3, NUM_SIGMA_BINS)


#################################################################################
#                                 Core ProMoE Model                             #
#################################################################################

def independent_teacher_tail(blocks, final_layer):
    if final_layer or torch.is_grad_enabled() or not blocks:
        return None
    block = blocks[-1]
    if not block.use_moe:
        return None
    mlp = block.mlp
    if (
        getattr(mlp, "_phase", None) != "teacher"
        or getattr(mlp, "_teacher_batch_offset", 0) != 0
        or not hasattr(mlp, "_record_teacher_only")
        or "forward" in mlp.__dict__
        or has_forward_hooks(block)
        or has_forward_hooks(mlp)
        or any(has_forward_hooks(module) for module in mlp.experts.modules())
        or (mlp.use_shared_expert and any(has_forward_hooks(module) for module in mlp.shared_expert.modules()))
    ):
        return None
    return block


class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, head_dim=None, mlp_ratio=4.0,
                 use_swiglu=False, MoE_config=None,
                 use_moe=False, moe_block_class=SparseMoeBlock,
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

    def forward(self, x, c, label, *, teacher_only=False, c_silu=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation_from_condition(
            self.adaLN_modulation, c, c_silu
        ).chunk(6, dim=1)
        attn_input = adaln_modulate(self.norm1, x, shift_msa, scale_msa, linear_consumer=self.attn)
        x = fused_gated_residual_add(x, gate_msa, self.attn(attn_input))
        if self.use_moe:
            return moe_ffn_forward(self.mlp, self.norm2, x, shift_mlp, scale_mlp, gate_mlp, label,
                                   teacher_only=teacher_only)
        mlp_input = adaln_modulate(self.norm2, x, shift_mlp, scale_mlp, linear_consumer=self.mlp)
        return fused_gated_residual_add(x, gate_mlp, self.mlp(mlp_input))


class DiT(nn.Module):
    """
    Diffusion model with a Transformer backbone and clean-route routing distillation.
    """
    moe_block_class = SparseMoeBlock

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
        clean_route_config=None,
    ):
        super().__init__()
        if MoE_config.init_MoeMLP:
            raise ValueError("init_MoeMLP is not supported: MoeMLP has no gate_proj")
        if num_classes != UNCOND_LABEL:
            raise ValueError(f"clean_route assumes {UNCOND_LABEL} classes: the dropped label is the uncond label")
        settings = parse_clean_route_config(clean_route_config)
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
            DiTBlock(hidden_size, num_heads, head_dim=head_dim, mlp_ratio=mlp_ratio, qk_norm=qk_norm,
                     use_swiglu=use_swiglu, MoE_config=MoE_config, use_moe=use_moe_flag[i],
                     moe_block_class=self.moe_block_class) for i in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

        if not self.moe_blocks():
            raise ValueError("clean_route needs at least one MoE block")
        self.teacher_sigma_ratio = settings["teacher_sigma_ratio"]
        self.align_start_step = settings["align_start_step"]
        self.align_warmup_steps = settings["align_warmup_steps"]
        for block in self.moe_blocks():
            block.configure_clean_route(
                settings["contrastive_source"], settings["align_lam"], settings["align_temperature"],
                settings["align_block_reduction"], len(self.moe_blocks()),
                align_loss_type=settings["align_loss_type"],
            )
        self.is_clean_route_model = True

    def moe_blocks(self):
        """The MoE blocks, in depth order -- used to set phases and collect diagnostics."""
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

    def _set_phase(self, phase, sample_sigma=None, record_diagnostics=True):
        for block in self.moe_blocks():
            block.set_phase(phase, sample_sigma=sample_sigma, record_diagnostics=record_diagnostics)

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

    def _resolve_label_partition(self, labels, batch_size, explicit_partition=None):
        for candidate in (explicit_partition, self._active_label_partition()):
            if (
                candidate is not None
                and candidate.labels is labels
                and candidate.labels_version is not None
                and candidate.labels_version == _tensor_version(labels)
                and candidate.batch_size == batch_size
                and candidate.uncond_label == UNCOND_LABEL
                and candidate.prefix_limit is None
            ):
                return candidate
        return build_label_partition(
            labels, uncond_label=UNCOND_LABEL, expected_batch_size=batch_size
        )

    def _run(self, x, timestep, y, labels, final_layer=True, *, label_partition=None):
        """The conference forward after the label embedding."""
        if len(x.shape) != 4:
            x = x.squeeze(2)

        x = self.x_embedder(x) + self.pos_embed  # (N, T, D), where T = H * W / patch_size ** 2
        t = self.t_embedder(timestep)                   # (N, D)
        c = t + y                                # (N, D)
        blocks = self.moe_blocks()
        partition = (
            self._resolve_label_partition(labels, x.shape[0], explicit_partition=label_partition)
            if blocks
            else None
        )
        skip_contrastive = (
            not torch.is_grad_enabled()
            and all(getattr(block, "_phase", None) is None for block in blocks)
        )
        prev_state = [
            (block._label_partition, block._skip_contrastive_loss, block._zero_sync_contrastive)
            for block in blocks
        ]
        teacher_tail = independent_teacher_tail(self.blocks, final_layer)
        try:
            for block in blocks:
                block.set_label_partition(partition)
                block._skip_contrastive_loss = skip_contrastive
                block._zero_sync_contrastive = True
            c_silu = precompute_modulation_silu(c)
            for block in self.blocks:
                standard_block = getattr(block.forward, "__func__", None) is DiTBlock.forward
                kwargs = {"c_silu": c_silu} if (
                    c_silu is not None and standard_block and not has_forward_hooks(block)
                ) else {}
                if block is teacher_tail and standard_block:
                    block(x, c, labels, teacher_only=True, **kwargs)
                    break
                x = block(x, c, labels, **kwargs)
        finally:
            for block, (prev_partition, prev_skip, prev_zero_sync) in zip(blocks, prev_state):
                block.set_label_partition(prev_partition)
                block._skip_contrastive_loss = prev_skip
                block._zero_sync_contrastive = prev_zero_sync
        if not final_layer:
            return None
        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
        x = self.unpatchify(x)                   # (N, out_channels, H, W)
        return x

    def forward(self, x, timestep, context, clean_route_z=None, clean_route_noise=None,
                clean_route_sigma=None, training_step=None, record_diagnostics=True, **kwargs):
        """
        Forward pass of DiT.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        timestep: (N,) tensor of diffusion timesteps
        context: (N,) tensor of class labels
        clean_route_z / clean_route_noise: (N, C, [1,] H, W) clean latents and the noise
            sample that built ``x``; clean_route_sigma: (N, ...) its noise level.
            Required in training, ignored in eval mode.
        training_step: absolute optimizer step, required when an alignment schedule is enabled.
        record_diagnostics: when False during training, skip detached logging stats.
        """
        if not isinstance(record_diagnostics, bool):
            raise ValueError("record_diagnostics must be a boolean")
        if not self.training:
            y, labels = self.y_embedder(context, False)
            return self._run(x, timestep, y, labels)
        if clean_route_z is None or clean_route_noise is None or clean_route_sigma is None:
            raise ValueError(
                "clean_route training needs clean_route_z, clean_route_noise and clean_route_sigma "
                "(train.py passes them for CLEAN_ROUTE_MODELS)"
            )

        align_scale = clean_route_align_scale(training_step, self.align_start_step, self.align_warmup_steps)
        for block in self.moe_blocks():
            block.align_scale = align_scale

        # Draw the class-label dropout once: both passes see the same labels.
        y, labels = self.y_embedder(context, True)
        sigma = clean_route_sigma.reshape(-1).float()
        use_uncond_expert = self.moe_blocks()[0].use_uncond_expert
        student_partition = (
            build_label_partition(
                labels, uncond_label=UNCOND_LABEL, expected_batch_size=x.shape[0]
            )
            if use_uncond_expert
            else build_all_cond_label_partition(
                labels, uncond_label=UNCOND_LABEL, expected_batch_size=x.shape[0]
            )
        )
        has_routed = student_partition.has_cond if use_uncond_expert else x.shape[0] > 0
        try:
            if has_routed:
                ratio = self.teacher_sigma_ratio
                shape = (-1,) + (1,) * (clean_route_z.dim() - 1)
                batch_size = int(labels.shape[0])
                routed_idx = student_partition.cond_image_idx
                if not use_uncond_expert or student_partition.all_cond:
                    teacher_sigma = _select_all_batch(ratio * sigma, routed_idx, expected_batch_size=batch_size)
                    teacher_x = (
                        (1.0 - teacher_sigma).view(shape)
                        * _select_all_batch(clean_route_z, routed_idx, expected_batch_size=batch_size)
                        + teacher_sigma.view(shape)
                        * _select_all_batch(clean_route_noise, routed_idx, expected_batch_size=batch_size)
                    )
                    teacher_t = _select_all_batch(timestep, routed_idx, expected_batch_size=batch_size) * ratio
                    teacher_y = _select_all_batch(
                        y.detach(), routed_idx, expected_batch_size=batch_size, clone_if_contiguous=True
                    )
                    teacher_labels = _select_all_batch(
                        labels, routed_idx, expected_batch_size=batch_size, clone_if_contiguous=True
                    )
                    teacher_partition = build_all_cond_label_partition(
                        teacher_labels,
                        uncond_label=UNCOND_LABEL,
                        expected_batch_size=teacher_labels.shape[0],
                    )
                else:
                    teacher_sigma = _select_batch(ratio * sigma, routed_idx, expected_batch_size=batch_size)
                    teacher_x = (
                        (1.0 - teacher_sigma).view(shape)
                        * _select_batch(clean_route_z, routed_idx, expected_batch_size=batch_size)
                        + teacher_sigma.view(shape)
                        * _select_batch(clean_route_noise, routed_idx, expected_batch_size=batch_size)
                    )
                    teacher_t = _select_batch(timestep, routed_idx, expected_batch_size=batch_size) * ratio
                    teacher_y = _select_batch(y.detach(), routed_idx, expected_batch_size=batch_size)
                    teacher_labels = _select_batch(labels, routed_idx, expected_batch_size=batch_size)
                    teacher_partition = build_all_cond_label_partition(
                        teacher_labels,
                        uncond_label=UNCOND_LABEL,
                        expected_batch_size=teacher_labels.shape[0],
                    )
                with torch.no_grad():
                    self._set_phase("teacher", record_diagnostics=record_diagnostics)
                    self._run(
                        teacher_x, teacher_t, teacher_y, teacher_labels,
                        final_layer=False, label_partition=teacher_partition,
                    )
                # Autocast caches the low-precision copy of a weight the first time
                # the weight is cast in a region, without checking grad mode.  The
                # copies cast in the no-grad teacher pass have no autograd history;
                # a student pass reusing them would leave every cast weight without
                # gradient (and DDP with unfinished reductions).  Drop them, so the
                # student casts afresh, exactly like the conference forward.
                torch.clear_autocast_cache()
            self._set_phase("student", sample_sigma=sigma, record_diagnostics=record_diagnostics)
            return self._run(x, timestep, y, labels, label_partition=student_partition)
        finally:
            self._set_phase(None)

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


__all__ = ["DiT", "DiTBlock", "SparseMoeBlock", "parse_clean_route_config"]
