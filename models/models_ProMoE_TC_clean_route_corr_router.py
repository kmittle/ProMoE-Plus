"""Clean-route routing distillation with the routing correction of corr_router.

The model is the clean_route model (models_ProMoE_TC_clean_route.py) whose MoE
blocks also carry the corr_router corrector (models_ProMoE_TC_corr_router.py):

* the teacher pass routes without the correction, so the target
  ``q = softmax(cos(h_T, P) / tau)`` is the clean-route one.  With the
  corrector on both sides of the KL, sending every token to one expert would
  make the two sides agree trivially, and the routing-contrastive loss (zero
  below two non-empty clusters) could not stop that;
* the student routes, weights its experts and groups its contrastive clusters
  by the corrected scores ``s + delta``. The alignment loss uses these scores
  for KL (default), raw or centered squared L2 regression, centered L1
  regression, or hard-label cross-entropy. ``centered_mse`` and ``centered_l1``
  center the student and teacher scores over experts per token only for
  alignment. Routing and gates retain their scores.
  For all objectives, ``align_detach_correction: True`` uses ``s + stop_grad(delta)``
  and ``align_detach_base: True`` uses ``stop_grad(s) + delta`` for alignment only.
  The flags are mutually exclusive and keep the FM routing path differentiable.
* a training step runs the corr_router reference passes, then the teacher
  pass, then the student pass. When ``teacher_input: clean`` (the default),
  the clean teacher at ``t = 0`` has no dependency on the reference passes and
  is batch-fused into the final auxiliary reference pass (running 3 forward
  passes instead of 4 under ``previous`` + ``model_velocity``, or 2 under
  ``same_noise`` / ``current``; if no image requests a reference, the clean
  teacher runs standalone). Both estimated teachers depend on the final
  reference estimate and thus keep 4 passes with model-velocity rollback.

By default the teacher uses real clean latents at t = 0 (``teacher_sigma_ratio: 0``): how a
noisy teacher should use the correction is left open (user decision,
2026-10-22), so other ratios are refused.  Eval and sampling route with the
correction, fed the reference that sample.py carries over from the previous
step, or the current-step reference when explicitly configured. With
``teacher_input: estimated`` every conditional image gets a valid model
estimate, including images whose student reference is dropped. Only the
student reference is masked; the teacher always receives the unmasked
estimate at t=0 and routes without correction. This adds reference-generation
work, but no additional teacher pass. With ``teacher_input: estimated_null``
one null-class estimate per conditional image serves both the student and
the uncorrected, class-conditioned teacher, even at a masked student endpoint.
The corrector outputs zero at step 0, so with the default clean teacher and
default KL gradients the first training step of a fresh model matches
``clean_route`` with the same ``clean_route_config``: bit for bit on forward
predictions and on all gradients when both ``align_lam`` is 0 and
``contrastive_source`` is ``student`` (and so bit for bit with ``ProMoE_TC_B``),
and mathematically equivalent up to floating-point matmul batch-tiling rounding
on teacher-dependent gradients (KL when ``align_lam`` is positive, or
teacher-sourced routing-contrastive loss when ``contrastive_source`` is
``teacher``); from then on the corrector learns.
"""

import contextlib

import torch

from .models_ProMoE_TC import (
    _select_all_batch,
    _select_batch,
    _tensor_version,
    build_all_cond_label_partition,
    build_label_partition_from_tensors,
)
from .models_ProMoE_TC import _moe_runtime_state
from .models_ProMoE_TC_clean_route import SparseMoeBlock as CleanRouteSparseMoeBlock
from .models_ProMoE_TC_clean_route import UNCOND_LABEL, clean_route_align_scale, parse_clean_route_config
from .models_ProMoE_TC_corr_router import CorrRouterBlockMixin
from .models_ProMoE_TC_corr_router import DiT as CorrRouterDiT
from .moe_grouped_gemm import grouped_moe_nograd_weight_cache, reuse_packed_weights_in_student


#################################################################################
#                                 ProMoE Layer                                  #
#################################################################################
class SparseMoeBlock(CorrRouterBlockMixin, CleanRouteSparseMoeBlock):
    """The clean-route block with the routing correction.

    The teacher pass runs without a corrector context, so it routes and
    records exactly as the clean-route block does.  The student pass routes by
    ``s + delta`` (CorrRouterBlockMixin) and aligns the corrected scores.
    """
    align_detach_correction = False
    align_detach_base = False
    _teacher_batch_offset = 0

    def set_phase(self, phase, sample_sigma=None, teacher_batch_offset=0, record_diagnostics=True):
        if (
            not isinstance(teacher_batch_offset, int)
            or isinstance(teacher_batch_offset, bool)
            or teacher_batch_offset < 0
        ):
            raise ValueError(f"invalid teacher_batch_offset {teacher_batch_offset!r}")
        if teacher_batch_offset > 0 and phase != "teacher":
            raise ValueError("teacher_batch_offset is only valid in the teacher phase")
        super().set_phase(phase, sample_sigma=sample_sigma, record_diagnostics=record_diagnostics)
        self._teacher_batch_offset = teacher_batch_offset

    def forward(self, hidden_states, labels, timestep=None):
        if self._phase != "teacher" or self._teacher_batch_offset == 0:
            return super().forward(hidden_states, labels, timestep)
        # Fused reference + clean-teacher pass: run the MoE layer once on the
        # merged batch, then record teacher routing strictly from the suffix.
        offset = self._teacher_batch_offset
        if offset >= hidden_states.shape[0]:
            raise RuntimeError(
                f"teacher_batch_offset={offset} must be smaller than batch_size={hidden_states.shape[0]}"
            )
        state = _moe_runtime_state(self)
        if state.get("teacher_prefix"):
            router_weights, expert_indices, _ = self.compute_router(hidden_states, labels, timestep)
            prefix = hidden_states[:offset]
            request = state.get("expert_input")
            if request is not None:
                _, projected, residual, gate, completed = request
                state["expert_input"] = (
                    prefix, projected[:offset] if projected is not None else None,
                    residual[:offset] if residual is not None else None, gate[:offset], completed,
                )
            try:
                final_output = self._dispatch_experts(prefix, router_weights[:offset], expert_indices[:offset])
            finally:
                if request is not None:
                    state["expert_input"] = request
        else:
            final_output, _ = super(CleanRouteSparseMoeBlock, self).forward(hidden_states, labels, timestep)
            router_weights, expert_indices, _ = self._router_output
        self._router_output = None

        teacher_hidden = hidden_states[offset:]
        teacher_indices = expert_indices[offset:]
        batch_size, seq_len, _ = teacher_hidden.shape
        suffix_cond_idx = None
        if self.use_uncond_expert:
            partition = self._get_label_partition(
                labels,
                hidden_states.shape[0],
                uncond_label=UNCOND_LABEL,
                prefix_limit=offset,
            )
            suffix_cond_idx = partition.cond_image_idx[partition.prefix_cond_count:] - offset
            if suffix_cond_idx.numel() == batch_size:
                tokens = teacher_hidden.reshape(-1, self.hidden_size)
                indices = teacher_indices.reshape(-1, self.top_k)
            elif suffix_cond_idx.numel() > 0:
                tokens = teacher_hidden.index_select(0, suffix_cond_idx).reshape(-1, self.hidden_size)
                indices = teacher_indices.index_select(0, suffix_cond_idx).reshape(-1, self.top_k)
            else:
                tokens = teacher_hidden.reshape(-1, self.hidden_size)[:0]
                indices = teacher_indices.reshape(-1, self.top_k)[:0]
        else:
            tokens = teacher_hidden.reshape(-1, self.hidden_size)
            indices = teacher_indices.reshape(-1, self.top_k)
        teacher_labels = labels[offset:] if labels is not None else None
        cosines = self._alignment_from_hidden(teacher_hidden, teacher_labels, tokens, cond_image_idx=suffix_cond_idx)
        self._record_teacher(tokens, indices, cosines, seq_len)
        return final_output, None

    _can_merge_block_residual = forward

    def _student_losses(self, conference_loss, indices, weights, cosines, routed, seq_len):
        delta = self._corr_delta
        self._corr_delta = None
        if cosines.shape[0] > 0:
            if delta is None or tuple(delta.shape) != tuple(cosines.shape):
                raise RuntimeError("clean_route student pass ran without the routing correction")
            # The float32 alignment cosines plus the correction: the student's
            # distribution is that of the scores it actually routes by.
            if self.align_detach_correction:
                delta = delta.detach()
            if self.align_detach_base:
                cosines = cosines.detach()
            cosines = cosines + delta.float()
        return super()._student_losses(conference_loss, indices, weights, cosines, routed, seq_len)


#################################################################################
#                                 Core ProMoE Model                             #
#################################################################################
class DiT(CorrRouterDiT):
    """
    Diffusion model with a Transformer backbone, clean-route routing distillation
    and the routing correction.
    """
    moe_block_class = SparseMoeBlock
    allow_base_gate_score_source = True

    def __init__(self, *args, clean_route_config=None, **kwargs):
        # This flag belongs only to the combination: standalone clean_route
        # has no correction to detach and continues to reject this key.
        route_config = None if clean_route_config is None else dict(clean_route_config)
        detach_correction = False if route_config is None else route_config.pop("align_detach_correction", False)
        detach_base = False if route_config is None else route_config.pop("align_detach_base", False)
        teacher_input = "clean" if route_config is None else route_config.pop("teacher_input", "clean")
        if not isinstance(detach_correction, bool):
            raise ValueError("clean_route_config.align_detach_correction must be a boolean")
        if not isinstance(detach_base, bool):
            raise ValueError("clean_route_config.align_detach_base must be a boolean")
        if detach_base and detach_correction:
            raise ValueError("cannot detach both base scores and correction from the alignment loss")
        if not isinstance(teacher_input, str) or teacher_input not in ("clean", "estimated", "estimated_null"):
            raise ValueError("clean_route_config.teacher_input must be 'clean', 'estimated' or 'estimated_null'")
        settings = parse_clean_route_config(route_config)
        if settings["teacher_sigma_ratio"] != 0.0:
            raise ValueError(
                "clean_route_corr_router supports only teacher_sigma_ratio 0: how a noisy teacher "
                "should use the routing correction is undecided"
            )
        super().__init__(*args, **kwargs)
        if teacher_input == "estimated_null" and (
            self.reference_dropout_mode != "null_class" or self.no_reference_prob != 1.0
        ):
            raise ValueError(
                "teacher_input: estimated_null requires reference_dropout_mode: null_class "
                "and no_reference_prob: 1.0"
            )
        self.teacher_input = teacher_input
        self.teacher_sigma_ratio = settings["teacher_sigma_ratio"]
        self.align_start_step = settings["align_start_step"]
        self.align_warmup_steps = settings["align_warmup_steps"]
        for block in self.moe_blocks():
            block.align_detach_correction = detach_correction
            block.align_detach_base = detach_base
            block.configure_clean_route(
                settings["contrastive_source"], settings["align_lam"], settings["align_temperature"],
                settings["align_block_reduction"], len(self.moe_blocks()),
                align_loss_type=settings["align_loss_type"],
            )
        self.is_clean_route_model = True

    def _set_phase(self, phase, sample_sigma=None, teacher_batch_offset=0, record_diagnostics=True):
        for block in self.moe_blocks():
            block.set_phase(
                phase,
                sample_sigma=sample_sigma,
                teacher_batch_offset=teacher_batch_offset,
                record_diagnostics=record_diagnostics,
            )

    @reuse_packed_weights_in_student
    def forward(self, x, timestep, context, clean_route_z=None, clean_route_noise=None,
                clean_route_sigma=None, corr_router_sigma=None, corr_router_generator=None,
                corr_reference_x0=None, corr_reference_sigma=None, training_step=None,
                corr_skip_no_ref_corrector=False, record_diagnostics=True,
                validate_timestep_sigma=True, **kwargs):
        """
        Forward pass of DiT.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        timestep: (N,) tensor of diffusion timesteps
        context: (N,) tensor of class labels
        clean_route_z / clean_route_noise / clean_route_sigma: the clean-route teacher inputs,
            and corr_router_sigma / corr_router_generator the reference inputs (the same
            sigma); all required in training (train.py passes them).
            The same clean latent and noise also construct the previous reference state
            when ``corr_router_config.previous_state_mode`` is ``same_noise``.
        corr_reference_x0 / corr_reference_sigma: eval only, as in models_ProMoE_TC_corr_router.
        corr_skip_no_ref_corrector: eval only, use base routing when both reference inputs are absent.
        training_step: absolute optimizer step for the optional clean-route alignment schedule.
        record_diagnostics: when False during training, skip detached logging stats.
        """
        if not isinstance(corr_skip_no_ref_corrector, bool):
            raise ValueError("corr_skip_no_ref_corrector must be a boolean")
        if not isinstance(record_diagnostics, bool):
            raise ValueError("record_diagnostics must be a boolean")
        if not isinstance(validate_timestep_sigma, bool):
            raise ValueError("validate_timestep_sigma must be a boolean")
        if not self.training:
            return super().forward(
                x, timestep, context,
                corr_reference_x0=corr_reference_x0, corr_reference_sigma=corr_reference_sigma,
                corr_skip_no_ref_corrector=corr_skip_no_ref_corrector,
            )
        if corr_skip_no_ref_corrector:
            raise ValueError("corr_skip_no_ref_corrector is for sampling only")
        required = (clean_route_z, clean_route_noise, clean_route_sigma, corr_router_sigma, corr_router_generator)
        if any(value is None for value in required):
            raise ValueError(
                "clean_route_corr_router training needs clean_route_z, clean_route_noise, clean_route_sigma, "
                "corr_router_sigma and corr_router_generator (train.py passes them)"
            )
        if corr_reference_x0 is not None or corr_reference_sigma is not None:
            raise ValueError("corr_router builds its own training reference; corr_reference_* is for sampling")
        sigma = clean_route_sigma.reshape(-1).float()
        if (
            corr_router_sigma is not clean_route_sigma
            and not torch.equal(corr_router_sigma.reshape(-1).float(), sigma)
        ):
            raise ValueError("clean_route_sigma and corr_router_sigma must be the same noise levels")

        align_scale = clean_route_align_scale(training_step, self.align_start_step, self.align_warmup_steps)
        for block in self.moe_blocks():
            block.align_scale = align_scale
            if not record_diagnostics:
                block.last_corr_bins = None
                block.last_corr_extrema = None

        # Teacher and student share the same class-dropout draw.
        y, labels = self.y_embedder(context, True)
        estimate_all = self.teacher_input in ("estimated", "estimated_null")
        plan = self._plan_training_reference(
            x, timestep, sigma, labels, corr_router_generator,
            z=clean_route_z, noise=clean_route_noise, estimate_all=estimate_all,
            validate_timestep_sigma=validate_timestep_sigma,
        )
        routed_idx = plan.student_partition.cond_image_idx
        has_routed = bool(plan.routed_ids)
        batch_size = int(labels.shape[0])
        try:
            # The reference passes run with no phase set: a teacher record set
            # before them would be dropped by their phase changes.
            use_weight_cache = bool(plan.estimate_ids) and (
                estimate_all or self._uses_multi_nograd_passes()
            )
            cache_ctx = (
                grouped_moe_nograd_weight_cache()
                if use_weight_cache
                else contextlib.nullcontext()
            )
            with cache_ctx:
                if estimate_all:
                    reference, teacher_estimate = self._training_reference_with_estimate(
                        x, timestep, sigma, y, labels, corr_router_generator,
                        z=clean_route_z, noise=clean_route_noise, estimate_all=True,
                        record_diagnostics=record_diagnostics, plan=plan,
                    )
                    if has_routed:
                        ratio = self.teacher_sigma_ratio
                        labels_unchanged = (
                            plan.student_partition.labels_version is not None
                            and _tensor_version(labels) == plan.student_partition.labels_version
                        )
                        if plan.student_partition.all_cond:
                            teacher_x = _select_all_batch(teacher_estimate, routed_idx, expected_batch_size=batch_size)
                            teacher_t = _select_all_batch(timestep, routed_idx, expected_batch_size=batch_size) * ratio
                            teacher_y = _select_all_batch(
                                y.detach(), routed_idx, expected_batch_size=batch_size, clone_if_contiguous=True
                            )
                            teacher_labels = _select_all_batch(
                                labels, routed_idx, expected_batch_size=batch_size, clone_if_contiguous=True
                            )
                        else:
                            teacher_x = _select_batch(teacher_estimate, routed_idx, expected_batch_size=batch_size)
                            teacher_t = _select_batch(timestep, routed_idx, expected_batch_size=batch_size) * ratio
                            teacher_y = _select_batch(y.detach(), routed_idx, expected_batch_size=batch_size)
                            teacher_labels = _select_batch(labels, routed_idx, expected_batch_size=batch_size)
                        teacher_partition = (
                            build_all_cond_label_partition(
                                teacher_labels,
                                uncond_label=UNCOND_LABEL,
                                expected_batch_size=len(plan.routed_ids),
                            )
                            if labels_unchanged
                            else None
                        )
                        with torch.no_grad():
                            self._set_phase("teacher", record_diagnostics=record_diagnostics)
                            # No reference: the teacher routes by the uncorrected cosines.
                            # The independent tail only needs to record its routing target.
                            with self._use_label_partition(teacher_partition):
                                self._run(teacher_x, teacher_t, teacher_y, teacher_labels, final_layer=False)
                elif has_routed:
                    teacher_recorded = False

                    def clean_teacher_inputs(*, clone_all_cond: bool = False):
                        ratio = self.teacher_sigma_ratio
                        shape = (-1,) + (1,) * (clean_route_z.dim() - 1)
                        if plan.student_partition.all_cond:
                            teacher_sigma = _select_all_batch(ratio * sigma, routed_idx, expected_batch_size=batch_size)
                            teacher_x = (
                                (1.0 - teacher_sigma).view(shape)
                                * _select_all_batch(clean_route_z, routed_idx, expected_batch_size=batch_size)
                                + teacher_sigma.view(shape)
                                * _select_all_batch(clean_route_noise, routed_idx, expected_batch_size=batch_size)
                            )
                            teacher_t = _select_all_batch(timestep, routed_idx, expected_batch_size=batch_size) * ratio
                            return (
                                teacher_x,
                                teacher_t,
                                _select_all_batch(
                                    y.detach(), routed_idx, expected_batch_size=batch_size, clone_if_contiguous=clone_all_cond
                                ),
                                _select_all_batch(
                                    labels, routed_idx, expected_batch_size=batch_size, clone_if_contiguous=clone_all_cond
                                ),
                            )
                        teacher_sigma = _select_batch(ratio * sigma, routed_idx, expected_batch_size=batch_size)
                        teacher_x = (
                            (1.0 - teacher_sigma).view(shape)
                            * _select_batch(clean_route_z, routed_idx, expected_batch_size=batch_size)
                            + teacher_sigma.view(shape)
                            * _select_batch(clean_route_noise, routed_idx, expected_batch_size=batch_size)
                        )
                        teacher_t = _select_batch(timestep, routed_idx, expected_batch_size=batch_size) * ratio
                        return (
                            teacher_x,
                            teacher_t,
                            _select_batch(y.detach(), routed_idx, expected_batch_size=batch_size),
                            _select_batch(labels, routed_idx, expected_batch_size=batch_size),
                        )

                    def fused_reference_and_teacher_run(ref_x, ref_t, ref_y, ref_labels, ref_reference):
                        nonlocal teacher_recorded
                        if teacher_recorded:
                            raise RuntimeError("clean_route_corr_router fused teacher pass ran more than once")
                        teacher_x, teacher_t, teacher_y, teacher_labels = clean_teacher_inputs()
                        ref_batch = ref_x.shape[0]
                        t_x = teacher_x
                        if t_x.dim() != ref_x.dim():
                            t_x = t_x.reshape(-1, *ref_x.shape[1:])
                        merged_x = torch.cat((ref_x, t_x.to(dtype=ref_x.dtype)), dim=0)
                        merged_t = torch.cat((ref_t.reshape(-1), teacher_t.reshape(-1).to(dtype=ref_t.dtype)), dim=0)
                        merged_y = torch.cat((ref_y, teacher_y), dim=0)
                        merged_labels = torch.cat((ref_labels, teacher_labels), dim=0)
                        merged_partition = None
                        ref_part = self._active_label_partition()
                        labels_unchanged = (
                            plan.student_partition.labels_version is not None
                            and _tensor_version(labels) == plan.student_partition.labels_version
                        )
                        if (
                            labels_unchanged
                            and ref_part is not None
                            and ref_part.labels is ref_labels
                            and ref_part.labels_version is not None
                            and ref_part.labels_version == _tensor_version(ref_labels)
                            and ref_part.batch_size == ref_batch
                        ):
                            teacher_batch = int(teacher_labels.shape[0])
                            merged_batch = ref_batch + teacher_batch
                            if ref_part.all_cond:
                                merged_partition = build_all_cond_label_partition(
                                    merged_labels,
                                    uncond_label=UNCOND_LABEL,
                                    prefix_limit=ref_batch,
                                    expected_batch_size=merged_batch,
                                )
                            else:
                                teacher_idx = torch.arange(
                                    ref_batch,
                                    merged_batch,
                                    device=merged_labels.device,
                                    dtype=torch.long,
                                )
                                merged_cond_idx = (
                                    teacher_idx
                                    if not ref_part.has_cond
                                    else torch.cat((ref_part.cond_image_idx, teacher_idx), dim=0)
                                )
                                merged_partition = build_label_partition_from_tensors(
                                    merged_labels,
                                    cond_image_idx=merged_cond_idx,
                                    uncond_image_idx=ref_part.uncond_image_idx,
                                    all_cond=False,
                                    has_cond=True,
                                    has_uncond=ref_part.has_uncond,
                                    uncond_label=UNCOND_LABEL,
                                    prefix_limit=ref_batch,
                                    prefix_cond_count=int(ref_part.cond_image_idx.numel()),
                                    expected_batch_size=merged_batch,
                                )
                        with torch.no_grad():
                            self._set_phase(
                                "teacher",
                                teacher_batch_offset=ref_batch,
                                record_diagnostics=record_diagnostics,
                            )
                            run_kwargs = {"output_batch_limit": ref_batch}
                            if ref_reference is not None:
                                run_kwargs["corrector_batch_limit"] = ref_batch
                            with self._use_label_partition(merged_partition):
                                out = self._run(
                                    merged_x, merged_t, merged_y, merged_labels, ref_reference, **run_kwargs
                                )
                        teacher_recorded = True
                        return out

                    reference, _ = self._training_reference_with_estimate(
                        x, timestep, sigma, y, labels, corr_router_generator,
                        z=clean_route_z, noise=clean_route_noise,
                        final_reference_run=fused_reference_and_teacher_run,
                        record_diagnostics=record_diagnostics, plan=plan,
                    )
                    if not teacher_recorded:
                        # Every conditional image dropped its reference (zero mode): run clean teacher alone.
                        teacher_x, teacher_t, teacher_y, teacher_labels = clean_teacher_inputs(clone_all_cond=True)
                        labels_unchanged = (
                            plan.student_partition.labels_version is not None
                            and _tensor_version(labels) == plan.student_partition.labels_version
                        )
                        teacher_partition = (
                            build_all_cond_label_partition(
                                teacher_labels,
                                uncond_label=UNCOND_LABEL,
                                expected_batch_size=len(plan.routed_ids),
                            )
                            if labels_unchanged
                            else None
                        )
                        with torch.no_grad():
                            self._set_phase("teacher", record_diagnostics=record_diagnostics)
                            with self._use_label_partition(teacher_partition):
                                self._run(teacher_x, teacher_t, teacher_y, teacher_labels, final_layer=False)
                else:
                    reference = self._training_reference(
                        x, timestep, sigma, y, labels, corr_router_generator,
                        z=clean_route_z, noise=clean_route_noise,
                        record_diagnostics=record_diagnostics, plan=plan,
                    )
            # The no-grad passes above left history-free weight casts in the
            # autocast cache; drop them so the student casts afresh.
            torch.clear_autocast_cache()
            self._set_phase("student", sample_sigma=sigma, record_diagnostics=record_diagnostics)
            with self._use_label_partition(plan.student_partition):
                return self._run(x, timestep, y, labels, reference, record=record_diagnostics)
        finally:
            self._last_corr_null_reference_mask = None
            self._set_phase(None)


__all__ = ["DiT", "SparseMoeBlock"]
