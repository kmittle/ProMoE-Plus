"""Rigorous CPU unit tests for Stage 1.5 zero-precision-loss outer acceleration.

Verifies:
1. Single-shot D2H reference planning & prebuilt zero-sync/zero-H2D LabelPartitions
   across corr_router, clean_route_corr_router (clean & estimated), clean_route, and
   clean_route_dual_teacher (0 fallback build_label_partition calls and 0 torch.tensor
   host-to-device copies after _plan_training_reference).
2. Scoped grouped_moe_nograd_weight_cache hit rate, strong-ref + storage-ABA/dtype/version
   invalidation (.half(), .data=, 2x .data= storage ABA, 3x Parameter ABA, bias=None &
   bias toggle), re-entrancy, exception cleanup, inference_mode non-poisoning,
   FakeTensorMode(allow_non_fake_inputs=True) non-poisoning, nested enable_grad exact
   grad parity, and single-pass / zero-hit cache skip (current / same_noise / all-dropped).
3. Zero-copy deterministic _UnpermuteRows forward & backward bit-exact parity across
   fp32/bf16/fp16, non-contiguous inputs, requires_grad=False, autocast, and top_k=2.
4. Fast experts_are_homogeneous_moe_mlp cache hit verification and invalidation on
   all 4 hook types, non-nn.Module act_fn, warm in_features/out_features mutation,
   warm fast-path bias device/shape mismatch, submodule swaps, unhashable ModuleList
   subclasses, clear_capability_cache(), and GC eviction.
5. TimestepEmbedder / skip_intervals cache inference_mode and FakeTensorMode safety
   (including direct _get_skip_interval_gaps calls inside FakeTensorMode).
6. All-cond auxiliary label isolation, null-class fwd1 label-mutation fallback,
   current_refined fresh latent gather, channels_last bit-exact parity, label-agnostic
   dual_teacher._reference_velocity, compute_router overrides, mid-forward label
   mutations, concurrent eval isolation, and deepcopy safety.
"""

from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import gc
import unittest
from unittest import mock
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.overrides import TorchFunctionMode
from torch.testing._internal.two_tensor import TwoTensor

from models import models_ProMoE_TC as conference
from models import models_ProMoE_TC_clean_route as clean_route
from models import models_ProMoE_TC_clean_route_corr_router as clean_corr
from models import models_ProMoE_TC_clean_route_dual_teacher as dual_teacher
from models import models_ProMoE_TC_corr_router as corr_router
from models import moe_grouped_gemm as mgg
from models.modules import MoeMLP, TimestepEmbedder, _TIMESTEP_FREQ_CACHE
from test import test_models_ProMoE_TC_corr_router as h


def _ref_grouped_mm(mat_a, mat_b, *, offs, out_dtype=None):
    """Exact pure-PyTorch grouped_mm reference for CPU unit tests."""
    dtype = mat_a.dtype if out_dtype is None else out_dtype
    out = torch.zeros((mat_a.shape[0], mat_b.shape[2]), device=mat_a.device, dtype=dtype)
    prev = 0
    for g, end in enumerate(offs.tolist()):
        if end > prev:
            out[prev:end] = (mat_a[prev:end].float() @ mat_b[g].float()).to(dtype)
        prev = end
    return out


class Stage15SyncEliminationTests(unittest.TestCase):
    def test_combo_and_corr_router_training_use_zero_fallback_partitions_and_zero_post_plan_h2d_copies(self):
        x, timestep, z, noise, sigma = h.batch()
        cases = [
            ("clean_corr", teacher_input, drop_mode, prob)
            for teacher_input in ("clean", "estimated")
            for drop_mode, prob in (("null_class", 0.5), ("null_class", 1.0), ("zero", 0.5))
        ] + [
            ("corr", None, "null_class", 0.5),
            ("corr", None, "zero", 0.5),
        ]
        for kind, teacher_input, drop_mode, prob in cases:
            with self.subTest(kind=kind, teacher_input=teacher_input, drop_mode=drop_mode, prob=prob):
                corr_overrides = {
                    "no_reference_prob": prob,
                    "reference_dropout_mode": drop_mode,
                }
                if kind == "corr":
                    model = h.perturb_correctors(h.perturb(h.build_corr(**corr_overrides))).train()
                else:
                    model = h.perturb_correctors(
                        h.perturb(
                            h.build_clean_corr(
                                align_lam=5e-4,
                                align_detach_base=True,
                                teacher_input=teacher_input,
                                corr_overrides=corr_overrides,
                            )
                        )
                    ).train()
                gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
                torch.manual_seed(h.DROPOUT_SEED)

                post_plan_tensor_calls = []
                in_post_plan = False
                orig_plan = model._plan_training_reference
                orig_tensor = torch.tensor

                def _wrap_plan(*args, **kwargs):
                    nonlocal in_post_plan
                    res = orig_plan(*args, **kwargs)
                    in_post_plan = True
                    return res

                def _spy_tensor(*args, **kwargs):
                    if in_post_plan:
                        post_plan_tensor_calls.append((args, kwargs))
                    return orig_tensor(*args, **kwargs)

                with (
                    mock.patch.object(model, "_plan_training_reference", side_effect=_wrap_plan),
                    mock.patch.object(torch, "tensor", side_effect=_spy_tensor),
                    mock.patch.object(
                        corr_router, "build_label_partition", wraps=conference.build_label_partition
                    ) as spy_corr_part,
                    mock.patch.object(
                        conference, "build_label_partition", wraps=conference.build_label_partition
                    ) as spy_conf_part,
                    mock.patch.object(torch, "equal", wraps=torch.equal) as spy_equal,
                    mock.patch.object(torch, "allclose", wraps=torch.allclose) as spy_allclose,
                ):
                    if kind == "corr":
                        out = model(
                            x, timestep, h.LABELS.clone(),
                            corr_router_sigma=sigma, corr_router_generator=gen,
                            record_diagnostics=False,
                            validate_timestep_sigma=False,
                        )
                    else:
                        out = model(
                            x, timestep, h.LABELS.clone(),
                            clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                            corr_router_sigma=sigma, corr_router_generator=gen,
                            record_diagnostics=False,
                            validate_timestep_sigma=False,
                        )
                self.assertTrue(bool(torch.isfinite(out).all()))
                self.assertEqual(spy_corr_part.call_count, 0)
                self.assertEqual(spy_conf_part.call_count, 0)
                self.assertEqual(spy_equal.call_count, 0)
                self.assertEqual(spy_allclose.call_count, 0)
                self.assertEqual(
                    len(post_plan_tensor_calls),
                    0,
                    f"unexpected post-plan torch.tensor H2D copies: {post_plan_tensor_calls}",
                )
                self.assertIsNone(model._active_label_partition())

    def test_single_pass_and_zero_hit_reference_modes_skip_nograd_weight_cache(self):
        x, timestep, z, noise, sigma = h.batch()
        all_uncond = torch.full_like(h.LABELS, corr_router.UNCOND_LABEL)
        for kind, overrides, labels_in, expect_cache in (
            ("corr", {"reference_mode": "current"}, h.LABELS, False),
            ("corr", {"previous_state_mode": "same_noise"}, h.LABELS, False),
            ("corr", {"reference_mode": "previous", "previous_state_mode": "model_velocity"}, h.LABELS, True),
            ("corr", {"reference_mode": "previous", "no_reference_prob": 0.999999}, h.LABELS, False),
            ("corr", {"reference_mode": "current_refined"}, h.LABELS, True),
            ("clean_corr", {"reference_mode": "current"}, h.LABELS, False),
            ("clean_corr", {"previous_state_mode": "same_noise"}, h.LABELS, False),
            ("clean_corr", {"reference_mode": "previous", "previous_state_mode": "model_velocity"}, h.LABELS, True),
            ("clean_corr", {"reference_mode": "previous", "no_reference_prob": 0.999999}, h.LABELS, False),
            ("clean_corr", {"reference_mode": "previous", "previous_state_mode": "model_velocity"}, all_uncond, False),
        ):
            with self.subTest(kind=kind, overrides=overrides, all_uncond=bool((labels_in == 1000).all())):
                if kind == "corr":
                    model = h.perturb_correctors(h.perturb(h.build_corr(**overrides))).train()
                else:
                    model = h.perturb_correctors(
                        h.perturb(h.build_clean_corr(align_lam=5e-4, corr_overrides=overrides))
                    ).train()
                model.y_embedder.dropout_prob = 0.0
                gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
                with (
                    mock.patch.object(
                        corr_router,
                        "grouped_moe_nograd_weight_cache",
                        wraps=mgg.grouped_moe_nograd_weight_cache,
                    ) as spy_corr_cache,
                    mock.patch(
                        "models.models_ProMoE_TC_clean_route_corr_router.grouped_moe_nograd_weight_cache",
                        wraps=mgg.grouped_moe_nograd_weight_cache,
                    ) as spy_cc_cache,
                ):
                    if kind == "corr":
                        model(
                            x, timestep, labels_in.clone(),
                            corr_router_sigma=sigma, corr_router_generator=gen,
                            corr_router_z=z, corr_router_noise=noise,
                        )
                    else:
                        model(
                            x, timestep, labels_in.clone(),
                            clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                            corr_router_sigma=sigma, corr_router_generator=gen,
                        )
                total_calls = spy_corr_cache.call_count + spy_cc_cache.call_count
                self.assertEqual(total_calls, 1 if expect_cache else 0)

        # Dual teacher skips weight cache when batch is all unconditional.
        route = h.route_config(align_lam=2.5e-4)
        route["estimated_align_lam"] = 2.5e-4
        dual = h.perturb(
            dual_teacher.DiT(
                MoE_config=h.moe_config(),
                clean_route_config=route,
                reference_config={"skip_intervals": [1, 10, 50]},
                **h.MODEL_KWARGS,
            )
        ).train()
        dual.y_embedder.dropout_prob = 0.0
        gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
        with mock.patch.object(
            dual_teacher,
            "grouped_moe_nograd_weight_cache",
            wraps=mgg.grouped_moe_nograd_weight_cache,
        ) as spy_dual_cache:
            dual(
                x, timestep, all_uncond.clone(),
                clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                corr_router_generator=gen,
            )
        self.assertEqual(spy_dual_cache.call_count, 0)

    def test_validation_guards_still_reject_mismatched_sigma_and_timestep_by_default(self):
        x, timestep, z, noise, sigma = h.batch()
        model = h.perturb_correctors(h.perturb(h.build_clean_corr(align_lam=5e-4))).train()

        gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
        with self.assertRaisesRegex(ValueError, "same noise levels"):
            model(
                x, timestep, h.LABELS.clone(),
                clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                corr_router_sigma=sigma * 0.5, corr_router_generator=gen,
            )

        gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
        with self.assertRaisesRegex(ValueError, "1000 \\* sigma"):
            model(
                x, timestep * 0.5, h.LABELS.clone(),
                clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                corr_router_sigma=sigma, corr_router_generator=gen,
            )

        with self.assertRaisesRegex(ValueError, "validate_timestep_sigma"):
            model(
                x, timestep, h.LABELS.clone(),
                clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                corr_router_sigma=sigma, corr_router_generator=gen,
                validate_timestep_sigma=1,
            )

    def test_all_uncond_and_all_cond_and_all_dropped_zero_mode_edge_cases(self):
        x, timestep, z, noise, sigma = h.batch()
        all_uncond = torch.full_like(h.LABELS, corr_router.UNCOND_LABEL)
        all_cond = torch.arange(h.BATCH, dtype=torch.long)

        for teacher_input in ("clean", "estimated"):
            for labels_in in (all_uncond, all_cond):
                for drop_mode, prob in (("null_class", 0.5), ("zero", 0.5), ("zero", 0.9999)):
                    with self.subTest(
                        teacher_input=teacher_input,
                        all_uncond=bool((labels_in == 1000).all()),
                        drop_mode=drop_mode,
                        prob=prob,
                    ):
                        model = h.perturb_correctors(
                            h.perturb(
                                h.build_clean_corr(
                                    align_lam=5e-4,
                                    align_detach_base=True,
                                    teacher_input=teacher_input,
                                    corr_overrides={
                                        "no_reference_prob": prob,
                                        "reference_dropout_mode": drop_mode,
                                    },
                                )
                            )
                        ).train()
                        model.y_embedder.dropout_prob = 0.0
                        gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
                        out = model(
                            x, timestep, labels_in.clone(),
                            clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                            corr_router_sigma=sigma, corr_router_generator=gen,
                            record_diagnostics=True,
                        )
                        out.square().mean().backward()
                        self.assertTrue(bool(torch.isfinite(out).all()))
                        for name, p in model.named_parameters():
                            if p.requires_grad:
                                self.assertIsNotNone(p.grad, f"missing grad on {name}")
                                self.assertTrue(bool(torch.isfinite(p.grad).all()), name)

    def test_clean_route_standalone_and_dual_teacher_zero_fallback_partitions_and_ref_vel(self):
        x, timestep, z, noise, sigma = h.batch()

        for use_uncond in (True, False):
            with self.subTest(model="clean_route", use_uncond=use_uncond):
                model = clean_route.DiT(
                    MoE_config=h.moe_config(use_uncond_expert=use_uncond),
                    clean_route_config=h.route_config(align_lam=5e-4),
                    **h.MODEL_KWARGS,
                ).train()
                with (
                    mock.patch.object(
                        clean_route, "build_label_partition", wraps=conference.build_label_partition
                    ) as spy_part,
                    mock.patch.object(
                        conference, "build_label_partition", wraps=conference.build_label_partition
                    ) as spy_conf_part,
                ):
                    out = model(
                        x, timestep, h.LABELS.clone(),
                        clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                    )
                out.square().mean().backward()
                self.assertTrue(bool(torch.isfinite(out).all()))
                self.assertEqual(spy_part.call_count, 1 if use_uncond else 0)
                self.assertEqual(spy_conf_part.call_count, 0)

        route = h.route_config(align_lam=2.5e-4)
        route["estimated_align_lam"] = 2.5e-4
        dual = h.perturb(
            dual_teacher.DiT(
                MoE_config=h.moe_config(),
                clean_route_config=route,
                reference_config={"skip_intervals": [1, 10, 50]},
                **h.MODEL_KWARGS,
            )
        ).train()
        gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
        with (
            mock.patch.object(
                clean_route, "build_label_partition", wraps=conference.build_label_partition
            ) as spy_clean_part,
            mock.patch.object(
                dual_teacher, "build_label_partition", wraps=conference.build_label_partition
            ) as spy_dual_part,
            mock.patch.object(
                conference, "build_label_partition", wraps=conference.build_label_partition
            ) as spy_conf_part,
        ):
            out = dual(
                x, timestep, h.LABELS.clone(),
                clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                corr_router_generator=gen, validate_timestep_sigma=False,
            )
        out.square().mean().backward()
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertEqual(spy_dual_part.call_count, 1)
        self.assertEqual(spy_clean_part.call_count, 0)
        self.assertEqual(spy_conf_part.call_count, 0)

        # Direct _reference_velocity with mixed cond/uncond labels must stay label-agnostic.
        dual.eval()
        y_emb, mixed_labels = dual.y_embedder(h.LABELS.clone(), False)
        with torch.no_grad():
            ref_vel = dual._reference_velocity(x, timestep, y_emb, mixed_labels)
            expected = dual._run(x, timestep, y_emb, mixed_labels)[:, : dual.in_channels].reshape(x.shape)
        self.assertTrue(torch.equal(ref_vel, expected))

    def test_eval_and_direct_run_still_fallback_cleanly(self):
        model = h.perturb_correctors(h.perturb(h.build_clean_corr(align_lam=5e-4))).eval()
        x, timestep, _, _, _ = h.batch()
        with mock.patch.object(
            corr_router, "build_label_partition", wraps=conference.build_label_partition
        ) as spy_part:
            out = model(x, timestep, h.LABELS.clone())
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertEqual(spy_part.call_count, 1)

    def test_compute_router_override_and_mid_forward_relabel_stay_consistent(self):
        torch.manual_seed(11)
        block = conference.SparseMoeBlock(
            num_routed_experts=4,
            hidden_size=16,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            top_k=1,
            use_shared_expert=True,
            use_uncond_expert=True,
            router_weight_mode="identity",
            routing_contrastive_lam=1.0,
            use_top_k_for_routing_contrastive=True,
            routing_contrastive_temperature=0.07,
        ).train()
        hidden = torch.randn(4, 4, 16, requires_grad=True)
        labels = torch.tensor([1, 1000, 2, 1000], dtype=torch.long)

        # Routing override sending every conditional token to expert 0 -> single cluster -> rc loss == 0.
        orig_router = block.compute_router

        def _force_expert_zero(h_in, lbl, ts=None):
            rw, idx, lb = orig_router(h_in, lbl, ts)
            idx_new = idx.clone()
            idx_new[lbl != 1000] = 0
            return rw, idx_new, lb

        with mock.patch.object(block, "compute_router", side_effect=_force_expert_zero):
            _, rc_loss = block(hidden, labels)
        self.assertEqual(float(rc_loss.item()), 0.0)

        # Mid-forward label mutation inside a MoE block pre-hook must invalidate cached partition.
        model = h.perturb_correctors(h.perturb(h.build_corr(no_reference_prob=0.5))).train()
        x, timestep, _, _, sigma = h.batch()
        labels_mut = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
        model.y_embedder.dropout_prob = 0.0
        moes = model.moe_blocks()
        seen_uncond_in_later_block = []

        def _mutate_label_pre_hook(_mod, args):
            if torch.is_grad_enabled():
                args[1][0] = corr_router.UNCOND_LABEL

        def _observe_later_router(h_in, lbl, ts=None):
            rw, idx, lb = orig_later_router(h_in, lbl, ts)
            if torch.is_grad_enabled():
                seen_uncond_in_later_block.append(int(idx[0, 0, 0].item()))
            return rw, idx, lb

        orig_later_router = moes[-1].compute_router
        handle = moes[0].register_forward_pre_hook(_mutate_label_pre_hook)
        try:
            with mock.patch.object(moes[-1], "compute_router", side_effect=_observe_later_router):
                gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
                model(
                    x, timestep, labels_mut.clone(),
                    corr_router_sigma=sigma, corr_router_generator=gen,
                )
        finally:
            handle.remove()
        self.assertEqual(seen_uncond_in_later_block, [moes[-1].num_experts - 1])

    def test_all_cond_auxiliary_pass_hook_mutation_does_not_corrupt_student_labels(self):
        x, timestep, z, noise, sigma = h.batch()
        all_cond = torch.arange(h.BATCH, dtype=torch.long)

        def _attach_aux_label_mutator(model):
            counts = {"any_aux": 0, "teacher": 0}
            moe0 = model.moe_blocks()[0]

            def _pre_hook(_mod, args):
                if not torch.is_grad_enabled():
                    # Mutate on every no-grad pass (including the actual teacher pass
                    # for estimated-teacher models, not only fwd1).
                    args[1][0] = 777
                    counts["any_aux"] += 1
                    if getattr(moe0, "_phase", None) == "teacher":
                        counts["teacher"] += 1

            return moe0.register_forward_pre_hook(_pre_hook), counts

        # 1) Standalone clean_route (use_uncond_expert=True & False).
        for use_uncond in (True, False):
            with self.subTest(kind="clean_route", use_uncond=use_uncond):
                m = clean_route.DiT(
                    MoE_config=h.moe_config(use_uncond_expert=use_uncond),
                    clean_route_config=h.route_config(align_lam=5e-4),
                    **h.MODEL_KWARGS,
                ).train()
                m.y_embedder.dropout_prob = 0.0
                lbl = all_cond.clone()
                handle, counts = _attach_aux_label_mutator(m)
                try:
                    out = m(x, timestep, lbl, clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma)
                    out.square().mean().backward()
                finally:
                    handle.remove()
                self.assertGreater(counts["teacher"], 0)
                self.assertTrue(torch.equal(lbl, all_cond))

        # 2) Dual teacher.
        with self.subTest(kind="dual_teacher"):
            route = h.route_config(align_lam=2.5e-4)
            route["estimated_align_lam"] = 2.5e-4
            m = h.perturb(
                dual_teacher.DiT(
                    MoE_config=h.moe_config(),
                    clean_route_config=route,
                    reference_config={"skip_intervals": [1, 10, 50]},
                    **h.MODEL_KWARGS,
                )
            ).train()
            m.y_embedder.dropout_prob = 0.0
            lbl = all_cond.clone()
            handle, counts = _attach_aux_label_mutator(m)
            try:
                out = m(
                    x, timestep, lbl,
                    clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                    corr_router_generator=torch.Generator().manual_seed(h.GENERATOR_SEED),
                )
                out.square().mean().backward()
            finally:
                handle.remove()
            self.assertGreater(counts["teacher"], 0)
            self.assertTrue(torch.equal(lbl, all_cond))

        # 3) clean_route_corr_router: estimated teacher AND clean teacher all-dropped fallback.
        for teacher_input, prob in (("estimated", 0.5), ("clean", 0.999999)):
            with self.subTest(kind="clean_corr", teacher_input=teacher_input, prob=prob):
                m = h.perturb_correctors(
                    h.perturb(
                        h.build_clean_corr(
                            align_lam=5e-4,
                            align_detach_base=True,
                            teacher_input=teacher_input,
                            corr_overrides={"no_reference_prob": prob, "reference_dropout_mode": "zero"},
                        )
                    )
                ).train()
                m.y_embedder.dropout_prob = 0.0
                lbl = all_cond.clone()
                handle, counts = _attach_aux_label_mutator(m)
                try:
                    out = m(
                        x, timestep, lbl,
                        clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                        corr_router_sigma=sigma,
                        corr_router_generator=torch.Generator().manual_seed(h.GENERATOR_SEED),
                    )
                    out.square().mean().backward()
                finally:
                    handle.remove()
                self.assertGreater(counts["teacher"], 0)
                self.assertTrue(torch.equal(lbl, all_cond))

    def test_null_class_fwd1_y_embedder_and_current_refined_mutations_match_fallback(self):
        x, timestep, z, noise, sigma = h.batch()

        # 1) Null-class fwd1 hook mutating a retained label to UNCOND_LABEL must fall back cleanly.
        for teacher_input in ("clean", "estimated"):
            with self.subTest(case="null_fwd1_label_mut", teacher_input=teacher_input):
                m_fast = h.perturb_correctors(
                    h.perturb(
                        h.build_clean_corr(
                            align_lam=5e-4,
                            align_detach_base=True,
                            teacher_input=teacher_input,
                            corr_overrides={"no_reference_prob": 0.5, "reference_dropout_mode": "null_class"},
                        )
                    )
                ).train()
                m_fast.y_embedder.dropout_prob = 0.0
                m_ref = copy.deepcopy(m_fast).train()

                def _run_with_fwd1_mut(model, *, bypass_partition: bool):
                    call_idx = [0]

                    def _pre_hook(_mod, args):
                        if not torch.is_grad_enabled() and call_idx[0] == 0:
                            args[1][0] = corr_router.UNCOND_LABEL
                        call_idx[0] += 1

                    handle = model.moe_blocks()[0].register_forward_pre_hook(_pre_hook)
                    try:
                        gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
                        ctx = (
                            mock.patch.object(model, "_active_label_partition", return_value=None)
                            if bypass_partition
                            else contextlib.nullcontext()
                        )
                        with ctx:
                            return model(
                                x, timestep, h.LABELS.clone(),
                                clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                                corr_router_sigma=sigma, corr_router_generator=gen,
                            )
                    finally:
                        handle.remove()

                out_fast = _run_with_fwd1_mut(m_fast, bypass_partition=False)
                out_ref = _run_with_fwd1_mut(m_ref, bypass_partition=True)
                self.assertTrue(torch.equal(out_fast, out_ref))

        # 2) Null-class y_embedder hook mutating null_labels from 1000 -> 9 must fall back cleanly.
        for teacher_input in ("clean", "estimated"):
            with self.subTest(case="null_y_embedder_hook_mut", teacher_input=teacher_input):
                m_fast = h.perturb_correctors(
                    h.perturb(
                        h.build_clean_corr(
                            align_lam=5e-4,
                            align_detach_base=True,
                            teacher_input=teacher_input,
                            corr_overrides={"no_reference_prob": 0.5, "reference_dropout_mode": "null_class"},
                        )
                    )
                ).train()
                m_fast.y_embedder.dropout_prob = 0.0
                m_ref = copy.deepcopy(m_fast).train()

                def _run_with_y_emb_mut(model, *, bypass_partition: bool):
                    mutated = [0]

                    def _y_pre_hook(_mod, args):
                        # Auxiliary null-class embedding call uses train=False.
                        if len(args) >= 2 and args[1] is False:
                            args[0].fill_(9)
                            mutated[0] += 1

                    handle = model.y_embedder.register_forward_pre_hook(_y_pre_hook)
                    try:
                        gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
                        ctx = (
                            mock.patch.object(model, "_active_label_partition", return_value=None)
                            if bypass_partition
                            else contextlib.nullcontext()
                        )
                        with ctx:
                            out = model(
                                x, timestep, h.LABELS.clone(),
                                clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                                corr_router_sigma=sigma, corr_router_generator=gen,
                            )
                    finally:
                        handle.remove()
                    self.assertEqual(mutated[0], 1)
                    return out

                out_fast = _run_with_y_emb_mut(m_fast, bypass_partition=False)
                out_ref = _run_with_y_emb_mut(m_ref, bypass_partition=True)
                self.assertTrue(torch.equal(out_fast, out_ref))

        # 3) current_refined hook mutating pass-0 x_embedder input must NOT leak into refinement pass.
        m_cr = h.perturb_correctors(
            h.perturb(h.build_corr(reference_mode="current_refined", no_reference_prob=0.5))
        ).train()
        m_cr.y_embedder.dropout_prob = 0.0
        captured_x_inputs = []

        def _x_pre_hook(_mod, args):
            if not torch.is_grad_enabled():
                captured_x_inputs.append(args[0].detach().clone())
                if len(captured_x_inputs) == 1:
                    # Mutate the first auxiliary pass's x_embedder input in-place.
                    args[0].add_(0.25)

        handle = m_cr.x_embedder.register_forward_pre_hook(_x_pre_hook)
        try:
            gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
            out_cr = m_cr(
                x.clone(), timestep, h.LABELS.clone(),
                corr_router_sigma=sigma, corr_router_generator=gen,
            )
        finally:
            handle.remove()
        self.assertTrue(bool(torch.isfinite(out_cr).all()))
        # No-grad x_embedder calls:
        # [0]=seed current x_est, [1]=seed _no_reference zeros, [2]=refinement current x, [3]=refinement seed reference_embed.
        self.assertGreaterEqual(len(captured_x_inputs), 3)
        self.assertTrue(bool((captured_x_inputs[1] == 0).all()))
        self.assertTrue(
            torch.equal(captured_x_inputs[0], captured_x_inputs[2]),
            "refinement pass reused mutated x_est instead of gathering fresh latents",
        )
        self.assertFalse(torch.equal(captured_x_inputs[0] + 0.25, captured_x_inputs[2]))

    def test_channels_last_and_permuted_inputs_preserve_layout_and_bit_exact_parity(self):
        x, timestep, z, noise, sigma = h.batch()
        x_cl = x.squeeze(2).to(memory_format=torch.channels_last)
        z_cl = z.squeeze(2).to(memory_format=torch.channels_last)
        noise_cl = noise.squeeze(2).to(memory_format=torch.channels_last)
        self.assertTrue(x_cl.is_contiguous(memory_format=torch.channels_last))

        select_modules = (conference, corr_router, clean_route, clean_corr, dual_teacher)

        for kind, teacher_input in (
            ("corr", None),
            ("clean_corr", "clean"),
            ("clean_corr", "estimated"),
            ("clean_route", None),
            ("dual_teacher", None),
        ):
            with self.subTest(layout="channels_last", kind=kind, teacher_input=teacher_input):
                if kind == "corr":
                    m_fast = h.perturb_correctors(h.perturb(h.build_corr(no_reference_prob=0.5))).train()
                elif kind == "clean_corr":
                    m_fast = h.perturb_correctors(
                        h.perturb(
                            h.build_clean_corr(
                                align_lam=5e-4,
                                align_detach_base=True,
                                teacher_input=teacher_input,
                                corr_overrides={"no_reference_prob": 0.5, "reference_dropout_mode": "null_class"},
                            )
                        )
                    ).train()
                elif kind == "clean_route":
                    m_fast = clean_route.DiT(
                        MoE_config=h.moe_config(),
                        clean_route_config=h.route_config(align_lam=5e-4),
                        **h.MODEL_KWARGS,
                    ).train()
                else:
                    route = h.route_config(align_lam=2.5e-4)
                    route["estimated_align_lam"] = 2.5e-4
                    m_fast = h.perturb(
                        dual_teacher.DiT(
                            MoE_config=h.moe_config(),
                            clean_route_config=route,
                            reference_config={"skip_intervals": [1, 10, 50]},
                            **h.MODEL_KWARGS,
                        )
                    ).train()
                m_ref = copy.deepcopy(m_fast).train()

                seen_cl = []

                def _check_cl(_mod, args):
                    seen_cl.append(args[0].is_contiguous(memory_format=torch.channels_last))

                def _call_model(model, *, force_index_layout: bool):
                    torch.manual_seed(h.DROPOUT_SEED)
                    gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
                    with contextlib.ExitStack() as stack:
                        spies = []
                        if force_index_layout:
                            for mod in select_modules:
                                if hasattr(mod, "_select_batch"):
                                    spies.append(
                                        stack.enter_context(
                                            mock.patch.object(
                                                mod, "_select_batch",
                                                side_effect=lambda t, i, expected_batch_size=None: t[i],
                                            )
                                        )
                                    )
                        if kind == "corr":
                            out = model(x_cl, timestep, h.LABELS.clone(), corr_router_sigma=sigma, corr_router_generator=gen)
                        elif kind == "clean_corr":
                            out = model(
                                x_cl, timestep, h.LABELS.clone(),
                                clean_route_z=z_cl, clean_route_noise=noise_cl, clean_route_sigma=sigma,
                                corr_router_sigma=sigma, corr_router_generator=gen,
                            )
                        elif kind == "clean_route":
                            out = model(
                                x_cl, timestep, h.LABELS.clone(),
                                clean_route_z=z_cl, clean_route_noise=noise_cl, clean_route_sigma=sigma,
                            )
                        else:
                            out = model(
                                x_cl, timestep, h.LABELS.clone(),
                                clean_route_z=z_cl, clean_route_noise=noise_cl, clean_route_sigma=sigma,
                                corr_router_generator=gen,
                            )
                        if force_index_layout:
                            self.assertGreater(sum(s.call_count for s in spies), 0)
                        return out

                handle = m_fast.x_embedder.register_forward_pre_hook(_check_cl)
                try:
                    out_fast = _call_model(m_fast, force_index_layout=False)
                finally:
                    handle.remove()
                out_fast.square().mean().backward()

                out_ref = _call_model(m_ref, force_index_layout=True)
                out_ref.square().mean().backward()

                self.assertTrue(seen_cl and all(seen_cl), f"expected all channels_last inputs, got {seen_cl}")
                self.assertTrue(torch.equal(out_fast, out_ref))
                for (name, p_f), (_, p_r) in zip(m_fast.named_parameters(), m_ref.named_parameters()):
                    if p_f.requires_grad:
                        self.assertTrue(torch.equal(p_f.grad, p_r.grad), f"channels_last grad mismatch on {name}")

        # All-conditional inputs with arbitrary permuted non-contiguous strides must match t[arange] strides.
        torch.manual_seed(99)
        _, _, _, _, sigma_p = h.batch()
        b_sz, ch, hh, ww = x_cl.shape
        x_perm = torch.randn(hh, b_sz, ww, ch).permute(1, 3, 0, 2)
        z_perm = torch.randn(hh, b_sz, ww, ch).permute(1, 3, 0, 2)
        noise_perm = torch.randn(hh, b_sz, ww, ch).permute(1, 3, 0, 2)
        all_cond = torch.arange(b_sz, dtype=torch.long)
        self.assertFalse(x_perm.is_contiguous())
        self.assertFalse(x_perm.is_contiguous(memory_format=torch.channels_last))

        expected_perm_stride = x_perm[torch.ones(b_sz, dtype=torch.bool)].stride()
        self.assertNotEqual(x_perm.stride(), expected_perm_stride)

        for kind, teacher_input in (
            ("clean_route", None),
            ("dual_teacher", None),
            ("clean_corr", "clean"),
            ("clean_corr", "estimated"),
        ):
            with self.subTest(layout="permuted_all_cond", kind=kind, teacher_input=teacher_input):
                if kind == "clean_route":
                    m_fast = clean_route.DiT(
                        MoE_config=h.moe_config(),
                        clean_route_config=h.route_config(align_lam=5e-4),
                        **h.MODEL_KWARGS,
                    ).train()
                elif kind == "dual_teacher":
                    route = h.route_config(align_lam=2.5e-4)
                    route["estimated_align_lam"] = 2.5e-4
                    m_fast = h.perturb(
                        dual_teacher.DiT(
                            MoE_config=h.moe_config(),
                            clean_route_config=route,
                            reference_config={"skip_intervals": [1, 10, 50]},
                            **h.MODEL_KWARGS,
                        )
                    ).train()
                else:
                    m_fast = h.perturb_correctors(
                        h.perturb(
                            h.build_clean_corr(
                                align_lam=5e-4,
                                align_detach_base=True,
                                teacher_input=teacher_input,
                                corr_overrides={"no_reference_prob": 0.5, "reference_dropout_mode": "null_class"},
                            )
                        )
                    ).train()
                m_fast.y_embedder.dropout_prob = 0.0
                m_ref = copy.deepcopy(m_fast).train()

                def _run_perm(model, *, force_index_all: bool):
                    gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
                    seen_aux_strides = []

                    def _obs_stride(_mod, args):
                        if not torch.is_grad_enabled():
                            seen_aux_strides.append(args[0].stride())

                    handle = model.x_embedder.register_forward_pre_hook(_obs_stride)
                    try:
                        with contextlib.ExitStack() as stack:
                            spies = []
                            if force_index_all:
                                for mod in select_modules:
                                    if hasattr(mod, "_select_all_batch"):
                                        spies.append(
                                            stack.enter_context(
                                                mock.patch.object(
                                                    mod, "_select_all_batch",
                                                    side_effect=lambda t, i, expected_batch_size=None, clone_if_contiguous=False: t[i],
                                                )
                                            )
                                        )
                            if kind == "clean_route":
                                out = model(
                                    x_perm, timestep, all_cond.clone(),
                                    clean_route_z=z_perm, clean_route_noise=noise_perm, clean_route_sigma=sigma_p,
                                )
                            elif kind == "dual_teacher":
                                out = model(
                                    x_perm, timestep, all_cond.clone(),
                                    clean_route_z=z_perm, clean_route_noise=noise_perm, clean_route_sigma=sigma_p,
                                    corr_router_generator=gen,
                                )
                            else:
                                out = model(
                                    x_perm, timestep, all_cond.clone(),
                                    clean_route_z=z_perm, clean_route_noise=noise_perm, clean_route_sigma=sigma_p,
                                    corr_router_sigma=sigma_p, corr_router_generator=gen,
                                )
                            if force_index_all:
                                self.assertGreater(sum(s.call_count for s in spies), 0)
                            return out, seen_aux_strides
                    finally:
                        handle.remove()

                out_fast, strides_fast = _run_perm(m_fast, force_index_all=False)
                out_fast.square().mean().backward()
                out_ref, strides_ref = _run_perm(m_ref, force_index_all=True)
                out_ref.square().mean().backward()
                self.assertTrue(strides_fast, "expected at least one auxiliary x_embedder call")
                self.assertEqual(strides_fast, strides_ref)
                self.assertNotIn(x_perm.stride(), strides_fast)
                self.assertTrue(torch.equal(out_fast, out_ref))
                for (name, p_f), (_, p_r) in zip(m_fast.named_parameters(), m_ref.named_parameters()):
                    if p_f.requires_grad:
                        self.assertTrue(torch.equal(p_f.grad, p_r.grad), f"permuted grad mismatch on {name}")

        # Singleton permuted input (shape[0] == 1, abnormal batch stride) must match HEAD stride.
        singleton_perm = torch.randn(4, 1, 8, 8).permute(1, 0, 2, 3)[:, :, ::1, ::1]
        # Construct shape=(1, 4, 8, 8) with stride=(64, 64, 8, 1) where is_contiguous() is True yet stride(0) != numel().
        singleton_base = torch.randn(4, 8, 8)
        singleton_weird = singleton_base.as_strided((1, 4, 8, 8), (64, 64, 8, 1))
        self.assertTrue(singleton_weird.is_contiguous())
        self.assertNotEqual(singleton_weird.stride(0), singleton_weird.numel())
        s_idx = torch.arange(1, dtype=torch.long)
        s_mask = torch.ones(1, dtype=torch.bool)
        s_sel = conference._select_all_batch(singleton_weird, s_idx, expected_batch_size=1, clone_if_contiguous=True)
        self.assertEqual(s_sel.stride(), singleton_weird[s_mask].stride())
        self.assertTrue(torch.equal(s_sel, singleton_weird[s_mask]))
        self.assertEqual(
            conference._select_all_batch(singleton_perm, s_idx, expected_batch_size=1).stride(),
            singleton_perm[s_mask].stride(),
        )
        # 1D singleton sliced input with non-1 stride (e.g. stride=(3,)) also reports is_contiguous()=True.
        singleton_1d = torch.randn(10)[::3][:1]
        self.assertTrue(singleton_1d.is_contiguous())
        self.assertEqual(singleton_1d.stride(), (3,))
        s1d_sel = conference._select_all_batch(singleton_1d, s_idx, expected_batch_size=1, clone_if_contiguous=True)
        self.assertEqual(s1d_sel.stride(), singleton_1d[s_mask].stride())
        self.assertTrue(torch.equal(s1d_sel, singleton_1d[s_mask]))

    def test_mismatched_teacher_batch_sizes_raise_index_error(self):
        x, timestep, z, noise, sigma = h.batch()
        all_cond = torch.arange(h.BATCH, dtype=torch.long)
        z_one, noise_one = z[:1], noise[:1]
        z_seven = torch.cat((z, z[:1]), dim=0)
        noise_seven = torch.cat((noise, noise[:1]), dim=0)

        for labels_in, bad_z, bad_noise in (
            (all_cond, z_one, noise_one),
            (h.LABELS, z_seven, noise_seven),
        ):
            for kind in ("clean_route", "dual_teacher", "clean_corr"):
                with self.subTest(kind=kind, bad_rows=int(bad_z.shape[0])):
                    if kind == "clean_route":
                        m = clean_route.DiT(
                            MoE_config=h.moe_config(),
                            clean_route_config=h.route_config(align_lam=5e-4),
                            **h.MODEL_KWARGS,
                        ).train()
                        m.y_embedder.dropout_prob = 0.0
                        with self.assertRaises(IndexError):
                            m(x, timestep, labels_in.clone(), clean_route_z=bad_z, clean_route_noise=bad_noise, clean_route_sigma=sigma)
                    elif kind == "dual_teacher":
                        route = h.route_config(align_lam=2.5e-4)
                        route["estimated_align_lam"] = 2.5e-4
                        m = dual_teacher.DiT(
                            MoE_config=h.moe_config(),
                            clean_route_config=route,
                            reference_config={"skip_intervals": [1, 10, 50]},
                            **h.MODEL_KWARGS,
                        ).train()
                        m.y_embedder.dropout_prob = 0.0
                        with self.assertRaises(IndexError):
                            m(
                                x, timestep, labels_in.clone(),
                                clean_route_z=bad_z, clean_route_noise=bad_noise, clean_route_sigma=sigma,
                                corr_router_generator=torch.Generator().manual_seed(h.GENERATOR_SEED),
                            )
                    else:
                        m = h.build_clean_corr(
                            align_lam=5e-4,
                            align_detach_base=True,
                            teacher_input="clean",
                            corr_overrides={"no_reference_prob": 0.5, "reference_dropout_mode": "null_class"},
                        ).train()
                        m.y_embedder.dropout_prob = 0.0
                        with self.assertRaises(IndexError):
                            m(
                                x, timestep, labels_in.clone(),
                                clean_route_z=bad_z, clean_route_noise=bad_noise, clean_route_sigma=sigma,
                                corr_router_sigma=sigma,
                                corr_router_generator=torch.Generator().manual_seed(h.GENERATOR_SEED),
                            )


class Stage15GroupedGemmCacheAndUnpermuteTests(unittest.TestCase):
    def test_nograd_weight_cache_hits_invalidates_all_mutations_and_preserves_grad_parity(self):
        torch.manual_seed(42)
        experts = nn.ModuleList([MoeMLP(16, 32) for _ in range(4)])
        x = torch.randn(12, 16)
        idx = torch.tensor([0, 2, 1, 3, 0, 1, 2, 3, 0, 2, 2, 1], dtype=torch.long).unsqueeze(1)
        w = torch.randn(12, 1)

        with torch.no_grad():
            ref_out = mgg.grouped_moe_mlp_forward(
                experts, x, idx, w, top_k=1, grouped_mm_fn=_ref_grouped_mm,
                requires_padding=False, compute_dtype=torch.bfloat16,
            )

        with mock.patch.object(torch, "stack", wraps=torch.stack) as spy_stack:
            with mgg.grouped_moe_nograd_weight_cache():
                # Nested re-entrant context must share the outer cache without clearing early.
                with mgg.grouped_moe_nograd_weight_cache():
                    with torch.no_grad():
                        out1 = mgg.grouped_moe_mlp_forward(
                            experts, x, idx, w, top_k=1, grouped_mm_fn=_ref_grouped_mm,
                            requires_padding=False, compute_dtype=torch.bfloat16,
                        )
                        out2 = mgg.grouped_moe_mlp_forward(
                            experts, x, idx, w, top_k=1, grouped_mm_fn=_ref_grouped_mm,
                            requires_padding=False, compute_dtype=torch.bfloat16,
                        )
                self.assertEqual(spy_stack.call_count, 4)
                with torch.no_grad():
                    out3 = mgg.grouped_moe_mlp_forward(
                        experts, x, idx, w, top_k=1, grouped_mm_fn=_ref_grouped_mm,
                        requires_padding=False, compute_dtype=torch.bfloat16,
                    )
                    self.assertEqual(spy_stack.call_count, 4)
                    self.assertTrue(torch.equal(out1, ref_out))
                    self.assertTrue(torch.equal(out2, ref_out))
                    self.assertTrue(torch.equal(out3, ref_out))

                    # In-place mutation invalidates cache.
                    experts[0].up_proj.weight.add_(0.25)
                    out_mut = mgg.grouped_moe_mlp_forward(
                        experts, x, idx, w, top_k=1, grouped_mm_fn=_ref_grouped_mm,
                        requires_padding=False, compute_dtype=torch.bfloat16,
                    )
                    self.assertEqual(spy_stack.call_count, 8)
                    self.assertFalse(torch.equal(out_mut, ref_out))

                    # .data = storage replacement (same Parameter id & version) AND 2x .data = storage ABA.
                    experts[0].up_proj.weight.data = experts[0].up_proj.weight.data + 2.0
                    out_data = mgg.grouped_moe_mlp_forward(
                        experts, x, idx, w, top_k=1, grouped_mm_fn=_ref_grouped_mm,
                        requires_padding=False, compute_dtype=torch.bfloat16,
                    )
                    self.assertEqual(spy_stack.call_count, 12)
                    self.assertFalse(torch.equal(out_data, out_mut))

                    # 2x .data = reassignment (LIFO storage-pointer ABA reuse) must still invalidate.
                    w_before_aba, _, _, _ = mgg._get_or_pack_expert_weights(
                        experts,
                        compute_dtype=torch.bfloat16,
                        contiguous_b=False,
                        device=torch.device("cpu"),
                        has_up_bias=True,
                        has_down_bias=True,
                    )
                    p_aba = experts[0].up_proj.weight
                    p_aba.data = torch.full_like(p_aba, 2.0)
                    p_aba.data = torch.full_like(p_aba, 3.0)
                    w_after_aba, _, _, _ = mgg._get_or_pack_expert_weights(
                        experts,
                        compute_dtype=torch.bfloat16,
                        contiguous_b=False,
                        device=torch.device("cpu"),
                        has_up_bias=True,
                        has_down_bias=True,
                    )
                    self.assertIsNot(w_after_aba, w_before_aba)
                    self.assertTrue(torch.equal(w_after_aba[0].T, p_aba.to(torch.bfloat16)))

                    # Repeated version-0 Parameter replacement (ABA id reuse) must invalidate.
                    prev_out = out_data
                    for val in (1.0, 2.0, 3.0, 4.0):
                        experts[1].down_proj.weight = None
                        gc.collect()
                        experts[1].down_proj.weight = nn.Parameter(torch.full((16, 32), val))
                        cur_out = mgg.grouped_moe_mlp_forward(
                            experts, x, idx, w, top_k=1, grouped_mm_fn=_ref_grouped_mm,
                            requires_padding=False, compute_dtype=torch.bfloat16,
                        )
                        self.assertFalse(torch.equal(cur_out, prev_out))
                        prev_out = cur_out

                    # experts.half() (same Parameter objects, dtype/storage changed) must invalidate.
                    experts.half()
                    out_half = mgg.grouped_moe_mlp_forward(
                        experts, x, idx, w, top_k=1, grouped_mm_fn=_ref_grouped_mm,
                        requires_padding=False, compute_dtype=torch.bfloat16,
                    )
                    experts.float()
                    with mock.patch.object(mgg._NOGRAD_WEIGHT_CACHE_LOCAL, "cache", None):
                        experts.half()
                        ref_half = mgg.grouped_moe_mlp_forward(
                            experts, x, idx, w, top_k=1, grouped_mm_fn=_ref_grouped_mm,
                            requires_padding=False, compute_dtype=torch.bfloat16,
                        )
                        experts.float()
                    self.assertTrue(torch.equal(out_half, ref_half))

                    # inference_mode inside cache must NOT insert inference tensors or poison follow-up no_grad.
                    mgg._NOGRAD_WEIGHT_CACHE_LOCAL.cache.clear()
                    with torch.inference_mode():
                        w_inf, _, _, _ = mgg._get_or_pack_expert_weights(
                            experts,
                            compute_dtype=torch.bfloat16,
                            contiguous_b=False,
                            device=torch.device("cpu"),
                            has_up_bias=True,
                            has_down_bias=True,
                        )
                        self.assertTrue(w_inf.is_inference())
                        self.assertEqual(len(mgg._NOGRAD_WEIGHT_CACHE_LOCAL.cache), 0)
                    w_ng, _, _, _ = mgg._get_or_pack_expert_weights(
                        experts,
                        compute_dtype=torch.bfloat16,
                        contiguous_b=False,
                        device=torch.device("cpu"),
                        has_up_bias=True,
                        has_down_bias=True,
                    )
                    self.assertFalse(w_ng.is_inference())
                    self.assertIsNot(w_ng, w_inf)

                    # Inference-created parameters must hit _tensor_version(...) -> None and bypass cache cleanly.
                    with torch.inference_mode():
                        inf_experts = nn.ModuleList([MoeMLP(16, 32) for _ in range(4)])
                    self.assertIsNone(mgg._tensor_version(inf_experts[0].up_proj.weight))
                    mgg._NOGRAD_WEIGHT_CACHE_LOCAL.cache.clear()
                    w_inf_params, _, _, _ = mgg._get_or_pack_expert_weights(
                        inf_experts,
                        compute_dtype=torch.bfloat16,
                        contiguous_b=False,
                        device=torch.device("cpu"),
                        has_up_bias=True,
                        has_down_bias=True,
                    )
                    self.assertEqual(len(mgg._NOGRAD_WEIGHT_CACHE_LOCAL.cache), 0)
                    self.assertTrue(bool(torch.isfinite(w_inf_params).all()))

                    # FakeTensorMode(allow_non_fake_inputs=True) inside cache must NOT cache FakeTensors.
                    mgg._NOGRAD_WEIGHT_CACHE_LOCAL.cache.clear()
                    with FakeTensorMode(allow_non_fake_inputs=True):
                        w_fake, _, _, _ = mgg._get_or_pack_expert_weights(
                            experts,
                            compute_dtype=torch.bfloat16,
                            contiguous_b=False,
                            device=torch.device("cpu"),
                            has_up_bias=True,
                            has_down_bias=True,
                        )
                        self.assertIsNot(type(w_fake), torch.Tensor)
                        self.assertEqual(len(mgg._NOGRAD_WEIGHT_CACHE_LOCAL.cache), 0)
                    w_real, _, _, _ = mgg._get_or_pack_expert_weights(
                        experts,
                        compute_dtype=torch.bfloat16,
                        contiguous_b=False,
                        device=torch.device("cpu"),
                        has_up_bias=True,
                        has_down_bias=True,
                    )
                    self.assertIs(type(w_real), torch.Tensor)

                    # Exercise requires_padding=True, contiguous_b=True, compute_dtype=float32, and bias=None toggle.
                    for req_pad, cont_b, cdtype in (
                        (True, True, torch.bfloat16),
                        (False, False, torch.float32),
                    ):
                        out_var = mgg.grouped_moe_mlp_forward(
                            experts, x, idx, w, top_k=1, grouped_mm_fn=_ref_grouped_mm,
                            requires_padding=req_pad, contiguous_b=cont_b, compute_dtype=cdtype,
                        )
                        self.assertTrue(bool(torch.isfinite(out_var).all()))

                    saved_biases = [(e.up_proj.bias, e.down_proj.bias) for e in experts]
                    try:
                        for e in experts:
                            e.up_proj.bias = None
                            e.down_proj.bias = None
                        out_nobias = mgg.grouped_moe_mlp_forward(
                            experts, x, idx, w, top_k=1, grouped_mm_fn=_ref_grouped_mm,
                            requires_padding=False, compute_dtype=torch.bfloat16,
                        )
                        with mock.patch.object(mgg._NOGRAD_WEIGHT_CACHE_LOCAL, "cache", None):
                            ref_nobias = mgg.grouped_moe_mlp_forward(
                                experts, x, idx, w, top_k=1, grouped_mm_fn=_ref_grouped_mm,
                                requires_padding=False, compute_dtype=torch.bfloat16,
                            )
                        self.assertTrue(torch.equal(out_nobias, ref_nobias))
                    finally:
                        for e, (ub, db) in zip(experts, saved_biases):
                            e.up_proj.bias = ub
                            e.down_proj.bias = db

                # Nested enable_grad must bypass cache and match exact uncached forward + backward.
                experts_ref = copy.deepcopy(experts)
                x_g = x.detach().clone().requires_grad_(True)
                w_g = w.detach().clone().requires_grad_(True)
                x_ref = x.detach().clone().requires_grad_(True)
                w_ref = w.detach().clone().requires_grad_(True)
                out_g = mgg.grouped_moe_mlp_forward(
                    experts, x_g, idx, w_g, top_k=1, grouped_mm_fn=_ref_grouped_mm,
                    requires_padding=False, compute_dtype=torch.bfloat16,
                )
                out_g.square().mean().backward()
                with mock.patch.object(mgg._NOGRAD_WEIGHT_CACHE_LOCAL, "cache", None):
                    out_g_ref = mgg.grouped_moe_mlp_forward(
                        experts_ref, x_ref, idx, w_ref, top_k=1, grouped_mm_fn=_ref_grouped_mm,
                        requires_padding=False, compute_dtype=torch.bfloat16,
                    )
                    out_g_ref.square().mean().backward()
                self.assertTrue(torch.equal(out_g, out_g_ref))
                self.assertTrue(torch.equal(x_g.grad, x_ref.grad))
                self.assertTrue(torch.equal(w_g.grad, w_ref.grad))
                for p, p_ref in zip(experts.parameters(), experts_ref.parameters()):
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.equal(p.grad, p_ref.grad))

        self.assertIsNone(getattr(mgg._NOGRAD_WEIGHT_CACHE_LOCAL, "cache", None))
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with mgg.grouped_moe_nograd_weight_cache():
                with torch.no_grad():
                    mgg.grouped_moe_mlp_forward(
                        experts, x, idx, w, top_k=1, grouped_mm_fn=_ref_grouped_mm,
                        requires_padding=False, compute_dtype=torch.bfloat16,
                    )
                raise RuntimeError("boom")
        self.assertIsNone(getattr(mgg._NOGRAD_WEIGHT_CACHE_LOCAL, "cache", None))

    def test_unpermute_rows_and_topk2_grouped_forward_backward_bit_exact(self):
        torch.manual_seed(7)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            order = torch.randperm(17, dtype=torch.long)
            # Non-contiguous src and grad_out.
            base = torch.randn(17, 32, dtype=dtype)
            src_a = base[:, ::2].detach().requires_grad_(True)
            src_b = base[:, ::2].detach().requires_grad_(True)
            grad_out = torch.randn(17, 32, dtype=dtype)[:, ::2]
            self.assertFalse(src_a.is_contiguous())
            self.assertFalse(grad_out.is_contiguous())

            out_new = mgg._unpermute_rows(src_a, order)
            out_ref = torch.zeros(src_b.shape, dtype=dtype).index_put((order,), src_b)
            self.assertTrue(torch.equal(out_new, out_ref))
            self.assertTrue(out_new.is_contiguous())

            out_new.backward(grad_out)
            out_ref.backward(grad_out)
            self.assertTrue(torch.equal(src_a.grad, src_b.grad))

            # grad_enabled=True with src.requires_grad=False.
            out_nograd_src = mgg._unpermute_rows(src_a.detach(), order)
            self.assertFalse(out_nograd_src.requires_grad)
            self.assertTrue(torch.equal(out_nograd_src, out_ref.detach()))

        # torch.func.grad & torch.func.functionalize compatibility (both _unpermute_rows and _UnpermuteRows.apply).
        order_f = torch.randperm(9, dtype=torch.long)
        src_f = torch.randn(9, 16)
        g_helper = torch.func.grad(lambda s: mgg._unpermute_rows(s, order_f).square().sum())(src_f)
        g_fn = torch.func.grad(lambda s: mgg._UnpermuteRows.apply(s, order_f).square().sum())(src_f)
        g_ref = torch.func.grad(
            lambda s: torch.zeros(s.shape, dtype=s.dtype).index_put((order_f,), s).square().sum()
        )(src_f)
        self.assertTrue(torch.equal(g_helper, g_ref))
        self.assertTrue(torch.equal(g_fn, g_ref))
        out_func = torch.func.functionalize(lambda s: mgg._unpermute_rows(s, order_f))(src_f)
        out_func_ref = torch.zeros(src_f.shape, dtype=src_f.dtype).index_put((order_f,), src_f)
        self.assertTrue(torch.equal(out_func, out_func_ref))

        # Native forward AD (make_dual, requires_grad=False and True) & raw functional tensors.
        for req_grad in (False, True):
            primal = torch.randn(9, 16, requires_grad=req_grad)
            tangent = torch.randn(9, 16)
            with torch.autograd.forward_ad.dual_level():
                dual = torch.autograd.forward_ad.make_dual(primal, tangent)
                y_new = mgg._unpermute_rows(dual, order_f)
                y_ref = torch.zeros(dual.shape, dtype=dual.dtype).index_put((order_f,), dual)
                p_new, t_new = torch.autograd.forward_ad.unpack_dual(y_new)
                p_ref, t_ref = torch.autograd.forward_ad.unpack_dual(y_ref)
                self.assertTrue(torch.equal(p_new, p_ref))
                self.assertTrue(torch.equal(t_new, t_ref))

        raw_f_src = torch._to_functional_tensor(src_f)
        raw_f_ord = torch._to_functional_tensor(order_f)
        raw_out = mgg._unpermute_rows(raw_f_src, raw_f_ord)
        self.assertEqual(tuple(raw_out.shape), tuple(src_f.shape))

        # Raw functional routing weights inside grouped_moe_mlp_forward under torch.no_grad().
        experts_raw = nn.ModuleList([MoeMLP(16, 32) for _ in range(4)])
        x_raw = torch.randn(8, 16)
        idx_raw = torch.tensor([[0], [1], [2], [3], [0], [2], [1], [3]], dtype=torch.long)
        w_raw = torch.randn(8, 1)
        with torch.no_grad():
            for req_pad in (False, True):
                out_raw_func = mgg.grouped_moe_mlp_forward(
                    experts_raw,
                    x_raw,
                    idx_raw,
                    torch._to_functional_tensor(w_raw),
                    top_k=1,
                    grouped_mm_fn=_ref_grouped_mm,
                    requires_padding=req_pad,
                    compute_dtype=torch.bfloat16,
                )
                self.assertEqual(tuple(out_raw_func.shape), (8, 16))

        # top_k=2 through grouped_moe_mlp_forward under BF16 autocast vs naive reference.
        experts_a = nn.ModuleList([MoeMLP(16, 32) for _ in range(4)])
        experts_b = copy.deepcopy(experts_a)
        x_a = torch.randn(10, 16, requires_grad=True)
        x_b = x_a.detach().clone().requires_grad_(True)
        idx = torch.tensor([[0, 1], [2, 3], [1, 0], [3, 2], [0, 2],
                            [1, 3], [2, 0], [3, 1], [0, 3], [1, 2]], dtype=torch.long)
        w_a = torch.randn(10, 2, requires_grad=True)
        w_b = w_a.detach().clone().requires_grad_(True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y_a = mgg.grouped_moe_mlp_forward(
                experts_a, x_a, idx, w_a, top_k=2, grouped_mm_fn=_ref_grouped_mm,
                requires_padding=True, compute_dtype=torch.bfloat16,
            )
            y_b = mgg.grouped_moe_mlp_forward(
                experts_b, x_b, idx, w_b, top_k=2, grouped_mm_fn=_ref_grouped_mm,
                requires_padding=False, compute_dtype=torch.bfloat16,
            )
        y_a.square().mean().backward()
        y_b.square().mean().backward()
        self.assertTrue(torch.equal(y_a, y_b))
        self.assertTrue(torch.equal(x_a.grad, x_b.grad))
        self.assertTrue(torch.equal(w_a.grad, w_b.grad))

    def test_homogeneous_cache_hits_and_invalidates_on_all_mutations(self):
        experts = nn.ModuleList([MoeMLP(16, 32) for _ in range(4)])
        dev = torch.device("cpu")
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, dev))
        self.assertIn(experts, mgg._HOMOGENEOUS_LOCAL.cache)
        # Warm fast path hit.
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, dev))

        # All 4 hook types on expert / up_proj / down_proj / act_fn.
        for mod in (experts[2], experts[2].up_proj, experts[2].down_proj, experts[2].act_fn):
            for reg_name in (
                "register_forward_hook",
                "register_forward_pre_hook",
                "register_full_backward_hook",
                "register_full_backward_pre_hook",
            ):
                handle = getattr(mod, reg_name)(lambda *args: None)
                try:
                    self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(experts, dev))
                finally:
                    handle.remove()
                self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, dev))

        # Warm in_features / out_features metadata mutation must invalidate.
        experts[0].up_proj.out_features = 33
        try:
            self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(experts, dev))
        finally:
            experts[0].up_proj.out_features = 32
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, dev))

        # Warm fast-path bias removal, wrong bias shape, and wrong bias device must all invalidate.
        saved_bias = experts[1].up_proj.bias
        try:
            for bad_bias in (
                None,
                nn.Parameter(torch.zeros(16)),
                nn.Parameter(torch.empty(32, device="meta")),
            ):
                experts[1].up_proj.bias = saved_bias
                self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, dev))
                self.assertIn(experts, mgg._HOMOGENEOUS_LOCAL.cache)
                experts[1].up_proj.bias = bad_bias
                self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(experts, dev))
        finally:
            experts[1].up_proj.bias = saved_bias
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, dev))

        # Submodule swap & expert swap & act_fn.approximate mutation.
        saved_up = experts[0].up_proj
        try:
            experts[0].up_proj = nn.Linear(16, 48)
            self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(experts, dev))
        finally:
            experts[0].up_proj = saved_up
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, dev))

        saved_approx = experts[0].act_fn.approximate
        try:
            experts[0].act_fn.approximate = "none"
            self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(experts, dev))
        finally:
            experts[0].act_fn.approximate = saved_approx
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, dev))

        # Replacing an expert with a subclass whose __eq__ returns True must still invalidate warm cache.
        class _EvilEqExpert(MoeMLP):
            def __eq__(self, other):
                return True

            def __hash__(self):
                return object.__hash__(self)

            def forward(self, x_in):
                return super().forward(x_in) + 99.0

        saved_expert = experts[0]
        try:
            self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, dev))
            self.assertIn(experts, mgg._HOMOGENEOUS_LOCAL.cache)
            experts[0] = _EvilEqExpert(16, 32)
            self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(experts, dev))
        finally:
            experts[0] = saved_expert
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, dev))

        # Non-nn.Module callable act_fn must not crash on fast path.
        fn_experts = nn.ModuleList([MoeMLP(16, 32) for _ in range(2)])
        for e in fn_experts:
            del e.act_fn
            e.act_fn = F.gelu
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(fn_experts, dev))
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(fn_experts, dev))

        # Unhashable ModuleList subclass and plain list must not crash.
        class _UnhashableModuleList(nn.ModuleList):
            __hash__ = None

        sub_experts = _UnhashableModuleList([MoeMLP(16, 32) for _ in range(2)])
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(sub_experts, dev))
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp([MoeMLP(16, 32) for _ in range(2)], dev))

        # clear_capability_cache() and WeakKeyDictionary GC eviction.
        mgg.clear_capability_cache()
        self.assertNotIn(experts, mgg._HOMOGENEOUS_LOCAL.cache)
        tmp_experts = nn.ModuleList([MoeMLP(16, 32) for _ in range(2)])
        ref = weakref.ref(tmp_experts)
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(tmp_experts, dev))
        del tmp_experts
        gc.collect()
        self.assertIsNone(ref())


class Stage15CachesThreadSafetyAndParityTests(unittest.TestCase):
    def test_timestep_and_skip_interval_caches_safe_under_inference_and_fake_tensor_mode(self):
        # First call under FakeTensorMode must NOT poison module-level caches.
        with FakeTensorMode():
            t_fake = torch.tensor([10.0, 250.0, 999.0])
            _ = TimestepEmbedder.timestep_embedding(t_fake, dim=32, max_period=123)
            _ = corr_router._get_skip_interval_gaps((2, 7, 13), torch.device("cpu"), allow_cache=True)

        # Real eager call after FakeTensorMode must work and support autograd.
        with torch.inference_mode():
            t_inf = torch.tensor([10.0, 250.0, 999.0])
            emb_inf = TimestepEmbedder.timestep_embedding(t_inf, dim=32, max_period=123)
            gaps_inf = corr_router._get_skip_interval_gaps((2, 7, 13), torch.device("cpu"))

        t_grad = torch.tensor([10.0, 250.0, 999.0], requires_grad=True)
        emb_grad = TimestepEmbedder.timestep_embedding(t_grad, dim=32, max_period=123)
        self.assertTrue(torch.equal(emb_inf, emb_grad.detach()))
        emb_grad.square().sum().backward()
        self.assertIsNotNone(t_grad.grad)
        self.assertTrue(bool(torch.isfinite(t_grad.grad).all()))

        gaps_grad = corr_router._get_skip_interval_gaps((2, 7, 13), torch.device("cpu"))
        self.assertFalse(gaps_grad.is_inference())
        self.assertTrue(torch.equal(gaps_inf, gaps_grad))

        # FakeTensorMode AFTER eager warm cache must also work (including direct _get_skip_interval_gaps).
        with FakeTensorMode():
            t_fake2 = torch.tensor([10.0, 250.0, 999.0])
            emb_fake2 = TimestepEmbedder.timestep_embedding(t_fake2, dim=32, max_period=123)
            self.assertEqual(tuple(emb_fake2.shape), (3, 32))
            gaps_fake2 = corr_router._get_skip_interval_gaps((2, 7, 13), torch.device("cpu"))
            self.assertIsNot(type(gaps_fake2), torch.Tensor)
            sigma_fake = torch.tensor([0.2, 0.5])
            labels_fake = torch.tensor([1, 1000])
            gen_fake = torch.Generator().manual_seed(0)
            use_ref_f, prev_sig_f = corr_router.draw_reference_plan(
                sigma_fake, labels_fake, (2, 7, 13), 0.5, gen_fake
            )
            self.assertEqual(tuple(use_ref_f.shape), (2,))
            self.assertEqual(tuple(prev_sig_f.shape), (2,))

        # torch.func.functionalize on cold caches must NEVER contaminate any of the 3 caches.
        _TIMESTEP_FREQ_CACHE.pop((32, 777.0, torch.device("cpu")), None)
        corr_router._SKIP_INTERVAL_CACHE.pop(((3, 11, 29), torch.device("cpu")), None)
        torch.func.functionalize(
            lambda t_in: TimestepEmbedder.timestep_embedding(t_in, dim=32, max_period=777)
        )(torch.tensor([10.0, 250.0]))
        self.assertNotIn((32, 777.0, torch.device("cpu")), _TIMESTEP_FREQ_CACHE)

        torch.func.functionalize(
            lambda s_in: corr_router._get_skip_interval_gaps((3, 11, 29), torch.device("cpu")) + s_in.sum()
        )(torch.tensor([1.0]))
        self.assertNotIn(((3, 11, 29), torch.device("cpu")), corr_router._SKIP_INTERVAL_CACHE)

        # Follow-up eager lookups populate plain tensors with valid storage (data_ptr() != 0).
        _ = TimestepEmbedder.timestep_embedding(torch.tensor([10.0, 250.0]), dim=32, max_period=777)
        cached_freq = _TIMESTEP_FREQ_CACHE[(32, 777.0, torch.device("cpu"))]
        self.assertNotEqual(cached_freq.data_ptr(), 0)
        self.assertFalse(torch._is_functional_tensor(cached_freq))
        cached_gap = corr_router._get_skip_interval_gaps((3, 11, 29), torch.device("cpu"))
        self.assertNotEqual(cached_gap.data_ptr(), 0)
        self.assertFalse(torch._is_functional_tensor(cached_gap))

        experts_func = nn.ModuleList([MoeMLP(16, 32) for _ in range(2)])
        with mgg.grouped_moe_nograd_weight_cache(), torch.no_grad():
            def _pack_inside_func(dummy):
                w_u, _, _, _ = mgg._get_or_pack_expert_weights(
                    experts_func,
                    compute_dtype=torch.bfloat16,
                    contiguous_b=False,
                    device=torch.device("cpu"),
                    has_up_bias=True,
                    has_down_bias=True,
                )
                return w_u.float().sum() + dummy.sum()

            torch.func.functionalize(_pack_inside_func)(torch.tensor([1.0]))
            self.assertEqual(len(mgg._NOGRAD_WEIGHT_CACHE_LOCAL.cache), 0)
            w_eager, _, _, _ = mgg._get_or_pack_expert_weights(
                experts_func,
                compute_dtype=torch.bfloat16,
                contiguous_b=False,
                device=torch.device("cpu"),
                has_up_bias=True,
                has_down_bias=True,
            )
            self.assertFalse(torch._is_functional_tensor(w_eager))
            self.assertNotEqual(w_eager.data_ptr(), 0)

        # Simulated CUDA stream switch inside one cache scope must separate cache keys.
        class _FakeCudaDevice:
            type = "cuda"

        class _FakeStream:
            def __init__(self, sid):
                self.cuda_stream = sid

        fake_dev = _FakeCudaDevice()
        with mgg.grouped_moe_nograd_weight_cache(), torch.no_grad():
            with mock.patch.object(torch.cuda, "current_stream", return_value=_FakeStream(101)):
                w_s1, _, _, _ = mgg._get_or_pack_expert_weights(
                    experts_func,
                    compute_dtype=torch.bfloat16,
                    contiguous_b=False,
                    device=fake_dev,
                    has_up_bias=True,
                    has_down_bias=True,
                )
            with mock.patch.object(torch.cuda, "current_stream", return_value=_FakeStream(202)):
                w_s2, _, _, _ = mgg._get_or_pack_expert_weights(
                    experts_func,
                    compute_dtype=torch.bfloat16,
                    contiguous_b=False,
                    device=fake_dev,
                    has_up_bias=True,
                    has_down_bias=True,
                )
            self.assertIsNot(w_s1, w_s2)
            self.assertEqual(len(mgg._NOGRAD_WEIGHT_CACHE_LOCAL.cache), 2)

        # TorchFunctionMode must NEVER contaminate cold caches or be bypassed by warm caches.
        class _AddOneOpsMode(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                if func in (torch.arange, torch.tensor, torch.stack):
                    return out + 1
                return out

        _TIMESTEP_FREQ_CACHE.pop((32, 888.0, torch.device("cpu")), None)
        corr_router._SKIP_INTERVAL_CACHE.pop(((4, 8, 12), torch.device("cpu")), None)
        t_probe = torch.tensor([10.0, 250.0])
        with _AddOneOpsMode():
            emb_tfm_cold = TimestepEmbedder.timestep_embedding(t_probe, dim=32, max_period=888)
            gaps_tfm_cold = corr_router._get_skip_interval_gaps((4, 8, 12), torch.device("cpu"))
        self.assertNotIn((32, 888.0, torch.device("cpu")), _TIMESTEP_FREQ_CACHE)
        self.assertNotIn(((4, 8, 12), torch.device("cpu")), corr_router._SKIP_INTERVAL_CACHE)

        emb_eager = TimestepEmbedder.timestep_embedding(t_probe, dim=32, max_period=888)
        gaps_eager = corr_router._get_skip_interval_gaps((4, 8, 12), torch.device("cpu"))
        self.assertFalse(torch.equal(emb_tfm_cold, emb_eager))
        self.assertFalse(torch.equal(gaps_tfm_cold, gaps_eager))
        with _AddOneOpsMode():
            emb_tfm_warm = TimestepEmbedder.timestep_embedding(t_probe, dim=32, max_period=888)
            gaps_tfm_warm = corr_router._get_skip_interval_gaps((4, 8, 12), torch.device("cpu"))
        self.assertTrue(torch.equal(emb_tfm_warm, emb_tfm_cold))
        self.assertTrue(torch.equal(gaps_tfm_warm, gaps_tfm_cold))

        with mgg.grouped_moe_nograd_weight_cache(), torch.no_grad():
            with _AddOneOpsMode():
                w_tfm_cold, _, _, _ = mgg._get_or_pack_expert_weights(
                    experts_func, compute_dtype=torch.bfloat16, contiguous_b=False,
                    device=torch.device("cpu"), has_up_bias=True, has_down_bias=True,
                )
            self.assertEqual(len(mgg._NOGRAD_WEIGHT_CACHE_LOCAL.cache), 0)
            w_plain, _, _, _ = mgg._get_or_pack_expert_weights(
                experts_func, compute_dtype=torch.bfloat16, contiguous_b=False,
                device=torch.device("cpu"), has_up_bias=True, has_down_bias=True,
            )
            self.assertFalse(torch.equal(w_tfm_cold, w_plain))
            with _AddOneOpsMode():
                w_tfm_warm, _, _, _ = mgg._get_or_pack_expert_weights(
                    experts_func, compute_dtype=torch.bfloat16, contiguous_b=False,
                    device=torch.device("cpu"), has_up_bias=True, has_down_bias=True,
                )
            self.assertTrue(torch.equal(w_tfm_warm, w_tfm_cold))

        # Cold-cache torch.jit.trace, torch.compile(fullgraph=True), and torch.export must all succeed.
        _TIMESTEP_FREQ_CACHE.pop((256, 10000.0, torch.device("cpu")), None)
        corr_router._SKIP_INTERVAL_CACHE.pop(((1, 4, 5), torch.device("cpu")), None)
        emb_mod = TimestepEmbedder(64).eval()
        t_trace = torch.tensor([10.0, 20.0])
        traced_emb = torch.jit.trace(emb_mod, t_trace, check_trace=True)
        self.assertTrue(torch.allclose(traced_emb(t_trace), emb_mod(t_trace)))
        traced_gaps = torch.jit.trace(
            lambda i: corr_router._get_skip_interval_gaps((1, 4, 5), i.device)[i],
            torch.tensor([0, 2]),
            check_trace=True,
        )
        self.assertEqual(tuple(traced_gaps(torch.tensor([0, 2])).shape), (2,))

        compiled_emb = torch.compile(emb_mod, fullgraph=True, backend="eager")
        self.assertTrue(torch.equal(compiled_emb(t_trace), emb_mod(t_trace)))
        compiled_gaps = torch.compile(
            lambda i: corr_router._get_skip_interval_gaps((1, 4, 5), i.device)[i],
            fullgraph=True,
            backend="eager",
        )
        self.assertTrue(
            torch.equal(
                compiled_gaps(torch.tensor([0, 2])),
                corr_router._get_skip_interval_gaps((1, 4, 5), torch.device("cpu"))[torch.tensor([0, 2])],
            )
        )
        exported = torch.export.export(emb_mod, (t_trace,))
        self.assertTrue(torch.equal(exported.module()(t_trace), emb_mod(t_trace)))

        # moe_grouped_gemm compile(fullgraph=True), strict export, check_trace=True, forward-AD, and hook GC.
        class _PackMod(nn.Module):
            def __init__(self, exps):
                super().__init__()
                self.experts = exps

            def forward(self, dummy):
                u, _, _, _ = mgg._get_or_pack_expert_weights(
                    self.experts, compute_dtype=torch.bfloat16, contiguous_b=False,
                    device=dummy.device, has_up_bias=True, has_down_bias=True,
                )
                return u.float().sum() + dummy.sum()

        class _UnpermMod(nn.Module):
            def forward(self, src, order):
                return mgg._unpermute_rows(src, order)

        def _pure_grouped_mm(mat_a, mat_b, *, offs, out_dtype=None):
            # Pure tensor ops (no .tolist()) for torch.jit.trace check_trace=True.
            dtype = mat_a.dtype if out_dtype is None else out_dtype
            return (mat_a.float() @ mat_b[0].float()).to(dtype)

        class _GroupedMod(nn.Module):
            def __init__(self, exps):
                super().__init__()
                self.experts = exps

            def forward(self, x_in, idx_in, w_in):
                return mgg.grouped_moe_mlp_forward(
                    self.experts, x_in, idx_in, w_in, top_k=1,
                    grouped_mm_fn=_pure_grouped_mm, requires_padding=False, compute_dtype=torch.bfloat16,
                )

        pack_mod = _PackMod(nn.ModuleList([MoeMLP(16, 32) for _ in range(2)]))
        dummy_in = torch.tensor([1.0])
        with torch.no_grad():
            self.assertTrue(
                torch.equal(
                    torch.compile(pack_mod, fullgraph=True, backend="eager")(dummy_in),
                    pack_mod(dummy_in),
                )
            )
            self.assertTrue(
                torch.equal(torch.export.export(pack_mod, (dummy_in,)).module()(dummy_in), pack_mod(dummy_in))
            )
            self.assertTrue(
                torch.equal(torch.jit.trace(pack_mod, (dummy_in,), check_trace=True)(dummy_in), pack_mod(dummy_in))
            )

        unperm_mod = _UnpermMod()
        src_u = torch.randn(5, 8, requires_grad=True)
        ord_u = torch.randperm(5, dtype=torch.long)
        self.assertTrue(
            torch.equal(
                torch.compile(unperm_mod, fullgraph=True, backend="eager")(src_u, ord_u),
                unperm_mod(src_u, ord_u),
            )
        )
        self.assertTrue(
            torch.equal(
                torch.export.export(unperm_mod, (src_u, ord_u)).module()(src_u, ord_u),
                unperm_mod(src_u, ord_u),
            )
        )
        self.assertTrue(
            torch.equal(
                torch.jit.trace(unperm_mod, (src_u, ord_u), check_trace=True)(src_u, ord_u),
                unperm_mod(src_u, ord_u),
            )
        )

        # TorchFunctionMode on _unpermute_rows.
        class _CountingUnpermMode(TorchFunctionMode):
            def __init__(self):
                self.ops = []

            def __torch_function__(self, func, types, args=(), kwargs=None):
                self.ops.append(func)
                return func(*args, **(kwargs or {}))

        with _CountingUnpermMode() as cm_u:
            out_u_tfm = mgg._unpermute_rows(src_u, ord_u)
        self.assertTrue(torch.equal(out_u_tfm, unperm_mod(src_u, ord_u)))
        self.assertGreater(len(cm_u.ops), 0)

        # grouped_moe_mlp_forward trace with requires_grad=True (checks no_grad_epilogue consistency).
        g_mod = _GroupedMod(nn.ModuleList([MoeMLP(16, 32) for _ in range(2)]))
        gx = torch.randn(4, 16, requires_grad=True)
        gidx = torch.tensor([[0], [0], [1], [1]], dtype=torch.long)
        gw = torch.randn(4, 1, requires_grad=True)
        traced_g = torch.jit.trace(g_mod, (gx, gidx, gw), check_trace=True)
        self.assertTrue(torch.equal(traced_g(gx, gidx, gw), g_mod(gx, gidx, gw)))

        # Packed-weight cache must NOT return stale forward-AD tangent when the SAME dual parameter's tangent changes.
        exps_fad = nn.ModuleList([MoeMLP(16, 32) for _ in range(2)])
        with mgg.grouped_moe_nograd_weight_cache(), torch.no_grad():
            with torch.autograd.forward_ad.dual_level():
                base_w = exps_fad[0].up_proj.weight.detach().clone()
                tangent_w = torch.ones_like(base_w)
                dual_w = torch.autograd.forward_ad.make_dual(base_w, tangent_w)
                del exps_fad[0].up_proj.weight
                exps_fad[0].up_proj.weight = dual_w
                u1, _, _, _ = mgg._get_or_pack_expert_weights(
                    exps_fad, compute_dtype=torch.float32, contiguous_b=False,
                    device=torch.device("cpu"), has_up_bias=True, has_down_bias=True,
                )
                t1 = torch.autograd.forward_ad.unpack_dual(u1).tangent.sum().item()
                self.assertEqual(t1, float(base_w.numel()))
                tangent_w.mul_(2.0)
                u2, _, _, _ = mgg._get_or_pack_expert_weights(
                    exps_fad, compute_dtype=torch.float32, contiguous_b=False,
                    device=torch.device("cpu"), has_up_bias=True, has_down_bias=True,
                )
                t2 = torch.autograd.forward_ad.unpack_dual(u2).tangent.sum().item()
                self.assertEqual(t2, 2.0 * t1)
                self.assertEqual(len(mgg._NOGRAD_WEIGHT_CACHE_LOCAL.cache), 0)

        # Homogeneous cache must NOT retain a discarded owning model when an expert hook closes over it.
        class _OwningModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.experts = nn.ModuleList([MoeMLP(16, 32) for _ in range(2)])

        owner = _OwningModel()
        owner_ref = weakref.ref(owner)
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(owner.experts, torch.device("cpu")))
        owner.experts[0].register_forward_hook(lambda _m, _i, _o, _owner=owner: None)
        del owner
        gc.collect()
        self.assertIsNone(owner_ref(), "homogeneous cache retained discarded model via hook closure cycle")

    def test_compile_homogeneous_functional_bias_and_two_tensor_parity(self):
        # 1. experts_are_homogeneous_moe_mlp under fullgraph compile & strict export (cold and warm).
        class _HomMod(nn.Module):
            def __init__(self):
                super().__init__()
                self.experts = nn.ModuleList([MoeMLP(16, 32) for _ in range(2)])

            def forward(self, x_in):
                if mgg.experts_are_homogeneous_moe_mlp(self.experts, x_in.device):
                    return x_in + 1.0
                return x_in - 1.0

        mgg.clear_capability_cache()
        hom_mod = _HomMod()
        x_hom = torch.randn(2, 4)
        self.assertTrue(
            torch.equal(
                torch.compile(hom_mod, fullgraph=True, backend="eager")(x_hom),
                hom_mod(x_hom),
            )
        )
        self.assertTrue(
            torch.equal(
                torch.export.export(hom_mod, (x_hom,), strict=True).module()(x_hom),
                hom_mod(x_hom),
            )
        )
        # Warm cache, then compile/export again.
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(hom_mod.experts, x_hom.device))
        self.assertTrue(
            torch.equal(
                torch.compile(hom_mod, fullgraph=True, backend="eager")(x_hom),
                hom_mod(x_hom),
            )
        )
        self.assertTrue(
            torch.equal(
                torch.export.export(hom_mod, (x_hom,), strict=True).module()(x_hom),
                hom_mod(x_hom),
            )
        )

        # 2. Raw functional up_proj.bias / down_proj.bias inside grouped_moe_mlp_forward under no_grad.
        for req_pad in (False, True):
            with self.subTest(func_bias_pad=req_pad):
                exps_ref = nn.ModuleList([MoeMLP(16, 32) for _ in range(2)])
                exps_func = copy.deepcopy(exps_ref)
                for e in exps_func:
                    ub = e.up_proj.bias.detach().clone()
                    db = e.down_proj.bias.detach().clone()
                    del e.up_proj.bias
                    del e.down_proj.bias
                    e.up_proj.bias = torch._to_functional_tensor(ub)
                    e.down_proj.bias = torch._to_functional_tensor(db)
                gx = torch.randn(4, 16)
                gidx = torch.tensor([[0], [1], [0], [1]], dtype=torch.long)
                gw = torch.randn(4, 1)
                with torch.no_grad():
                    out_ref = mgg.grouped_moe_mlp_forward(
                        exps_ref, gx, gidx, gw, top_k=1,
                        grouped_mm_fn=_ref_grouped_mm, requires_padding=req_pad, compute_dtype=torch.bfloat16,
                    )
                    out_func = mgg.grouped_moe_mlp_forward(
                        exps_func, gx, gidx, gw, top_k=1,
                        grouped_mm_fn=_ref_grouped_mm, requires_padding=req_pad, compute_dtype=torch.bfloat16,
                    )
                self.assertTrue(torch._is_functional_tensor(out_func))
                self.assertTrue(torch.equal(torch._from_functional_tensor(out_func), out_ref))

        # 3. TwoTensor wrapper subclass parity through _unpermute_rows (no-grad & grad).
        order = torch.tensor([2, 0, 3, 1], dtype=torch.long)
        for req_grad in (False, True):
            with self.subTest(unperm_two_tensor_grad=req_grad):
                a = torch.randn(4, 6)
                b = torch.randn(4, 6)
                tt = TwoTensor(a, b)
                if req_grad:
                    tt = tt.requires_grad_(True)
                out_tt = mgg._unpermute_rows(tt, order)
                self.assertIs(type(out_tt), TwoTensor)
                self.assertTrue(torch.equal(out_tt.a, torch.zeros_like(a).index_put((order,), a)))
                self.assertTrue(torch.equal(out_tt.b, torch.zeros_like(b).index_put((order,), b)))
                if req_grad:
                    g_out = TwoTensor(torch.ones_like(a), torch.full_like(b, 2.0))
                    (g_in,) = torch.autograd.grad(out_tt, tt, grad_outputs=g_out)
                    self.assertIs(type(g_in), TwoTensor)
                    self.assertTrue(torch.equal(g_in.a, torch.ones_like(a)))
                    self.assertTrue(torch.equal(g_in.b, torch.full_like(b, 2.0)))

        # 4. TwoTensor flat_weights & expert biases through grouped_moe_mlp_forward (no_grad & enable_grad).
        def _subclass_mm(mat_a, mat_b, *, offs, out_dtype=None):
            dtype = mat_a.dtype if out_dtype is None else out_dtype
            chunks = []
            prev = 0
            for g, end in enumerate(offs.tolist()):
                if end > prev:
                    chunks.append((mat_a[prev:end].float() @ mat_b[g].float()).to(dtype))
                prev = end
            return torch.cat(chunks, dim=0)

        for use_no_grad in (True, False):
            with self.subTest(grouped_two_tensor_no_grad=use_no_grad):
                exps_w = nn.ModuleList([MoeMLP(16, 32) for _ in range(2)])
                gx = torch.randn(4, 16)
                gidx = torch.tensor([[0], [1], [0], [1]], dtype=torch.long)
                wa = torch.randn(4, 1)
                wb = torch.randn(4, 1)
                wt = TwoTensor(wa, wb)
                if not use_no_grad:
                    wt = wt.requires_grad_(True)
                ctx = torch.no_grad() if use_no_grad else torch.enable_grad()
                with ctx:
                    out_w = mgg.grouped_moe_mlp_forward(
                        exps_w, gx, gidx, wt, top_k=1,
                        grouped_mm_fn=_subclass_mm, requires_padding=False, compute_dtype=torch.bfloat16,
                    )
                    ref_wa = mgg.grouped_moe_mlp_forward(
                        exps_w, gx, gidx, wa, top_k=1,
                        grouped_mm_fn=_subclass_mm, requires_padding=False, compute_dtype=torch.bfloat16,
                    )
                    ref_wb = mgg.grouped_moe_mlp_forward(
                        exps_w, gx, gidx, wb, top_k=1,
                        grouped_mm_fn=_subclass_mm, requires_padding=False, compute_dtype=torch.bfloat16,
                    )
                self.assertIs(type(out_w), TwoTensor)
                self.assertTrue(torch.equal(out_w.a, ref_wa))
                self.assertTrue(torch.equal(out_w.b, ref_wb))

                exps_a = nn.ModuleList([MoeMLP(16, 32) for _ in range(2)])
                exps_b = copy.deepcopy(exps_a)
                exps_t = copy.deepcopy(exps_a)
                for et, ea, eb in zip(exps_t, exps_a, exps_b):
                    eb.up_proj.bias.data.add_(0.25)
                    eb.down_proj.bias.data.sub_(0.15)
                    ub_t = TwoTensor(ea.up_proj.bias.detach().clone(), eb.up_proj.bias.detach().clone())
                    db_t = TwoTensor(ea.down_proj.bias.detach().clone(), eb.down_proj.bias.detach().clone())
                    del et.up_proj.bias, et.down_proj.bias
                    et.up_proj.bias = ub_t
                    et.down_proj.bias = db_t
                gw_plain = torch.randn(4, 1)
                with ctx:
                    out_b = mgg.grouped_moe_mlp_forward(
                        exps_t, gx, gidx, gw_plain, top_k=1,
                        grouped_mm_fn=_subclass_mm, requires_padding=False, compute_dtype=torch.bfloat16,
                    )
                    ref_ba = mgg.grouped_moe_mlp_forward(
                        exps_a, gx, gidx, gw_plain, top_k=1,
                        grouped_mm_fn=_subclass_mm, requires_padding=False, compute_dtype=torch.bfloat16,
                    )
                    ref_bb = mgg.grouped_moe_mlp_forward(
                        exps_b, gx, gidx, gw_plain, top_k=1,
                        grouped_mm_fn=_subclass_mm, requires_padding=False, compute_dtype=torch.bfloat16,
                    )
                self.assertIs(type(out_b), TwoTensor)
                self.assertTrue(torch.equal(out_b.a, ref_ba))
                self.assertTrue(torch.equal(out_b.b, ref_bb))

        # 5. Forward-AD dual tensors with plain primal and wrapped (TwoTensor) or raw functional tangents.
        for req_grad in (False, True):
            with self.subTest(forward_ad_wrapped_tangent_grad=req_grad):
                with torch.autograd.forward_ad.dual_level():
                    primal = torch.randn(4, 6, requires_grad=req_grad)
                    ta = torch.randn(4, 6)
                    tb = torch.randn(4, 6)
                    dual_tt = torch.autograd.forward_ad.make_dual(primal, TwoTensor(ta, tb))
                    with mock.patch.object(mgg._UnpermuteRows, "apply", wraps=mgg._UnpermuteRows.apply) as spy_apply:
                        out_dual_tt = mgg._unpermute_rows(dual_tt, order)
                        self.assertEqual(spy_apply.call_count, 0)
                    p_out, t_out = torch.autograd.forward_ad.unpack_dual(out_dual_tt)
                    self.assertTrue(torch.equal(p_out, torch.zeros_like(primal).index_put((order,), primal)))
                    self.assertIs(type(t_out), TwoTensor)
                    self.assertTrue(torch.equal(t_out.a, torch.zeros_like(ta).index_put((order,), ta)))
                    self.assertTrue(torch.equal(t_out.b, torch.zeros_like(tb).index_put((order,), tb)))

                    tf = torch.randn(4, 6)
                    dual_func = torch.autograd.forward_ad.make_dual(primal, torch._to_functional_tensor(tf))
                    out_dual_func = mgg._unpermute_rows(dual_func, order)
                    _, tf_out = torch.autograd.forward_ad.unpack_dual(out_dual_func)
                    self.assertTrue(torch._is_functional_tensor(tf_out))
                    self.assertTrue(
                        torch.equal(
                            torch._from_functional_tensor(tf_out),
                            torch.zeros_like(tf).index_put((order,), tf),
                        )
                    )

                    # Reverse-over-forward grad_fn parity on req_grad=False primal + req_grad=True tangent
                    # catches removing forward_ad._current_level >= 0 (IndexPutBackward0 vs IndexCopyBackward0).
                    if not req_grad:
                        t_rg = torch.randn(4, 6, requires_grad=True)
                        dual_rg = torch.autograd.forward_ad.make_dual(primal, t_rg)
                        _, t_rg_out = torch.autograd.forward_ad.unpack_dual(mgg._unpermute_rows(dual_rg, order))
                        _, t_rg_ref = torch.autograd.forward_ad.unpack_dual(
                            torch.zeros(dual_rg.shape, device=dual_rg.device, dtype=dual_rg.dtype).index_put((order,), dual_rg)
                        )
                        self.assertIs(type(t_rg_out.grad_fn), type(t_rg_ref.grad_fn))
                        self.assertTrue(torch.equal(t_rg_out, t_rg_ref))

        # Directly exercise _UnpermuteRows.jvp with wrapped (TwoTensor) & raw functional tangents.
        with torch.autograd.forward_ad.dual_level():
            primal_jvp = torch.randn(4, 6, requires_grad=True)
            ta_j, tb_j, tf_j = torch.randn(4, 6), torch.randn(4, 6), torch.randn(4, 6)
            with mock.patch.object(mgg._UnpermuteRows, "jvp", wraps=mgg._UnpermuteRows.jvp) as spy_jvp:
                out_j_tt = mgg._UnpermuteRows.apply(
                    torch.autograd.forward_ad.make_dual(primal_jvp, TwoTensor(ta_j, tb_j)), order
                )
                out_j_func = mgg._UnpermuteRows.apply(
                    torch.autograd.forward_ad.make_dual(primal_jvp, torch._to_functional_tensor(tf_j)), order
                )
                self.assertEqual(spy_jvp.call_count, 2)
            _, tj_tt = torch.autograd.forward_ad.unpack_dual(out_j_tt)
            self.assertIs(type(tj_tt), TwoTensor)
            self.assertTrue(torch.equal(tj_tt.a, torch.zeros_like(ta_j).index_put((order,), ta_j)))
            self.assertTrue(torch.equal(tj_tt.b, torch.zeros_like(tb_j).index_put((order,), tb_j)))
            _, tj_func = torch.autograd.forward_ad.unpack_dual(out_j_func)
            self.assertTrue(torch._is_functional_tensor(tj_func))
            self.assertTrue(
                torch.equal(
                    torch._from_functional_tensor(tj_func),
                    torch.zeros_like(tf_j).index_put((order,), tf_j),
                )
            )

        # Forward-AD dual flat_weights & expert biases under no_grad grouped_moe_mlp_forward:
        # giving flat_input a plain tangent while bias/weights carry a raw functional tangent
        # hard-crashes in-place add_/mul_ if forward_ad._current_level < 0 is removed from no_grad_epilogue.
        exps_fad_g = nn.ModuleList([MoeMLP(16, 32) for _ in range(2)])
        gx_f = torch.randn(4, 16)
        gx_tan = torch.randn(4, 16)
        gidx_f = torch.tensor([[0], [1], [0], [1]], dtype=torch.long)
        gw_p = torch.randn(4, 1)
        gw_ta = torch.randn(4, 1)
        with torch.no_grad(), torch.autograd.forward_ad.dual_level():
            dual_gx = torch.autograd.forward_ad.make_dual(gx_f, gx_tan)
            # (a) Mixed plain input tangent + raw functional flat_weights tangent.
            out_gw_plain_ref = mgg.grouped_moe_mlp_forward(
                exps_fad_g, dual_gx, gidx_f, torch.autograd.forward_ad.make_dual(gw_p, gw_ta),
                top_k=1, grouped_mm_fn=_subclass_mm, requires_padding=False, compute_dtype=torch.bfloat16,
            )
            out_gw_func = mgg.grouped_moe_mlp_forward(
                exps_fad_g, dual_gx, gidx_f,
                torch.autograd.forward_ad.make_dual(gw_p, torch._to_functional_tensor(gw_ta)),
                top_k=1, grouped_mm_fn=_subclass_mm, requires_padding=False, compute_dtype=torch.bfloat16,
            )
            _, tan_gw_ref = torch.autograd.forward_ad.unpack_dual(out_gw_plain_ref)
            _, tan_gw_func = torch.autograd.forward_ad.unpack_dual(out_gw_func)
            self.assertTrue(torch._is_functional_tensor(tan_gw_func))
            self.assertTrue(torch.equal(torch._from_functional_tensor(tan_gw_func), tan_gw_ref))

            # (b) Mixed plain input tangent + raw functional up_proj.bias / down_proj.bias tangent.
            for bias_attr in ("up_proj", "down_proj"):
                exps_ref_b = copy.deepcopy(exps_fad_g)
                exps_func_b = copy.deepcopy(exps_fad_g)
                mod_ref = getattr(exps_ref_b[0], bias_attr)
                mod_func = getattr(exps_func_b[0], bias_attr)
                b0 = mod_ref.bias.detach().clone()
                b0_tan = torch.ones_like(b0)
                del mod_ref.bias, mod_func.bias
                mod_ref.bias = torch.autograd.forward_ad.make_dual(b0, b0_tan)
                mod_func.bias = torch.autograd.forward_ad.make_dual(b0, torch._to_functional_tensor(b0_tan))
                out_b_ref = mgg.grouped_moe_mlp_forward(
                    exps_ref_b, dual_gx, gidx_f, gw_p, top_k=1,
                    grouped_mm_fn=_subclass_mm, requires_padding=False, compute_dtype=torch.bfloat16,
                )
                out_b_func = mgg.grouped_moe_mlp_forward(
                    exps_func_b, dual_gx, gidx_f, gw_p, top_k=1,
                    grouped_mm_fn=_subclass_mm, requires_padding=False, compute_dtype=torch.bfloat16,
                )
                _, tan_b_ref = torch.autograd.forward_ad.unpack_dual(out_b_ref)
                _, tan_b_func = torch.autograd.forward_ad.unpack_dual(out_b_func)
                self.assertIsNotNone(tan_b_func)
                tan_b_val = (
                    torch._from_functional_tensor(tan_b_func)
                    if torch._is_functional_tensor(tan_b_func)
                    else tan_b_func
                )
                self.assertTrue(torch.equal(tan_b_val, tan_b_ref))

            # (c) Plain input (no tangent) + raw functional down_proj.bias tangent must match HEAD non-functional tangent.
            exps_fad_b = copy.deepcopy(exps_fad_g)
            db0 = exps_fad_b[0].down_proj.bias.detach().clone()
            del exps_fad_b[0].down_proj.bias
            exps_fad_b[0].down_proj.bias = torch.autograd.forward_ad.make_dual(
                db0, torch._to_functional_tensor(torch.ones_like(db0))
            )
            out_gb = mgg.grouped_moe_mlp_forward(
                exps_fad_b, gx_f, gidx_f, gw_p, top_k=1,
                grouped_mm_fn=_subclass_mm, requires_padding=False, compute_dtype=torch.bfloat16,
            )
            _, tan_gb = torch.autograd.forward_ad.unpack_dual(out_gb)
            self.assertIsNotNone(tan_gb)
            self.assertFalse(torch._is_functional_tensor(tan_gb))
            expected_tan_gb = torch.zeros_like(gx_f)
            expected_tan_gb[0] = gw_p[0].float()
            expected_tan_gb[2] = gw_p[2].float()
            self.assertTrue(torch.equal(tan_gb, expected_tan_gb))

    def test_training_step_bit_exact_forward_backward_parity_vs_uncached_fallback(self):
        x, timestep, z, noise, sigma = h.batch()
        for teacher_input, overrides in (
            ("clean", {"no_reference_prob": 0.5, "reference_dropout_mode": "null_class"}),
            ("estimated", {"no_reference_prob": 0.25, "reference_dropout_mode": "null_class", "reference_time_mode": "log_gap"}),
            ("clean", {"reference_mode": "current_refined", "no_reference_prob": 0.5}),
        ):
            with self.subTest(teacher_input=teacher_input, overrides=overrides):
                m_fast = h.perturb_correctors(
                    h.perturb(
                        h.build_clean_corr(
                            align_lam=5e-4,
                            align_detach_base=True,
                            teacher_input=teacher_input,
                            corr_overrides=overrides,
                        )
                    )
                ).train()
                m_ref = copy.deepcopy(m_fast).train()

                torch.manual_seed(h.DROPOUT_SEED)
                gen_fast = torch.Generator().manual_seed(h.GENERATOR_SEED)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    out_fast = m_fast(
                        x, timestep, h.LABELS.clone(),
                        clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                        corr_router_sigma=sigma, corr_router_generator=gen_fast,
                        validate_timestep_sigma=False,
                    )
                out_fast.float().square().mean().backward()

                # Force m_ref to genuinely bypass prebuilt partitions & no-grad weight cache (both clean & estimated).
                torch.manual_seed(h.DROPOUT_SEED)
                gen_ref = torch.Generator().manual_seed(h.GENERATOR_SEED)
                with (
                    mock.patch.object(m_ref, "_active_label_partition", return_value=None),
                    mock.patch.object(clean_corr, "grouped_moe_nograd_weight_cache", side_effect=contextlib.nullcontext) as spy_bypass_cc,
                    mock.patch.object(corr_router, "grouped_moe_nograd_weight_cache", side_effect=contextlib.nullcontext),
                    torch.autocast("cpu", dtype=torch.bfloat16),
                ):
                    out_ref = m_ref(
                        x, timestep, h.LABELS.clone(),
                        clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                        corr_router_sigma=sigma, corr_router_generator=gen_ref,
                        validate_timestep_sigma=True,
                    )
                self.assertEqual(spy_bypass_cc.call_count, 1)
                out_ref.float().square().mean().backward()

                self.assertTrue(torch.equal(out_fast, out_ref))
                for (name, p_f), (_, p_r) in zip(m_fast.named_parameters(), m_ref.named_parameters()):
                    if p_f.requires_grad:
                        self.assertIsNotNone(p_f.grad, name)
                        self.assertTrue(torch.equal(p_f.grad, p_r.grad), f"grad mismatch on {name}")

    def test_concurrent_eval_and_deepcopy_are_isolated(self):
        model = h.perturb_correctors(h.perturb(h.build_clean_corr(align_lam=5e-4))).eval()
        x1, t1, _, _, _ = h.batch()
        x2 = x1[:2].clone()
        t2 = t1[:2].clone()
        l1 = torch.tensor([1, 1000, 2, 3, 1000, 7], dtype=torch.long)
        l2 = torch.tensor([1000, 5], dtype=torch.long)

        with torch.no_grad():
            ref1 = model(x1, t1, l1)
            ref2 = model(x2, t2, l2)

        def _run_eval(idx):
            with torch.no_grad():
                if idx % 2 == 0:
                    return torch.equal(model(x1, t1, l1), ref1)
                return torch.equal(model(x2, t2, l2), ref2)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_run_eval, range(16)))
        self.assertTrue(all(results))

        cloned = copy.deepcopy(model)
        with torch.no_grad():
            self.assertTrue(torch.equal(cloned(x1, t1, l1), ref1))


if __name__ == "__main__":
    unittest.main()
