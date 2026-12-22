"""CPU checks for corr_router_config.detach_inputs and the 2026-12-22 B/L ablations."""
import copy
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
import yaml

from config import cfg
from models.auxiliary_loss import backward_with_auxiliary_loss
from models import models_ProMoE_TC_corr_router as corr_router
import sample
from test import test_models_ProMoE_TC_corr_router as h
from test.test_align_loss_and_no_align_2026_12_21 import (
    DELTA_PARENT, EXPECTED_LATENT_PATH, MODEL_NAME, load_yaml, make_batch,
)
import train
from utils import deep_update


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("scripts/_run_times/2026_12_22")
PARENT = f"{DELTA_PARENT}_no_align"
STEM = f"{PARENT}_no_input_detach"
CENTERED_STEM = f"{DELTA_PARENT}_align_centered_mse"
CENTERED_L1_STEM = f"{DELTA_PARENT}_align_centered_l1"
KL_LAM_SWEEP_STEMS = (
    f"{DELTA_PARENT}_align_lam0p005",
    f"{DELTA_PARENT}_align_lam0p00005",
)
L_PARENT = DELTA_PARENT.replace("B_", "L_", 1)
L_CONTROL = f"{L_PARENT}_no_align"
L_STEM = f"{L_CONTROL}_no_input_detach"
L_MODEL = "ProMoE_TC_L_clean_route_corr_router"


def experiment_paths(stem, model):
    return (
        f"configs/004_ProMoE_{stem}.yaml",
        f"scripts/corr_router/run_{stem}_train_sample_eval.sh",
        f"outputs/{model}/004_ProMoE_{stem}/",
    )


def tiny_model(
    stem,
    *,
    full_depth=False,
    seed=0,
    perturb=True,
    corr_overrides=None,
    clean_overrides=None,
    moe_overrides=None,
):
    merged = copy.deepcopy(cfg)
    deep_update(merged, load_yaml(stem))
    cls, key = train.model_dict[merged.model_name]
    if corr_overrides:
        merged[key]["corr_router_config"].update(corr_overrides)
    if clean_overrides:
        merged[key]["clean_route_config"].update(clean_overrides)
    if moe_overrides:
        merged[key]["MoE_config"].update(moe_overrides)
    kwargs = dict(merged[key], **h.MODEL_KWARGS)
    if full_depth:
        kwargs["depth"] = merged[key]["depth"]
    kwargs.update(hidden_size=16, num_heads=2)
    moe = kwargs["MoE_config"]
    moe.moe_intermediate_size = moe.shared_expert_intermediate_size = 32
    torch.manual_seed(seed)
    model = cls(**kwargs)
    return h.perturb_correctors(h.perturb(model)) if perturb else model


def training_step(model, *, labels=(0, 1000, 2, 3), diagnostics=True, seed=43, z_override=None, zero_fm=False):
    x, t, y, z, noise, sigma = make_batch(seed=seed, labels=labels)
    if z_override is not None:
        z = z_override
    model.train()
    torch.manual_seed(53)
    out = model(
        x, t, y, clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
        corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(19),
        training_step=1, record_diagnostics=diagnostics,
    )
    # Leave AddAuxiliaryLoss in the backward graph when isolating KL.
    loss = out.sum() * 0.0 if zero_fm else out.square().mean()
    backward_with_auxiliary_loss(loss, torch.amp.GradScaler("cpu", enabled=False), 1)
    return out.detach()


def capture_corrector_deltas(model, x, t, y, z, noise, sigma):
    """Run a training forward pass and capture each MoE block's live corrector output."""
    deltas = []
    handles = [
        block.corrector.register_forward_hook(lambda _m, _inp, out: deltas.append(out))
        for block in model.moe_blocks()
    ]
    try:
        model.train()
        torch.manual_seed(53)
        model(
            x, t, y, clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
            corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(19),
            training_step=1, record_diagnostics=False,
        )
    finally:
        for handle in handles:
            handle.remove()
    return deltas


def _ddp_worker(rank, init_method, stem):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=init_method)
    try:
        ddp = DistributedDataParallel(tiny_model(stem, full_depth=True, seed=7))
        batches = ((0, 1000, 2, 3), (1000, 1000))
        # Swap the rank with no conditional tokens and exercise the next reduction.
        for step in range(2):
            ddp.zero_grad(set_to_none=True)
            training_step(ddp, labels=batches[(rank + step) % 2], diagnostics=False)
            for name, param in ddp.named_parameters():
                if param.requires_grad and (param.grad is None or not torch.isfinite(param.grad).all()):
                    raise AssertionError(f"rank {rank} step {step}: missing or non-finite gradient for {name}")
            for block in ddp.module.moe_blocks():
                if not torch.count_nonzero(block.corrector.out.weight.grad):
                    raise AssertionError(f"rank {rank} step {step}: missing reduced corrector gradient")
    finally:
        dist.destroy_process_group()


class CorrRouterDetachInputsTests(unittest.TestCase):
    def test_config_validation_and_defaults(self):
        base = h.corr_config()
        self.assertIs(corr_router.parse_corr_router_config(base)["detach_inputs"], True)
        self.assertIs(corr_router.parse_corr_router_config({**base, "detach_inputs": True})["detach_inputs"], True)
        self.assertIs(corr_router.parse_corr_router_config({**base, "detach_inputs": False})["detach_inputs"], False)
        for bad in (0, 1, "false", None):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "detach_inputs"):
                    corr_router.parse_corr_router_config({**base, "detach_inputs": bad})
        block = tiny_model(PARENT, perturb=False).moe_blocks()[0]
        with self.assertRaisesRegex(ValueError, "detach_inputs"):
            block.init_corr_router(
                8, torch.Generator().manual_seed(1), detach_inputs=0,
            )

    def test_initial_parameters_and_step0_parity_with_parent(self):
        actual = tiny_model(STEM, full_depth=True, seed=23, perturb=False)
        parent = tiny_model(PARENT, full_depth=True, seed=23, perturb=False)
        self.assertIs(actual.detach_inputs, False)
        self.assertIs(parent.detach_inputs, True)
        actual_params = dict(actual.named_parameters())
        parent_params = dict(parent.named_parameters())
        self.assertEqual(list(actual_params), list(parent_params))
        for name, param in actual_params.items():
            self.assertEqual(param.shape, parent_params[name].shape, name)
            self.assertTrue(torch.equal(param, parent_params[name]), name)
        # Step 0 has zero-initialized corrector.out: forward and gradients are bit-identical.
        self.assertTrue(torch.equal(training_step(actual), training_step(parent)))
        for name, param in actual.named_parameters():
            if param.requires_grad:
                self.assertTrue(torch.equal(param.grad, parent_params[name].grad), name)

    def test_explicit_detach_inputs_true_matches_default(self):
        default = tiny_model(PARENT, seed=9)
        explicit = tiny_model(PARENT, seed=9, corr_overrides={"detach_inputs": True})
        self.assertTrue(torch.equal(training_step(default), training_step(explicit)))
        explicit_params = dict(explicit.named_parameters())
        for name, param in default.named_parameters():
            if param.requires_grad:
                self.assertTrue(torch.equal(param.grad, explicit_params[name].grad), name)

    def test_delta_gradients_flow_to_active_backbone_inputs_only(self):
        x, t, y, z, noise, sigma = make_batch(seed=43)

        # 1. Parent (detach_inputs=True): corrector delta has NO gradient path to backbone.
        detached = tiny_model(PARENT, seed=9)
        deltas = capture_corrector_deltas(detached, x, t, y, z, noise, sigma)
        self.assertEqual(len(deltas), len(detached.moe_blocks()))
        delta_loss = sum(d.square().mean() for d in deltas)
        backbone_targets = (
            detached.x_embedder.proj.weight,
            detached.blocks[0].attn.qkv.weight,
            detached.blocks[1].attn.qkv.weight,
            detached.moe_blocks()[0].cluster_centers,
            detached.t_embedder.mlp[0].weight,
            detached.y_embedder.embedding_table.weight,
        )
        grads = torch.autograd.grad(delta_loss, backbone_targets, allow_unused=True)
        for idx, grad in enumerate(grads):
            self.assertIsNone(grad, f"detached backbone target {idx} should not receive corrector grad")

        # 2. Target config (detach_inputs=False, {e, h, delta_sigma}): delta reaches x_embedder and earlier blocks,
        # while masked s keeps each block's own cluster_centers disconnected from its own delta (and the last block's
        # cluster_centers disconnected from all deltas).
        attached = tiny_model(STEM, seed=9)
        deltas = capture_corrector_deltas(attached, x, t, y, z, noise, sigma)
        delta_loss = sum(d.square().mean() for d in deltas)
        g_x, g_b0, g_b1_attn, g_last_centers = torch.autograd.grad(
            delta_loss,
            (
                attached.x_embedder.proj.weight,
                attached.blocks[0].attn.qkv.weight,
                attached.blocks[1].attn.qkv.weight,
                attached.moe_blocks()[-1].cluster_centers,
            ),
            allow_unused=True,
            retain_graph=True,
        )
        for name, grad in (("x_embedder", g_x), ("blocks[0].attn", g_b0), ("blocks[1].attn", g_b1_attn)):
            self.assertIsNotNone(grad, name)
            self.assertGreater(grad.abs().max().item(), 0.0, name)
        self.assertIsNone(g_last_centers)
        # First block's own delta also cannot reach its own prototypes when use_score_input=False.
        (g_first_own_centers,) = torch.autograd.grad(
            deltas[0].square().mean(),
            (attached.moe_blocks()[0].cluster_centers,),
            allow_unused=True,
        )
        self.assertIsNone(g_first_own_centers)

        # 3. Isolate e alone (use_token_input=False): delta flows directly into x_embedder, NOT into blocks[0].
        e_only = tiny_model(STEM, seed=9, corr_overrides={"use_token_input": False})
        deltas = capture_corrector_deltas(e_only, x, t, y, z, noise, sigma)
        g_x_e, g_b0_e = torch.autograd.grad(
            sum(d.square().mean() for d in deltas),
            (e_only.x_embedder.proj.weight, e_only.blocks[0].attn.qkv.weight),
            allow_unused=True,
        )
        self.assertIsNotNone(g_x_e)
        self.assertGreater(g_x_e.abs().max().item(), 0.0)
        self.assertIsNone(g_b0_e)

        # 4. Isolate h alone (use_reference_embedding=False): delta flows through h into blocks[0] and blocks[1].attn.
        h_only = tiny_model(STEM, seed=9, corr_overrides={"use_reference_embedding": False})
        deltas = capture_corrector_deltas(h_only, x, t, y, z, noise, sigma)
        g_b0_h, g_b1_h = torch.autograd.grad(
            sum(d.square().mean() for d in deltas),
            (h_only.blocks[0].attn.qkv.weight, h_only.blocks[1].attn.qkv.weight),
            allow_unused=True,
        )
        self.assertIsNotNone(g_b0_h)
        self.assertGreater(g_b0_h.abs().max().item(), 0.0)
        self.assertIsNotNone(g_b1_h)
        self.assertGreater(g_b1_h.abs().max().item(), 0.0)

    def test_detach_inputs_false_isolated_other_inputs_gates_dwconv_and_prestaging(self):
        x, t, y, z, noise, sigma = make_batch(seed=43)

        # Isolate patch_ref under corr_ref_dwconv: disable h/s/c and relative time -> only e+dwconv can reach x_embedder.
        dwconv_only = tiny_model(
            STEM,
            seed=9,
            corr_overrides={
                "use_reference_embedding": True,
                "use_reference_dwconv": True,
                "use_token_input": False,
                "use_score_input": False,
                "use_condition_input": False,
                "use_reference_sigma_input": True,
                "reference_time_mode": "delta_sigma",
            },
        )
        deltas = capture_corrector_deltas(dwconv_only, x, t, y, z, noise, sigma)
        g_x_dw, g_dw, g_b0_dw = torch.autograd.grad(
            sum(d.square().mean() for d in deltas),
            (dwconv_only.x_embedder.proj.weight, dwconv_only.corr_ref_dwconv.weight, dwconv_only.blocks[0].attn.qkv.weight),
            allow_unused=True,
        )
        self.assertIsNotNone(g_x_dw)
        self.assertGreater(g_x_dw.abs().max().item(), 0.0)
        self.assertIsNotNone(g_dw)
        self.assertGreater(g_dw.abs().max().item(), 0.0)
        self.assertIsNone(g_b0_dw)

        # Isolate condition c alone: reaches t_embedder & y_embedder, NOT x_embedder or blocks[0].
        cond_only = tiny_model(
            STEM,
            seed=9,
            corr_overrides={
                "use_reference_embedding": False,
                "use_token_input": False,
                "use_score_input": False,
                "use_condition_input": True,
                "use_reference_sigma_input": False,
                "reference_time_mode": "sigma_ref",
            },
        )
        deltas = capture_corrector_deltas(cond_only, x, t, y, z, noise, sigma)
        g_t_c, g_y_c, g_x_c = torch.autograd.grad(
            sum(d.square().mean() for d in deltas),
            (cond_only.t_embedder.mlp[0].weight, cond_only.y_embedder.embedding_table.weight, cond_only.x_embedder.proj.weight),
            allow_unused=True,
        )
        self.assertIsNotNone(g_t_c)
        self.assertGreater(g_t_c.abs().max().item(), 0.0)
        self.assertIsNotNone(g_y_c)
        self.assertGreater(g_y_c.abs().max().item(), 0.0)
        self.assertIsNone(g_x_c)

        # Isolate reference_sigma_embed r in sigma_ref mode: reaches t_embedder ONLY (not y_embedder or x_embedder).
        sigma_ref_only = tiny_model(
            STEM,
            seed=9,
            corr_overrides={
                "use_reference_embedding": False,
                "use_token_input": False,
                "use_score_input": False,
                "use_condition_input": False,
                "use_reference_sigma_input": True,
                "reference_time_mode": "sigma_ref",
            },
        )
        deltas = capture_corrector_deltas(sigma_ref_only, x, t, y, z, noise, sigma)
        g_t_r, g_y_r, g_x_r = torch.autograd.grad(
            sum(d.square().mean() for d in deltas),
            (sigma_ref_only.t_embedder.mlp[0].weight, sigma_ref_only.y_embedder.embedding_table.weight, sigma_ref_only.x_embedder.proj.weight),
            allow_unused=True,
        )
        self.assertIsNotNone(g_t_r)
        self.assertGreater(g_t_r.abs().max().item(), 0.0)
        self.assertIsNone(g_y_r)
        self.assertIsNone(g_x_r)

        # Isolate score s on the last MoE block: reaches cluster_centers directly via score_proj(cos_sim).
        score_enabled = tiny_model(
            STEM,
            seed=9,
            corr_overrides={"use_score_input": True},
        )
        deltas = capture_corrector_deltas(score_enabled, x, t, y, z, noise, sigma)
        (g_last_centers,) = torch.autograd.grad(
            sum(d.square().mean() for d in deltas),
            (score_enabled.moe_blocks()[-1].cluster_centers,),
            allow_unused=True,
        )
        self.assertIsNotNone(g_last_centers)
        self.assertGreater(g_last_centers.abs().max().item(), 0.0)

        # All-uncond batch with corr_ref_dwconv + detach_inputs=False keeps every param in the DDP graph.
        dwconv_uncond = tiny_model(STEM, seed=9, corr_overrides={"use_reference_dwconv": True})
        training_step(dwconv_uncond, labels=(1000, 1000))
        for name, param in dwconv_uncond.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)

        # Base and decoupled gate_score_source work cleanly with detach_inputs=False.
        for gate_source in ("base", "decoupled"):
            with self.subTest(gate_score_source=gate_source):
                gated = tiny_model(STEM, seed=9, corr_overrides={"gate_score_source": gate_source})
                training_step(gated)
                for name, param in gated.named_parameters():
                    if param.requires_grad:
                        self.assertIsNotNone(param.grad, name)
                        self.assertTrue(torch.isfinite(param.grad).all(), name)

        # Autocast conditional_reference prestaging skips when reference_embed requires grad (detach_inputs=False).
        for detach_flag, expect_prestaged in ((True, True), (False, False)):
            with self.subTest(detach_inputs=detach_flag):
                model = tiny_model(STEM, seed=9, corr_overrides={"detach_inputs": detach_flag})
                ref = model._no_reference(x, sample_sigma=sigma)
                c = model.t_embedder(t) + model.y_embedder(y, False)[0]
                partition = corr_router.build_label_partition(y, uncond_label=corr_router.UNCOND_LABEL)
                with (
                    mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
                    mock.patch.object(torch, "is_autocast_enabled", return_value=True),
                    mock.patch.object(torch, "get_autocast_dtype", return_value=torch.bfloat16),
                ):
                    ctx = model._corr_context(ref, c, t, partition=partition)
                self.assertEqual("conditional_reference" in ctx, expect_prestaged)

        # Standalone corr_router.DiT also supports detach_inputs=False cleanly.
        torch.manual_seed(9)
        standalone = h.perturb_correctors(h.perturb(corr_router.DiT(
            **h.MODEL_KWARGS,
            MoE_config=h.moe_config(),
            corr_router_config=h.corr_config(
                detach_inputs=False, use_token_input=True, reference_time_mode="delta_sigma",
            ),
        )))
        standalone.train()
        out = standalone(
            x, t, y,
            corr_router_sigma=sigma,
            corr_router_generator=torch.Generator().manual_seed(19),
        )
        backward_with_auxiliary_loss(out.square().mean(), torch.amp.GradScaler("cpu", enabled=False), 1)
        for name, param in standalone.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_training_step_changes_backbone_grads_and_keeps_teacher_detached(self):
        attached = tiny_model(STEM, seed=9)
        parent = tiny_model(PARENT, seed=9)
        out_attached = training_step(attached)
        out_parent = training_step(parent)
        # Forward pass is identical; only backward through corrector inputs differs.
        self.assertTrue(torch.equal(out_attached, out_parent))
        self.assertFalse(torch.allclose(attached.x_embedder.proj.weight.grad, parent.x_embedder.proj.weight.grad))
        self.assertFalse(torch.allclose(attached.blocks[0].attn.qkv.weight.grad, parent.blocks[0].attn.qkv.weight.grad))

        # With align_lam=0.0, changing clean_route_z only affects teacher diagnostics, not outputs or gradients.
        other_z = torch.randn(4, 4, 8, 8, generator=torch.Generator().manual_seed(99))
        attached_alt = tiny_model(STEM, seed=9)
        self.assertTrue(torch.equal(out_attached, training_step(attached_alt, z_override=other_z)))
        alt_params = dict(attached_alt.named_parameters())
        for name, param in attached.named_parameters():
            if param.requires_grad:
                self.assertTrue(torch.equal(param.grad, alt_params[name].grad), name)

    def test_pure_kl_reaches_backbone_only_through_active_corrector_inputs(self):
        def pure_kl(stem, **corr_overrides):
            # A fresh zero output projection would block both input paths.
            model = tiny_model(
                stem, full_depth=True, seed=9, perturb=True, corr_overrides=corr_overrides,
                moe_overrides={"routing_contrastive_lam": 0.0},
            )
            out = training_step(model, zero_fm=True)
            for block in model.moe_blocks():
                self.assertEqual(block.align_loss_type, "kl")
                self.assertEqual(block.align_lam, 0.0005)
                self.assertTrue(block.align_detach_base)
                self.assertFalse(block.corrector.use_score_input)
                self.assertEqual(block.last_contrastive_loss.item(), 0.0)
                self.assertGreater(block.last_align_loss.item(), 0.0)
                self.assertGreater(block.corrector.out.weight.grad.abs().max().item(), 0.0)
            # Earlier gates can affect later h. The last block has no downstream KL.
            last = model.moe_blocks()[-1]
            self.assertEqual(last.cluster_centers.grad.abs().max().item(), 0.0)
            return model, out

        control, baseline = pure_kl(DELTA_PARENT)
        attached, actual = pure_kl(DELTA_PARENT, detach_inputs=False)
        self.assertIs(control.detach_inputs, True)
        self.assertIs(attached.detach_inputs, False)
        self.assertTrue(torch.equal(actual, baseline))
        for model, enabled in ((control, False), (attached, True)):
            for param in (model.x_embedder.proj.weight, model.blocks[0].attn.qkv.weight):
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertEqual(param.grad.abs().max().item() > 0.0, enabled)

        # Isolate e and h to distinguish reference embedding gradients from
        # gradients reaching the shared x_embedder through the student tokens.
        e_only, _ = pure_kl(DELTA_PARENT, detach_inputs=False, use_token_input=False)
        self.assertGreater(e_only.x_embedder.proj.weight.grad.abs().max().item(), 0.0)
        self.assertEqual(e_only.blocks[0].attn.qkv.weight.grad.abs().max().item(), 0.0)
        h_only, _ = pure_kl(DELTA_PARENT, detach_inputs=False, use_reference_embedding=False)
        self.assertGreater(h_only.blocks[0].attn.qkv.weight.grad.abs().max().item(), 0.0)

    def test_six_blocks_mixed_and_unconditional_batches(self):
        self._check_full_depth(STEM, 6)

    def test_b_kl_six_blocks_mixed_and_unconditional_batches(self):
        self._check_full_depth(DELTA_PARENT, 6, align_lam=0.0005, corr_overrides={"detach_inputs": False})

    def test_l_twelve_blocks_mixed_and_unconditional_batches(self):
        self._check_full_depth(L_STEM, 12)

    def test_l_no_align_default_detach_twelve_blocks(self):
        self._check_full_depth(L_CONTROL, 12, detach_inputs=True)

    def _check_full_depth(self, stem, num_moe_blocks, *, align_lam=0.0, detach_inputs=False, corr_overrides=None):
        for labels in ((0, 1000, 2, 3), (1000, 1000)):
            with self.subTest(labels=labels):
                model = tiny_model(stem, full_depth=True, seed=7, corr_overrides=corr_overrides)
                self.assertEqual(len(model.moe_blocks()), num_moe_blocks)
                self.assertEqual(model.reference_time_mode, "delta_sigma")
                self.assertIs(model.detach_inputs, detach_inputs)
                out = training_step(model, labels=labels)
                self.assertTrue(torch.isfinite(out).all())
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        self.assertIsNotNone(param.grad, name)
                        self.assertTrue(torch.isfinite(param.grad).all(), name)
                for block in model.moe_blocks():
                    self.assertIs(block.detach_inputs, detach_inputs)
                    self.assertEqual(block.align_lam, align_lam)
                    if align_lam > 0 and any(label != 1000 for label in labels):
                        self.assertGreater(block.last_align_loss.item(), 0.0)
                    else:
                        self.assertEqual(block.last_align_loss.item(), 0.0)
                    if all(label == 1000 for label in labels):
                        self.assertEqual(block.corrector.out.weight.grad.abs().max().item(), 0.0)
                    else:
                        self.assertGreater(block.corrector.out.weight.grad.abs().max().item(), 0.0)

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires CPU Gloo")
    def test_b_two_rank_ddp_gradients_with_an_unconditional_rank(self):
        self._check_two_rank_ddp(STEM)

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires CPU Gloo")
    def test_l_two_rank_ddp_gradients_with_an_unconditional_rank(self):
        for stem in (L_CONTROL, L_STEM):
            with self.subTest(stem=stem):
                self._check_two_rank_ddp(stem)

    def _check_two_rank_ddp(self, stem):
        with tempfile.TemporaryDirectory(dir=ROOT / "test") as tmp:
            mp.spawn(_ddp_worker, args=((Path(tmp) / "init").as_uri(), stem), nprocs=2, join=True)

    @torch.no_grad()
    def test_two_step_cfg_sampling_matches_parent(self):
        torch.manual_seed(31)
        noise = torch.randn(2, 4, 1, 8, 8)

        def denoise(stem):
            model = tiny_model(stem, full_depth=True, seed=7).eval()
            settings = copy.deepcopy(cfg)
            deep_update(settings, load_yaml(stem))
            settings.sample_steps = 2
            settings.use_gradient_checkpointing = False
            return sample.denoise_latents(
                model, noise.clone(), torch.tensor([1, 2]), torch.tensor([1000, 1000]),
                settings, 1.5, torch.device("cpu"), uses_corr_reference=True,
            )

        for stem, parent in (
            (STEM, PARENT), (L_CONTROL, L_PARENT), (L_STEM, L_PARENT),
        ):
            with self.subTest(stem=stem):
                latents = denoise(stem)
                self.assertTrue(torch.isfinite(latents).all())
                self.assertTrue(torch.equal(latents, denoise(parent)))


class NoInputDetachManifestTests(unittest.TestCase):
    def test_single_key_change_and_output_guard(self):
        self._check_b_single_key_change(PARENT, STEM, 0.0)

    def _check_b_single_key_change(self, parent, stem, align_lam):
        expected = load_yaml(parent)
        self.assertNotIn("detach_inputs", expected["DiT_B_config"]["corr_router_config"])
        expected["DiT_B_config"]["corr_router_config"]["detach_inputs"] = False
        actual = load_yaml(stem)
        self.assertEqual(actual, expected)
        clean = actual["DiT_B_config"]["clean_route_config"]
        self.assertEqual(clean.get("align_loss_type", "kl"), "kl")
        self.assertEqual(clean["align_lam"], align_lam)
        self.assertEqual(clean["align_temperature"], 0.07)
        self.assertIs(clean["align_detach_base"], True)
        self.assertEqual(clean["teacher_input"], "clean")
        self.assertIs(actual["DiT_B_config"]["corr_router_config"]["detach_inputs"], False)
        self.assertEqual(actual["model_name"], MODEL_NAME)
        self.assertEqual(train.model_dict[MODEL_NAME], sample.model_dict[MODEL_NAME])
        self.assertEqual(actual["gpu_ids"], [0, 1, 2, 3])
        self.assertEqual(actual["total_train_batch_size"], 256)
        self.assertEqual(actual["latent_data_path"], EXPECTED_LATENT_PATH)
        self.assertTrue(actual["use_encoded_latents"])
        self.assertEqual(actual["num_steps"], 500001)
        self.assertEqual(actual["step_list_for_sample"], [300000, 500000])
        self.assertEqual(actual["guide_scale_list"], [1.0, 1.5])
        self.assertEqual(actual["corr_reference_velocity"], "cfg")
        self.assertEqual(actual["num_fid_samples"], 50000)
        self.assertEqual(actual["sample_steps"], 250)
        self._check_output_guard(stem, MODEL_NAME)

    def test_l_no_align_only_changes_alignment_weight_and_output_guard(self):
        expected = load_yaml(L_PARENT)
        dit = expected["DiT_L_config"]
        self.assertEqual(expected["num_steps"], 500001)
        self.assertEqual(expected["step_list_for_sample"], [300000, 500000])
        self.assertEqual(dit["clean_route_config"]["align_lam"], 0.0005)
        self.assertNotIn("detach_inputs", dit["corr_router_config"])
        dit["clean_route_config"]["align_lam"] = 0.0
        actual = load_yaml(L_CONTROL)
        self.assertEqual(actual, expected)
        self.assertNotIn("detach_inputs", actual["DiT_L_config"]["corr_router_config"])
        self._check_l_run(L_CONTROL, actual, PARENT)

    def test_l_input_detach_is_only_difference_from_no_align_control(self):
        expected = load_yaml(L_CONTROL)
        expected["DiT_L_config"]["corr_router_config"]["detach_inputs"] = False
        actual = load_yaml(L_STEM)
        self.assertEqual(actual, expected)
        self.assertIs(actual["DiT_L_config"]["corr_router_config"]["detach_inputs"], False)
        self._check_l_run(L_STEM, actual, STEM)

    def _check_l_run(self, stem, actual, b_stem):
        self.assertEqual(actual["model_name"], L_MODEL)
        self.assertEqual(train.model_dict[L_MODEL][1], "DiT_L_config")
        self.assertEqual(train.model_dict[L_MODEL], sample.model_dict[L_MODEL])
        b = load_yaml(b_stem)["DiT_B_config"]
        for key in ("clean_route_config", "corr_router_config"):
            self.assertEqual(actual["DiT_L_config"][key], b[key])
        self.assertEqual(actual["gpu_ids"], [0, 1, 2, 3])
        self.assertEqual(actual["total_train_batch_size"], 256)
        self.assertEqual(actual["latent_data_path"], EXPECTED_LATENT_PATH)
        self.assertTrue(actual["use_encoded_latents"])
        self.assertEqual(actual["corr_reference_velocity"], "cfg")
        self.assertEqual(actual["guide_scale_list"], [1.0, 1.5])
        self.assertEqual(actual["num_fid_samples"], 50000)
        self.assertEqual(actual["sample_steps"], 250)
        self._check_output_guard(stem, L_MODEL)

    def _check_output_guard(self, stem, model):
        config, _, output = experiment_paths(stem, model)
        guard = subprocess.run(
            [sys.executable, "-B", "scripts/check_output_dir.py", "--config", config],
            cwd=ROOT, text=True, capture_output=True, check=True,
        )
        self.assertIn("RESULT        : OK", guard.stdout)
        self.assertIn(output, guard.stdout)

    def test_launch_chain_batch_order_and_description(self):
        order = (CENTERED_STEM, CENTERED_L1_STEM, *KL_LAM_SWEEP_STEMS, STEM, L_CONTROL, L_STEM)
        self.assertEqual({p.stem for p in (ROOT / RUNS).glob("*.sh")}, set(order))
        self.assertEqual(
            {p.name for p in (ROOT / RUNS).glob("*-describe.txt")},
            {f"{stem}-describe.txt" for stem in order},
        )
        table = (ROOT / RUNS / "commands.md").read_text().strip()
        self.assertNotIn("`", table)
        blocks = table.split("\n\n")
        self.assertEqual(len(blocks), 2)
        lines = blocks[0].splitlines()
        self.assertEqual(lines[:2], ["| 实验描述 | git分支 | 启动命令 | 输出位置 |", "|---|---|---|---|"])
        self.assertEqual(len(lines[2:]), len(order))
        for stem, line in zip(order, lines[2:]):
            with self.subTest(stem=stem):
                wrapper = RUNS / f"{stem}.sh"
                model = L_MODEL if stem in (L_CONTROL, L_STEM) else MODEL_NAME
                _, _, output = experiment_paths(stem, model)
                cells = [cell.strip() for cell in line.strip("|").split("|")]
                self.assertEqual(cells[1:], ["repa", f"bash {wrapper}", output])
                self.assertIn("4 卡", cells[0])
                if stem in (CENTERED_STEM, CENTERED_L1_STEM):
                    self.assertIn("去均值", cells[0])
                    continue  # The centered MSE/L1 suites check their own execution chains.
                if stem in KL_LAM_SWEEP_STEMS:
                    self.assertIn("KL 权重", cells[0])
                    continue  # The KL weight sweep suite checks its own execution chains.
                self.assertIn("detach_inputs", cells[0])
                if model == L_MODEL:
                    self.assertIn("300K 双档评估有效后续训至 500K", cells[0])
                    self.assertIn("不设 FID 阈值", cells[0])
                    self.assertIn("detach_inputs=true" if stem == L_CONTROL else "detach_inputs 设为 false", cells[0])
                self._check_launch(stem, model, output)

        stop_lines = blocks[1].splitlines()
        self.assertEqual(stop_lines[:2], ["| 可停止实验 | 当前进度 | 建议操作 | 可停止原因 |", "|---|---|---|---|"])
        self.assertEqual(len(stop_lines[2:]), 1)
        for line in stop_lines[2:]:
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            self.assertEqual(len(cells), 4)
            self.assertTrue(all(cells))

    def _check_launch(self, stem, model, output):
        config, semantic, _ = experiment_paths(stem, model)
        wrapper = RUNS / f"{stem}.sh"
        for path in (ROOT / wrapper, ROOT / semantic):
            self.assertTrue(os.access(path, os.X_OK), path)
            subprocess.run(["bash", "-n", str(path)], check=True)
        launch = (ROOT / wrapper).read_text()
        self.assertIn("Date group: 2026_12_22   GPUs needed: 4", launch)
        self.assertIn("promoe_claim_gpus 4", [line.strip() for line in launch.splitlines()])
        self.assertIn(f'exec bash "${{REPO_ROOT}}/{semantic}"', launch)
        script = (ROOT / semantic).read_text()
        self.assertIn(f'CONFIG="{config}"', script.splitlines())
        self.assertIn(f'LOG="${{REPO_ROOT}}/logs/log_{stem}_train_sample_eval.log"', script.splitlines())
        if model == L_MODEL:
            parent = L_PARENT
            self.assertNotIn("CFG1_300K_FID_GATE_LIMIT", script)
            self.assertIn('source "${SCRIPT_DIR}/_L_corr_router_train_sample_eval.sh"', script.splitlines())
            counterpart = PARENT if stem == L_CONTROL else STEM
            details = (
                "ProMoE-TC L", counterpart, "num_steps: 500001", "step_list_for_sample: [300000, 500000]",
                "续训至 500K", "不设 FID 阈值", "恢复时复核",
            )
            if stem == L_CONTROL:
                details += (L_STEM, "第 6 组", "第 7 组")
            else:
                details += ("第 5 组",)
        else:
            parent = PARENT
            self.assertIn('source "${SCRIPT_DIR}/_reference_dropout_train_sample_eval.sh"', script.splitlines())
            details = ("ProMoE-TC B", "30.86", "9.73", "500K")
        details += ("align_lam: 0.0",)

        description = (ROOT / RUNS / f"{stem}-describe.txt").read_text()
        for value in (
            f"Experiment: {stem}", f"model_name: {model}  |  config: {config}",
            f"Parent: {parent}（", "detach_inputs: true" if stem == L_CONTROL else "detach_inputs: false",
            "4 卡", "300K", output, *details,
        ):
            self.assertIn(value, description)


class L500KPipelineTests(unittest.TestCase):
    """Run the shared shell loop in isolation with CPU stubs for every GPU entrypoint."""

    stem = L_STEM

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "test", prefix=".l_500k_")
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        config, self.semantic, self.output = experiment_paths(self.stem, L_MODEL)
        for rel in (
            config, self.semantic, "scripts/corr_router/_L_corr_router_train_sample_eval.sh",
            "scripts/_eval_metric_helpers.sh", "scripts/_resume_checkpoint_step.py",
        ):
            dst = self.repo / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, dst)
        (self.repo / "evaluation").mkdir()
        # Only the YAML parsers and checkpoint selector run Python. All other
        # calls record their arguments and produce synthetic directories/metrics.
        (self.repo / "scripts/_python_env.sh").write_text(r"""
PROMOE_TRAIN_PYTHON=cpu_stub
PROMOE_EVAL_PYTHON=cpu_stub
cpu_stub() {
    case "$1" in
        -c|-|scripts/_resume_checkpoint_step.py)
            CUDA_VISIBLE_DEVICES="" "$TEST_PYTHON" -B "$@" ;;
        train.py)
            [[ "$2" == --config && "${3##*/}" == "${CONFIG##*/}" ]] || return 91
            echo "train $step" >> "$REPO_ROOT/calls"
            cp "$3" "$REPO_ROOT/training_$step.yaml"
            mkdir -p "$OUTPUT_BASE/checkpoints"
            echo checkpoint > "$OUTPUT_BASE/checkpoints/ckpt_step_$step.pth" ;;
        sample.py)
            [[ "$2" == --config && "$3" == "$CONFIG" && "$4" == --step_list_for_sample ]] || return 92
            echo "sample $5" >> "$REPO_ROOT/calls"
            for scale in 1.0 1.5; do
                mkdir -p "$SAMPLE_BASE/step$5/img256_cfg${scale}_seed0_FID50K_bs128_ema_corr_ref_cfg/images"
            done ;;
        run_eval.py)
            [[ "$3" == --count ]] || return 93
            echo "eval ${2#"$SAMPLE_BASE"/} $4" >> "$REPO_ROOT/calls"
            printf 'FID: 20.0\nInception Score: 100.0\n' > "${2}_eval_openai.txt" ;;
        *) return 94 ;;
    esac
}
""")

    def run_pipeline(self, *, resume=False, pin=False, invalid_300k=False):
        env = dict(
            PATH=os.environ["PATH"], TEST_PYTHON=sys.executable, TMPDIR=str(self.repo),
            CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
            GIT_CEILING_DIRECTORIES=str(self.repo.parent), GIT_OPTIONAL_LOCKS="0",
            PROMOE_RESUME=str(int(resume)), PROMOE_PIN_RESUME_CHECKPOINT=str(int(pin)),
        )
        calls = self.repo / "calls"
        calls.write_text("")
        proc = subprocess.run(
            ["bash", self.semantic], cwd=self.repo, env=env, text=True, capture_output=True, timeout=15,
        )
        if invalid_300k:
            self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
            self.assertIn("missing or invalid configured 300K evaluations", proc.stderr)
        else:
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("All done.", proc.stdout)
        self.assertNotIn("300K gate", proc.stdout)
        return calls.read_text().splitlines()

    def checkpoint(self, step):
        path = self.repo / self.output / "checkpoints" / f"ckpt_step_{step}.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"checkpoint")

    @staticmethod
    def evaluation(step):
        return [
            f"sample {step}",
            f"eval step{step}/img256_cfg1.0_seed0_FID50K_bs128_ema_corr_ref_cfg/images 50000",
            f"eval step{step}/img256_cfg1.5_seed0_FID50K_bs128_ema_corr_ref_cfg/images 50000",
        ]

    def check_training(self, step, resume_step=None):
        training = yaml.safe_load((self.repo / f"training_{step}.yaml").read_text())
        expected = load_yaml(self.stem)
        expected["num_steps"] = step + 1
        if resume_step is not None:
            expected["resume_checkpoint_step"] = resume_step
        self.assertEqual(training, expected)

    def check_both_phases(self, resume_step=None):
        # Stub FID 20.0 exceeds the December 19 limit of 14.29. Both arms still continue.
        self.assertEqual(self.run_pipeline(resume=resume_step is not None), [
            "train 300000", *self.evaluation(300000), "train 500000", *self.evaluation(500000),
        ])
        self.check_training(300000, resume_step)
        self.check_training(500000, 300000)

    def test_fresh_and_resume_completed_500k(self):
        self.check_both_phases()
        self.assertEqual(self.run_pipeline(resume=True), [])
        step = self.repo / self.output / "sample/step500000"
        next(step.glob("*_cfg1.5_*/images_eval_openai.txt")).unlink()
        self.assertEqual(self.run_pipeline(resume=True), self.evaluation(500000))

    def test_resume_before_300k_pins_latest_checkpoint(self):
        self.checkpoint(150000)
        self.checkpoint(250000)
        self.check_both_phases(resume_step=250000)

    def test_resume_at_300k_evaluates_before_continuation(self):
        self.checkpoint(300000)
        self.assertEqual(self.run_pipeline(resume=True), [
            *self.evaluation(300000), "train 500000", *self.evaluation(500000),
        ])
        self.check_training(500000, 300000)

    def test_resume_after_300k_rechecks_metrics_and_uses_latest_checkpoint(self):
        self.checkpoint(400000)
        self.assertEqual(self.run_pipeline(resume=True, invalid_300k=True), [])
        step = self.repo / self.output / "sample/step300000"
        for scale in ("1.0", "1.5"):
            folder = step / f"img256_cfg{scale}_seed0_FID50K_bs128_ema_corr_ref_cfg"
            folder.mkdir(parents=True)
            (folder / "images_eval_openai.txt").write_text("FID: 20.0\nInception Score: 100.0\n")
        self.assertEqual(self.run_pipeline(resume=True), ["train 500000", *self.evaluation(500000)])
        self.check_training(500000, 400000)
        # Even a completed 500K checkpoint must not hide invalid 300K metrics.
        next(step.glob("*_cfg1.5_*/images_eval_openai.txt")).write_text("FID: 20.0\nInception Score: nan\n")
        self.assertEqual(self.run_pipeline(resume=True, invalid_300k=True), [])

    def test_pinned_resume_still_finishes_a_single_phase_schedule(self):
        # Keep coverage of the shared helper's one-phase mode using a local fixture.
        config, _, _ = experiment_paths(self.stem, L_MODEL)
        single = dict(load_yaml(self.stem), num_steps=300001, step_list_for_sample=[300000])
        (self.repo / config).write_text(yaml.safe_dump(single))
        self.checkpoint(300000)
        self.assertEqual(self.run_pipeline(resume=True, pin=True), self.evaluation(300000))


class LNoAlign500KPipelineTests(L500KPipelineTests):
    stem = L_CONTROL


if __name__ == "__main__":
    unittest.main()
