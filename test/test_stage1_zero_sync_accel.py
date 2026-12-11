"""CPU unit tests for Stage 1 zero-sync & vectorization training optimizations."""
import ast
import copy
import threading
import unittest
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

import train
from models import models_ProMoE_TC as conference
from models import models_ProMoE_TC_clean_route_dual_teacher as dual_teacher
from models import models_ProMoE_TC_clean_route_projector as align_projector
from models import models_ProMoE_TC_clean_route_token_corrector as token_corrector
from models import models_ProMoE_TC_corr_router as corr_router
from test import test_models_ProMoE_TC_corr_router as h


def _legacy_routing_contrastive_loss(
    cluster_centers,
    token_embeddings,
    cluster_assignments,
    temperature,
    use_top_k=False,
):
    """Exact copy of the original per-cluster loop for parity verification."""
    num_clusters = cluster_centers.size(0)
    device = cluster_centers.device
    cluster_means = []
    valid_clusters = []
    for cluster_id in range(num_clusters):
        if use_top_k:
            mask = (cluster_assignments == cluster_id).any(dim=1)
        else:
            mask = cluster_assignments == cluster_id
        if mask.sum() > 0:
            cluster_mean = token_embeddings[mask].mean(dim=0, keepdim=True)
            cluster_means.append(cluster_mean)
            valid_clusters.append(cluster_id)
    if len(valid_clusters) < 2:
        return torch.tensor(0.0, device=device)
    cluster_means = torch.cat(cluster_means, dim=0)
    valid_centers = cluster_centers[valid_clusters]
    centers_norm = F.normalize(valid_centers, p=2, dim=1)
    means_norm = F.normalize(cluster_means, p=2, dim=1)
    sim_matrix = centers_norm @ means_norm.T
    labels = torch.arange(sim_matrix.size(0), device=device)
    logits = sim_matrix / temperature
    return F.cross_entropy(logits, labels)


def _legacy_update_ema(ema_model, model, decay=0.9999):
    ema_params = dict(ema_model.named_parameters())
    with torch.no_grad():
        for name, param in model.named_parameters():
            ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)
        ema_buffers = dict(ema_model.named_buffers())
        for name, buf in model.named_buffers():
            ema_buffers[name].copy_(buf)


class UpdateEmaAndMseVectorizationTests(unittest.TestCase):
    def test_foreach_update_ema_matches_legacy_loop_and_handles_fallback(self):
        class _MixedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin1 = nn.Linear(8, 6)
                self.lin2 = nn.Linear(6, 4, bias=False)
                self.p64 = nn.Parameter(torch.randn(3, 5, dtype=torch.float64))
                self.pbf16 = nn.Parameter(torch.randn(4, 3, dtype=torch.bfloat16))
                self.empty = nn.Parameter(torch.empty(0, 4))
                self.register_buffer("buf", torch.tensor([1, 2, 3], dtype=torch.int64))

        torch.manual_seed(11)
        model = _MixedModel()
        ema_fast = copy.deepcopy(model)
        ema_ref = copy.deepcopy(model)
        # Perturb model weights and buffer relative to EMA.
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.3)
            model.buf.add_(7)

        exact_bf16 = ema_fast.pbf16.double().lerp(model.pbf16.double(), 0.001).to(torch.bfloat16)
        with mock.patch.object(torch, "_foreach_lerp_", wraps=torch._foreach_lerp_) as spy_lerp:
            train.update_ema(ema_fast, model, decay=0.999)
        self.assertEqual(spy_lerp.call_count, 3)  # fp32, fp64, bf16 buckets

        _legacy_update_ema(ema_ref, model, decay=0.999)
        for (name, p_fast), (_, p_ref) in zip(
            ema_fast.named_parameters(), ema_ref.named_parameters()
        ):
            if p_fast.dtype == torch.bfloat16:
                torch.testing.assert_close(p_fast, exact_bf16, rtol=0, atol=0, msg=name)
            else:
                torch.testing.assert_close(p_fast, p_ref, rtol=1e-6, atol=1e-7, msg=name)
        torch.testing.assert_close(ema_fast.buf, ema_ref.buf, rtol=0, atol=0)

        # Mismatched dtype between EMA and model skips _foreach and hits fallback cleanly.
        model_mm = nn.Linear(4, 2)
        ema_mm_fast = nn.Linear(4, 2).double()
        ema_mm_ref = copy.deepcopy(ema_mm_fast)
        with mock.patch.object(torch, "_foreach_lerp_", wraps=torch._foreach_lerp_) as spy_mm:
            train.update_ema(ema_mm_fast, model_mm, decay=0.99)
        self.assertEqual(spy_mm.call_count, 0)
        _legacy_update_ema(ema_mm_ref, model_mm, decay=0.99)
        for p_fast, p_ref in zip(ema_mm_fast.parameters(), ema_mm_ref.parameters()):
            torch.testing.assert_close(p_fast, p_ref, rtol=0, atol=0)

        # Complex parameters also skip _foreach and fall back accurately.
        class _ComplexModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.z = nn.Parameter(torch.randn(3, 3, dtype=torch.complex64))

        c_model = _ComplexModel()
        c_ema_fast = copy.deepcopy(c_model)
        c_ema_ref = copy.deepcopy(c_model)
        with torch.no_grad():
            c_model.z.add_(torch.randn_like(c_model.z) * 0.2)
        with mock.patch.object(torch, "_foreach_lerp_", wraps=torch._foreach_lerp_) as spy_c:
            train.update_ema(c_ema_fast, c_model, decay=0.95)
        self.assertEqual(spy_c.call_count, 0)
        _legacy_update_ema(c_ema_ref, c_model, decay=0.95)
        torch.testing.assert_close(c_ema_fast.z, c_ema_ref.z, rtol=0, atol=0)

        # Zero-parameter module with buffer only succeeds with 0 _foreach calls.
        class _BufOnly(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("step", torch.tensor(5))

        b_model = _BufOnly()
        b_ema = _BufOnly()
        b_ema.step.zero_()
        with mock.patch.object(torch, "_foreach_lerp_", wraps=torch._foreach_lerp_) as spy_b:
            train.update_ema(b_ema, b_model, decay=0.99)
        self.assertEqual(spy_b.call_count, 0)
        self.assertEqual(int(b_ema.step.item()), 5)

    def test_vectorized_mse_loss_and_train_log_step_gating(self):
        torch.manual_seed(19)
        pred = torch.randn(16, 4, 1, 8, 8, requires_grad=True)
        target = torch.randn(16, 4, 1, 8, 8)
        pred_ref = pred.detach().clone().requires_grad_(True)

        fast = train._compute_flow_mse_loss(pred, target)
        legacy = (pred_ref - target) ** 2
        legacy = torch.stack([u.mean() for u in legacy])
        legacy = sum(legacy) / len(legacy)

        self.assertTrue(fast.requires_grad)
        torch.testing.assert_close(fast, legacy, rtol=1e-6, atol=1e-6)
        fast.backward()
        legacy.backward()
        torch.testing.assert_close(pred.grad, pred_ref.grad, rtol=1e-6, atol=1e-6)

        # AST-verify train.worker wires mse_loss directly from _compute_flow_mse_loss
        # without detaching and gates diagnostics/TB writes under `if log_step:`.
        with open(train.__file__, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        worker_fn = next(
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "worker"
        )
        mse_assigns = [
            node
            for node in ast.walk(worker_fn)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "mse_loss" for t in node.targets)
        ]
        self.assertEqual(len(mse_assigns), 1)
        self.assertIsInstance(mse_assigns[0].value, ast.Call)
        self.assertIsInstance(mse_assigns[0].value.func, ast.Name)
        self.assertEqual(mse_assigns[0].value.func.id, "_compute_flow_mse_loss")

        gated_calls = {"_collect_training_route_stats", "write_loss_dict_to_tensorboard"}
        found_gated = set()

        def _visit(node, under_log_step=False):
            if isinstance(node, ast.If):
                is_log_guard = isinstance(node.test, ast.Name) and node.test.id == "log_step"
                for stmt in node.body:
                    _visit(stmt, under_log_step or is_log_guard)
                for stmt in node.orelse:
                    _visit(stmt, under_log_step)
                return
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in gated_calls:
                self.assertTrue(under_log_step, f"{node.func.id} must be gated by `if log_step:`")
                found_gated.add(node.func.id)
            for child in ast.iter_child_nodes(node):
                _visit(child, under_log_step)

        _visit(worker_fn)
        self.assertEqual(found_gated, gated_calls)

        acc = None
        for v in (0.4, 0.8):
            acc = train.accumulate_loss_dict(acc, {"mse_loss": torch.tensor(v), "total_loss": torch.tensor(v)})
        reduced = train.average_loss_dict(acc, 2)
        self.assertAlmostEqual(float(reduced["mse_loss"].item()), 0.6, places=6)
        self.assertIn("mse_loss: 0.6000", train.format_loss_log(0, 10, reduced))


class VectorizedRoutingContrastiveLossTests(unittest.TestCase):
    def _build_block(self, num_experts=12, hidden_size=16, temperature=0.07, dtype=torch.float32):
        block = conference.SparseMoeBlock(
            num_routed_experts=num_experts,
            hidden_size=hidden_size,
            moe_intermediate_size=hidden_size,
            shared_expert_intermediate_size=hidden_size,
            top_k=1,
            use_shared_expert=False,
            use_uncond_expert=True,
            router_weight_mode="identity",
            routing_contrastive_lam=1.0,
            routing_contrastive_temperature=temperature,
        ).to(dtype=dtype)
        return block

    def test_exact_forward_and_backward_parity_across_cases_and_dtypes(self):
        scenarios = [
            ("all_active_top1", False, torch.tensor([0, 1, 2, 3, 4, 5, 0, 2, 4, 1, 3, 5])),
            ("partial_active_top1", False, torch.tensor([0, 0, 3, 3, 5, 5, 0, 3])),
            ("two_active_top1", False, torch.tensor([1, 4, 1, 4, 4])),
            ("one_active_top1", False, torch.tensor([2, 2, 2, 2])),
            ("empty_tokens_top1", False, torch.empty(0, dtype=torch.long)),
            ("out_of_range_mixed_top1", False, torch.tensor([-1, 0, 6, 3, 0, 3, 99])),
            ("all_out_of_range_top1", False, torch.tensor([-1, 6, 7])),
            ("topk_with_duplicates", True, torch.tensor([[0, 0], [1, 3], [3, 1], [5, 2], [2, 2]])),
            ("topk_single_token_two_experts", True, torch.tensor([[0, 1]])),
            ("topk_one_active", True, torch.tensor([[4, 4], [4, 4]])),
            ("topk_empty", True, torch.empty((0, 2), dtype=torch.long)),
        ]
        for dtype, rtol, atol in (
            (torch.float64, 1e-12, 1e-12),
            (torch.float32, 1e-5, 5e-6),
        ):
            for name, use_top_k, assignments in scenarios:
                with self.subTest(dtype=dtype, scenario=name):
                    torch.manual_seed(42)
                    block = self._build_block(num_experts=6, hidden_size=12, dtype=dtype)
                    n_tok = assignments.shape[0]
                    tok_fast = torch.randn(n_tok, 12, dtype=dtype, requires_grad=True)
                    tok_ref = tok_fast.detach().clone().requires_grad_(True)
                    centers_ref = block.cluster_centers.detach().clone().requires_grad_(True)

                    loss_fast = block.compute_routing_contrastive_loss(
                        tok_fast, assignments, use_top_k=use_top_k
                    )
                    loss_ref = _legacy_routing_contrastive_loss(
                        centers_ref,
                        tok_ref,
                        assignments,
                        block.routing_contrastive_temperature,
                        use_top_k=use_top_k,
                    )
                    self.assertTrue(torch.isfinite(loss_fast))
                    self.assertEqual(loss_fast.dtype, loss_ref.dtype)
                    self.assertEqual(loss_fast.requires_grad, loss_ref.requires_grad)
                    torch.testing.assert_close(loss_fast, loss_ref, rtol=rtol, atol=atol)

                    if loss_fast.requires_grad:
                        loss_fast.backward()
                    if loss_ref.requires_grad:
                        loss_ref.backward()

                    if centers_ref.grad is None:
                        self.assertIsNone(block.cluster_centers.grad)
                    else:
                        self.assertIsNotNone(block.cluster_centers.grad)
                        self.assertTrue(torch.isfinite(block.cluster_centers.grad).all())
                        torch.testing.assert_close(
                            block.cluster_centers.grad, centers_ref.grad, rtol=rtol, atol=atol
                        )
                    if tok_ref.grad is None:
                        self.assertIsNone(tok_fast.grad)
                    else:
                        self.assertIsNotNone(tok_fast.grad)
                        self.assertTrue(torch.isfinite(tok_fast.grad).all())
                        torch.testing.assert_close(tok_fast.grad, tok_ref.grad, rtol=rtol, atol=atol)

    def test_bf16_autocast_and_pure_bf16_forward_backward_parity(self):
        torch.manual_seed(7)
        for assignments in (
            torch.tensor([0, 1, 2, 3, 0, 2, 3, 1]),
            torch.tensor([2, 2, 2, 2]),
            torch.empty(0, dtype=torch.long),
        ):
            with self.subTest(mode="bf16_autocast", n=int(assignments.shape[0])):
                block = self._build_block(num_experts=6, hidden_size=12, dtype=torch.float32)
                tok_fast = torch.randn(assignments.shape[0], 12, dtype=torch.bfloat16, requires_grad=True)
                tok_ref = tok_fast.detach().clone().requires_grad_(True)
                centers_ref = block.cluster_centers.detach().clone().requires_grad_(True)

                with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
                    loss_fast = block.compute_routing_contrastive_loss(tok_fast, assignments)
                    loss_ref = _legacy_routing_contrastive_loss(
                        centers_ref, tok_ref, assignments, block.routing_contrastive_temperature
                    )
                self.assertTrue(torch.isfinite(loss_fast))
                self.assertEqual(loss_fast.dtype, loss_ref.dtype)
                self.assertEqual(loss_fast.requires_grad, loss_ref.requires_grad)
                torch.testing.assert_close(loss_fast.float(), loss_ref.float(), rtol=2e-2, atol=2e-2)
                if loss_fast.requires_grad:
                    loss_fast.backward()
                if loss_ref.requires_grad:
                    loss_ref.backward()
                if centers_ref.grad is None:
                    self.assertIsNone(block.cluster_centers.grad)
                else:
                    self.assertIsNotNone(block.cluster_centers.grad)
                    self.assertTrue(torch.isfinite(block.cluster_centers.grad).all())
                    torch.testing.assert_close(
                        block.cluster_centers.grad.float(), centers_ref.grad.float(), rtol=5e-2, atol=5e-2
                    )
                if tok_ref.grad is None:
                    self.assertIsNone(tok_fast.grad)
                else:
                    self.assertIsNotNone(tok_fast.grad)
                    self.assertTrue(torch.isfinite(tok_fast.grad).all())
                    torch.testing.assert_close(
                        tok_fast.grad.float(), tok_ref.grad.float(), rtol=5e-2, atol=5e-2
                    )

        # Pure BF16 without autocast: 3-cluster bit-exactness + empty default-dtype FP32 zero.
        torch.manual_seed(13)
        block_bf16 = self._build_block(num_experts=3, hidden_size=4, dtype=torch.bfloat16)
        assignments = torch.tensor([0, 0, 1, 1, 2, 2])
        tok_bf16 = torch.randn(6, 4, dtype=torch.bfloat16, requires_grad=True)
        tok_bf16_ref = tok_bf16.detach().clone().requires_grad_(True)
        centers_bf16_ref = block_bf16.cluster_centers.detach().clone().requires_grad_(True)
        loss_bf16 = block_bf16.compute_routing_contrastive_loss(tok_bf16, assignments)
        loss_bf16_ref = _legacy_routing_contrastive_loss(
            centers_bf16_ref, tok_bf16_ref, assignments, block_bf16.routing_contrastive_temperature
        )
        self.assertEqual(loss_bf16.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(loss_bf16, loss_bf16_ref))
        loss_bf16.backward()
        loss_bf16_ref.backward()
        torch.testing.assert_close(
            block_bf16.cluster_centers.grad.float(), centers_bf16_ref.grad.float(), rtol=5e-2, atol=5e-2
        )

        # Empty BF16 input returns detached default-dtype (float32) zero matching HEAD.
        empty_loss = block_bf16.compute_routing_contrastive_loss(
            torch.empty(0, 4, dtype=torch.bfloat16), torch.empty(0, dtype=torch.long)
        )
        self.assertEqual(empty_loss.dtype, torch.get_default_dtype())
        self.assertFalse(empty_loss.requires_grad)

    def test_fp16_unassigned_zero_prototype_and_single_cluster_zero_mean_are_finite(self):
        """FP16 unassigned zero prototypes and zero-sync single-cluster zero means must never produce NaN."""
        block = self._build_block(num_experts=3, hidden_size=2, dtype=torch.float16)
        with torch.no_grad():
            block.cluster_centers.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float16))
        tok = torch.tensor([[1.0, 0.4], [0.2, 1.0]], dtype=torch.float16, requires_grad=True)
        tok_ref = tok.detach().clone().requires_grad_(True)
        centers_ref = block.cluster_centers.detach().clone().requires_grad_(True)
        assign = torch.tensor([0, 1])

        loss = block.compute_routing_contrastive_loss(tok, assign)
        loss_ref = _legacy_routing_contrastive_loss(centers_ref, tok_ref, assign, block.routing_contrastive_temperature)
        self.assertTrue(torch.equal(loss, loss_ref))
        loss.backward()
        loss_ref.backward()
        self.assertTrue(torch.isfinite(tok.grad).all())
        self.assertTrue(torch.isfinite(block.cluster_centers.grad).all())
        self.assertTrue(torch.equal(block.cluster_centers.grad[2], torch.zeros(2, dtype=torch.float16)))
        torch.testing.assert_close(tok.grad, tok_ref.grad, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(block.cluster_centers.grad, centers_ref.grad, rtol=1e-3, atol=1e-3)

        # Zero-sync single-cluster zero mean in BOTH pure FP16 and FP16 autocast.
        for use_autocast in (False, True):
            with self.subTest(use_autocast=use_autocast):
                b = self._build_block(
                    num_experts=2,
                    hidden_size=2,
                    dtype=torch.float32 if use_autocast else torch.float16,
                )
                with torch.no_grad():
                    b.cluster_centers.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=b.cluster_centers.dtype))
                b._zero_sync_contrastive = True
                t_zero_mean = torch.tensor([[1.0, 0.4], [-1.0, -0.4]], dtype=torch.float16, requires_grad=True)
                t_ref = t_zero_mean.detach().clone().requires_grad_(True)
                with torch.autocast(device_type="cpu", dtype=torch.float16, enabled=use_autocast):
                    l_con = b.compute_routing_contrastive_loss(t_zero_mean, torch.tensor([0, 0]))
                    total = l_con + t_zero_mean.square().mean()
                    ref_total = t_ref.square().mean()
                self.assertEqual(float(l_con.item()), 0.0)
                total.backward()
                ref_total.backward()
                self.assertTrue(torch.isfinite(t_zero_mean.grad).all())
                self.assertTrue(torch.isfinite(b.cluster_centers.grad).all())
                self.assertTrue(torch.all(b.cluster_centers.grad == 0))
                torch.testing.assert_close(t_zero_mean.grad, t_ref.grad, rtol=0, atol=0)

    def test_single_cluster_and_all_uncond_leave_cluster_centers_grad_none_for_adamw(self):
        """All-1000 and standalone single-cluster steps must leave cluster_centers.grad as None."""
        torch.manual_seed(55)
        block = self._build_block(num_experts=4, hidden_size=8, dtype=torch.float32).train()
        opt = torch.optim.AdamW(block.parameters(), lr=1e-2, weight_decay=0.0)

        # Step 1: conditional batch builds non-zero AdamW momentum on cluster_centers.
        x = torch.randn(2, 4, 8)
        out1, loss1 = block(x, torch.tensor([0, 1]))
        (out1.square().mean() + loss1).backward()
        self.assertIsNotNone(block.cluster_centers.grad)
        opt.step()
        opt.zero_grad(set_to_none=True)

        # Step 2a: all-uncond full block step leaves cluster_centers.grad == None -> zero AdamW drift.
        before = block.cluster_centers.detach().clone()
        out2, loss2 = block(x, torch.tensor([1000, 1000]))
        (out2.square().mean() + loss2).backward()
        self.assertIsNone(block.cluster_centers.grad)
        opt.step()
        self.assertTrue(torch.equal(block.cluster_centers.detach(), before))

        # Step 2b: standalone single-cluster contrastive call also leaves grad == None -> zero AdamW drift.
        tok = torch.randn(4, 8)
        loss_one = block.compute_routing_contrastive_loss(tok, torch.tensor([0, 0, 0, 0]))
        self.assertFalse(loss_one.requires_grad)
        self.assertIsNone(block.cluster_centers.grad)
        opt.step()
        self.assertTrue(torch.equal(block.cluster_centers.detach(), before))

        # Step 2c: inside DiT.forward (_zero_sync_contrastive=True), single-cluster routing stays
        # zero-sync and matches legacy FM+contrastive gradients identically because compute_router
        # already differentiates cluster_centers whenever conditional tokens exist.
        model = h.perturb(h.build_conference()).train()
        with torch.no_grad():
            for blk in model.blocks:
                if blk.use_moe:
                    blk.mlp.cluster_centers.zero_()
                    blk.mlp.cluster_centers[0, 0] = 1.0
        x_dit, t_dit, _, _, _ = h.batch()
        out_dit = model(x_dit, t_dit, torch.zeros(x_dit.shape[0], dtype=torch.long))
        out_dit.float().square().mean().backward()
        for blk in model.blocks:
            if blk.use_moe:
                self.assertFalse(blk.mlp._zero_sync_contrastive)
                self.assertIsNotNone(blk.mlp.cluster_centers.grad)
                self.assertTrue(torch.isfinite(blk.mlp.cluster_centers.grad).all())


class RecordDiagnosticsGatingAndZeroBincountTests(unittest.TestCase):
    def _run_step(self, model, kind, *, record_diagnostics, bf16=False, labels=None):
        x, timestep, z, noise, sigma = h.batch()
        y = h.LABELS.clone() if labels is None else labels.clone()
        model.train()
        model.zero_grad(set_to_none=True)
        torch.manual_seed(h.DROPOUT_SEED)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=bf16):
            if kind == "clean":
                out = model(
                    x, timestep, y,
                    clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                    record_diagnostics=record_diagnostics,
                )
            elif kind == "corr":
                gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
                out = model(
                    x, timestep, y,
                    corr_router_sigma=sigma, corr_router_generator=gen,
                    record_diagnostics=record_diagnostics,
                )
            elif kind == "clean_corr":
                gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
                out = model(
                    x, timestep, y,
                    clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                    corr_router_sigma=sigma, corr_router_generator=gen,
                    record_diagnostics=record_diagnostics,
                )
            elif kind == "dual_teacher":
                gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
                out = model(
                    x, timestep, y,
                    clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                    corr_router_generator=gen,
                    record_diagnostics=record_diagnostics,
                )
            else:
                raise ValueError(kind)
            loss = out.float().square().mean()
        loss.backward()
        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
        return out.detach().clone(), grads, torch.get_rng_state().clone()

    def test_record_diagnostics_false_is_bit_identical_and_clears_stale_stats(self):
        def _build_dual():
            return dual_teacher.DiT(
                **h.MODEL_KWARGS,
                MoE_config=h.moe_config(),
                clean_route_config={
                    "contrastive_source": "student",
                    "teacher_sigma_ratio": 0.0,
                    "align_lam": 2.5e-4,
                    "estimated_align_lam": 2.5e-4,
                    "align_temperature": 0.07,
                },
                reference_config={"skip_intervals": [1, 4, 10]},
            )

        def _build_token_corr():
            return token_corrector.DiT(
                **h.MODEL_KWARGS,
                MoE_config=h.moe_config(),
                clean_route_config={
                    "contrastive_source": "student",
                    "teacher_sigma_ratio": 0.0,
                    "align_lam": 5e-4,
                    "align_temperature": 0.07,
                },
                token_corrector_config={"hidden_dim": 16},
            )

        def _build_projector():
            return align_projector.DiT(
                **h.MODEL_KWARGS,
                MoE_config=h.moe_config(),
                clean_route_config={
                    "contrastive_source": "student",
                    "teacher_sigma_ratio": 0.0,
                    "align_lam": 5e-4,
                    "align_temperature": 0.07,
                },
                alignment_projector_config={"hidden_dim": 16},
            )

        cases = [
            ("clean", lambda: h.perturb(h.build_clean_route(align_lam=5e-4)), False),
            ("corr", lambda: h.perturb_correctors(h.perturb(h.build_corr(no_reference_prob=0.5))), False),
            (
                "clean_corr",
                lambda: h.perturb_correctors(
                    h.perturb(
                        h.build_clean_corr(
                            align_lam=5e-4,
                            align_detach_base=True,
                            teacher_input="clean",
                            corr_overrides={"no_reference_prob": 1.0, "reference_dropout_mode": "null_class"},
                        )
                    )
                ),
                True,
            ),
            (
                "clean_corr",
                lambda: h.perturb_correctors(
                    h.perturb(
                        h.build_clean_corr(
                            align_lam=5e-4,
                            align_detach_base=True,
                            teacher_input="estimated",
                            corr_overrides={
                                "no_reference_prob": 0.25,
                                "reference_dropout_mode": "null_class",
                                "use_reference_dwconv": True,
                                "use_token_input": True,
                                "gate_score_source": "base",
                            },
                        )
                    )
                ),
                False,
            ),
            ("dual_teacher", lambda: h.perturb(_build_dual()), False),
            ("clean", lambda: h.perturb(_build_token_corr()), False),
            ("clean", lambda: h.perturb(_build_projector()), False),
        ]

        all_uncond = torch.full_like(h.LABELS, corr_router.UNCOND_LABEL)
        for idx, (kind, builder, bf16) in enumerate(cases):
            for label_tag, labels in (("mixed", h.LABELS), ("all_uncond", all_uncond)):
                with self.subTest(case=idx, kind=kind, bf16=bf16, labels=label_tag):
                    m_on = builder()
                    m_off = copy.deepcopy(m_on)
                    # Pre-populate stale stats on m_off to verify record_diagnostics=False clears them.
                    self._run_step(m_off, kind, record_diagnostics=True, bf16=bf16, labels=labels)

                    out_on, grads_on, rng_on = self._run_step(
                        m_on, kind, record_diagnostics=True, bf16=bf16, labels=labels
                    )
                    out_off, grads_off, rng_off = self._run_step(
                        m_off, kind, record_diagnostics=False, bf16=bf16, labels=labels
                    )

                    self.assertTrue(torch.equal(out_on, out_off))
                    self.assertTrue(torch.equal(rng_on, rng_off))
                    self.assertEqual(set(grads_on), set(grads_off))
                    for pname in grads_on:
                        self.assertTrue(torch.equal(grads_on[pname], grads_off[pname]), pname)

                    if getattr(m_off, "is_clean_route_model", False):
                        for block in m_off.moe_blocks():
                            self.assertIsNone(block.last_student_load)
                            self.assertIsNone(block.last_sigma_bins)
                        with self.assertRaises(RuntimeError):
                            train._collect_clean_route_stats(m_off)
                    if getattr(m_off, "is_corr_router_model", False):
                        self.assertIsNone(m_off.last_corr_reference)
                        self.assertIsNone(m_off.last_corr_null_ref_count)
                        for block in m_off.moe_blocks():
                            self.assertIsNone(block.last_corr_bins)
                            self.assertIsNone(block.last_corr_extrema)
                        with self.assertRaises(RuntimeError):
                            train._collect_corr_router_stats(m_off)

                    # Subsequent record_diagnostics=True step restores full diagnostics cleanly.
                    self._run_step(m_off, kind, record_diagnostics=True, bf16=bf16, labels=labels)
                    if getattr(m_off, "is_clean_route_model", False):
                        self.assertTrue(train._collect_clean_route_stats(m_off))
                    if getattr(m_off, "is_corr_router_model", False):
                        self.assertTrue(train._collect_corr_router_stats(m_off))

    def test_invalid_record_diagnostics_rejected(self):
        x, timestep, z, noise, sigma = h.batch()
        gen = torch.Generator().manual_seed(1)
        clean_m = h.build_clean_route(align_lam=5e-4).train()
        corr_m = h.build_corr().train()
        combo_m = h.build_clean_corr(align_lam=5e-4).train()
        for bad in (1, 0, None, "true"):
            with self.assertRaisesRegex(ValueError, "record_diagnostics"):
                clean_m(
                    x, timestep, h.LABELS,
                    clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                    record_diagnostics=bad,
                )
            with self.assertRaisesRegex(ValueError, "record_diagnostics"):
                corr_m(
                    x, timestep, h.LABELS,
                    corr_router_sigma=sigma, corr_router_generator=gen,
                    record_diagnostics=bad,
                )
            with self.assertRaisesRegex(ValueError, "record_diagnostics"):
                combo_m(
                    x, timestep, h.LABELS,
                    clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                    corr_router_sigma=sigma, corr_router_generator=gen,
                    record_diagnostics=bad,
                )

    def test_clean_route_load_matches_bincount_without_calling_bincount(self):
        model = h.build_clean_route(align_lam=5e-4)
        block = model.moe_blocks()[0]
        for top1 in (
            torch.tensor([0, 2, 2, 3, 0, 2], dtype=torch.long),
            torch.empty(0, dtype=torch.long),
        ):
            expected = torch.bincount(top1, minlength=block.num_routed_experts).float()
            with mock.patch.object(torch, "bincount", side_effect=AssertionError("bincount must not be called")):
                actual = block._load(top1)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class LabelPartitionAndSkipContrastiveTests(unittest.TestCase):
    def test_partition_built_once_per_run_and_contrastive_skipped_on_auxiliary_passes(self):
        x, timestep, z, noise, sigma = h.batch()
        for teacher_input, expected_runs in (("clean", 3), ("estimated", 4)):
            with self.subTest(teacher_input=teacher_input):
                model = h.perturb_correctors(
                    h.perturb(
                        h.build_clean_corr(
                            align_lam=5e-4,
                            align_detach_base=True,
                            teacher_input=teacher_input,
                            corr_overrides={"no_reference_prob": 0.5, "reference_dropout_mode": "null_class"},
                        )
                    )
                ).train()
                blocks = model.moe_blocks()
                self.assertEqual(len(blocks), 2)
                contrastive_calls = {id(b): 0 for b in blocks}
                for b in blocks:
                    orig = b.compute_routing_contrastive_loss

                    def _wrap(tok, assign, use_top_k=False, _b=b, _orig=orig):
                        contrastive_calls[id(_b)] += 1
                        return _orig(tok, assign, use_top_k=use_top_k)

                    b.compute_routing_contrastive_loss = _wrap

                gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
                torch.manual_seed(h.DROPOUT_SEED)
                try:
                    with mock.patch.object(
                        model,
                        "_run",
                        wraps=model._run,
                    ) as spy_run, mock.patch.object(
                        corr_router,
                        "build_label_partition",
                        wraps=conference.build_label_partition,
                    ) as spy_corr_part, mock.patch.object(
                        conference,
                        "build_label_partition",
                        wraps=conference.build_label_partition,
                    ) as spy_conf_part:
                        model(
                            x, timestep, h.LABELS.clone(),
                            clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                            corr_router_sigma=sigma, corr_router_generator=gen,
                            record_diagnostics=False,
                        )
                finally:
                    for b in blocks:
                        del b.compute_routing_contrastive_loss

                # Stage 1.5 prebuilds every pass's LabelPartition from a single packed D2H
                # plan at DiT.forward entry: all expected_runs passes execute with 0 fallback
                # build_label_partition calls inside _run or MoE blocks.
                self.assertEqual(spy_run.call_count, expected_runs)
                self.assertEqual(spy_corr_part.call_count, 0)
                self.assertEqual(spy_conf_part.call_count, 0)
                # Contrastive loss ran ONLY on the 1 student pass per block (skipped on reference & teacher).
                for b in blocks:
                    self.assertEqual(contrastive_calls[id(b)], 1)
                    self.assertIsNone(b._label_partition)
                    self.assertFalse(b._skip_contrastive_loss)

    def test_exception_mid_forward_clears_partition_and_skip_flag(self):
        model = h.perturb_correctors(h.perturb(h.build_corr())).train()
        x, timestep, _, _, sigma = h.batch()
        gen = torch.Generator().manual_seed(h.GENERATOR_SEED)

        def _boom(*args, **kwargs):
            raise RuntimeError("injected block failure")

        with mock.patch.object(model.blocks[1], "forward", side_effect=_boom):
            with self.assertRaisesRegex(RuntimeError, "injected block failure"):
                model(
                    x, timestep, h.LABELS.clone(),
                    corr_router_sigma=sigma, corr_router_generator=gen,
                )
        for b in model.moe_blocks():
            self.assertIsNone(b._label_partition)
            self.assertFalse(b._skip_contrastive_loss)
            self.assertIsNone(b._corr_context)

    def test_base_dit_shares_single_partition_and_router_matches_legacy_modes(self):
        model = h.perturb(h.build_conference()).train()
        x, timestep, _, _, _ = h.batch()
        with mock.patch.object(
            conference,
            "build_label_partition",
            wraps=conference.build_label_partition,
        ) as spy_part:
            model(x, timestep, h.LABELS.clone())
        self.assertEqual(spy_part.call_count, 1)
        for block in model.blocks:
            if block.use_moe:
                self.assertIsNone(block.mlp._label_partition)

        # Verify router weights & indices across all_cond, mixed, all_uncond, and all weight modes.
        torch.manual_seed(123)
        hidden = torch.randn(4, 6, 16)
        for mode in ("identity", "softmax", "sigmoid"):
            for use_uncond in (True, False):
                block = conference.SparseMoeBlock(
                    num_routed_experts=4,
                    hidden_size=16,
                    moe_intermediate_size=16,
                    shared_expert_intermediate_size=16,
                    top_k=1,
                    use_shared_expert=False,
                    use_uncond_expert=use_uncond,
                    router_weight_mode=mode,
                    routing_contrastive_lam=0.0,
                )
                for labels in (
                    torch.tensor([1, 2, 3, 4]),
                    torch.tensor([1, 1000, 3, 1000]),
                    torch.tensor([1000, 1000, 1000, 1000]),
                ):
                    with self.subTest(mode=mode, use_uncond=use_uncond, labels=labels.tolist()):
                        w, idx, aux = block.compute_router(hidden, labels)
                        self.assertIsNone(aux)
                        flat_in = hidden.reshape(-1, 16)
                        flat_lbl = labels.view(4, 1).expand(-1, 6).reshape(-1)
                        exp_w = torch.zeros(24, 1)
                        exp_i = torch.zeros(24, 1, dtype=torch.long)
                        if use_uncond:
                            uncond = flat_lbl == 1000
                            cond = ~uncond
                            if uncond.any():
                                exp_w[uncond, 0] = 1.0
                                exp_i[uncond] = block.num_experts - 1
                        else:
                            cond = torch.ones_like(flat_lbl, dtype=torch.bool)
                        if cond.any():
                            cs = F.normalize(flat_in[cond], p=2, dim=1) @ F.normalize(block.cluster_centers, p=2, dim=1).T
                            cw = F.softmax(cs, dim=1) if mode == "softmax" else (torch.sigmoid(cs) if mode == "sigmoid" else cs)
                            ts, ti = torch.topk(cw, k=1, dim=1)
                            exp_w[cond] = ts.to(exp_w.dtype)
                            exp_i[cond] = ti
                        self.assertTrue(torch.equal(w, exp_w.view(4, 6, 1)))
                        self.assertTrue(torch.equal(idx, exp_i.view(4, 6, 1)))

    def test_corr_router_corrector_batch_limit_all_prefix_cases(self):
        model = h.perturb_correctors(h.perturb(h.build_clean_corr(align_lam=5e-4))).eval()
        block = model.moe_blocks()[0]
        torch.manual_seed(99)
        hidden = torch.randn(5, h.SEQ_LEN, block.hidden_size)
        x = torch.randn(3, 4, 1, 8, 8)
        timestep = torch.tensor([100.0, 200.0, 300.0])
        c = torch.randn(3, block.hidden_size)
        ref = model._no_reference(x)
        context = model._corr_context(ref, c, timestep)
        context["corrector_batch_limit"] = 3

        for labels in (
            torch.tensor([1000, 1000, 1000, 5, 6]),  # 0 cond in prefix (null_class 1.0 case)
            torch.tensor([1, 1000, 2, 5, 6]),        # partial cond in prefix
            torch.tensor([1, 2, 3, 5, 6]),           # all prefix cond + suffix cond
            torch.tensor([1, 2, 3, 1000, 1000]),     # all prefix cond + all uncond suffix
        ):
            with self.subTest(labels=labels.tolist()):
                block.set_corr_context(context, record=False)
                try:
                    with torch.no_grad():
                        w, idx, _ = block.compute_router(hidden, labels)
                finally:
                    block.set_corr_context(None)
                # Verify against legacy token-indexed reference formula.
                flat_in = hidden.reshape(-1, block.hidden_size)
                flat_lbl = labels.view(5, 1).expand(-1, h.SEQ_LEN).reshape(-1)
                cond = flat_lbl != corr_router.UNCOND_LABEL
                cond_pos = torch.where(cond)[0]
                cos_sim = F.normalize(flat_in[cond_pos], p=2, dim=1) @ F.normalize(block.cluster_centers, p=2, dim=1).T
                sel = cond_pos < (3 * h.SEQ_LEN)
                scores = cos_sim.clone()
                if sel.any():
                    sel_pos = cond_pos[sel]
                    sample_idx = torch.div(sel_pos, h.SEQ_LEN, rounding_mode="floor")
                    ref_emb = context["reference_embed"].reshape(-1, block.hidden_size)[sel_pos]
                    sh = block.corrector.sample_hidden(context["condition"], context["reference_sigma_embed"])
                    legacy_delta = block.corrector(ref_emb, cos_sim[sel].detach(), sh[sample_idx])
                    scores[sel] = cos_sim[sel] + legacy_delta.to(cos_sim.dtype)
                ts, ti = torch.topk(scores, k=1, dim=1)
                exp_w = torch.zeros(5 * h.SEQ_LEN, 1)
                exp_i = torch.zeros(5 * h.SEQ_LEN, 1, dtype=torch.long)
                exp_w[~cond, 0] = 1.0
                exp_i[~cond] = block.num_experts - 1
                exp_w[cond_pos] = ts.to(exp_w.dtype)
                exp_i[cond_pos] = ti
                self.assertTrue(torch.equal(w, exp_w.view(5, h.SEQ_LEN, 1)))
                self.assertTrue(torch.equal(idx, exp_i.view(5, h.SEQ_LEN, 1)))

    def test_bf16_corrector_sample_hidden_backward_matches_fp32_truth(self):
        """Expanded sample_hidden backward stays within <1% of exact FP32 under BF16 autocast."""
        model_fp32 = h.build_corr()
        block_fp32 = model_fp32.moe_blocks()[0]
        with torch.no_grad():
            for p in block_fp32.corrector.parameters():
                p.zero_()
            block_fp32.corrector.condition_proj.weight.fill_(1.0)
            block_fp32.corrector.reference_sigma_proj.weight.fill_(1.0)
            block_fp32.corrector.out.weight[0, 0] = 0.1
        block_bf16 = copy.deepcopy(block_fp32)

        seq_len = 256
        cos_sim = torch.zeros(seq_len, block_fp32.num_routed_experts)
        cond_idx = torch.tensor([0], dtype=torch.long)
        ctx = {
            "reference_embed": torch.zeros(1, seq_len, block_fp32.hidden_size),
            "condition": torch.ones(1, block_fp32.hidden_size),
            "reference_sigma_embed": torch.ones(1, block_fp32.hidden_size),
        }

        d_fp32 = block_fp32._correction_for_images(cos_sim, cond_idx, seq_len, ctx, all_cond=True)
        d_fp32[:, 0].sum().backward()
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            d_bf16 = block_bf16._correction_for_images(cos_sim, cond_idx, seq_len, ctx, all_cond=True)
            d_bf16[:, 0].sum().backward()

        torch.testing.assert_close(
            block_bf16.corrector.condition_proj.weight.grad,
            block_fp32.corrector.condition_proj.weight.grad,
            rtol=1e-2,
            atol=1e-2,
        )
        torch.testing.assert_close(
            block_bf16.corrector.reference_sigma_proj.weight.grad,
            block_fp32.corrector.reference_sigma_proj.weight.grad,
            rtol=1e-2,
            atol=1e-2,
        )

    def test_all_cond_expert_indices_inplace_mutation_is_autograd_safe(self):
        """Mutating returned expert_indices in-place must never corrupt TopkBackward0."""
        torch.manual_seed(71)
        hidden = torch.randn(2, h.SEQ_LEN, h.MODEL_KWARGS["hidden_size"], requires_grad=True)
        labels = torch.tensor([1, 2])

        # Conference SparseMoeBlock
        conf_model = h.perturb(h.build_conference()).train()
        conf_block = [b.mlp for b in conf_model.blocks if b.use_moe][0]
        w_c, idx_c, _ = conf_block.compute_router(hidden, labels)
        idx_c.zero_()
        w_c.sum().backward()

        # CorrRouter SparseMoeBlock
        corr_model = h.perturb_correctors(h.perturb(h.build_corr())).train()
        corr_block = corr_model.moe_blocks()[0]
        hidden2 = hidden.detach().clone().requires_grad_(True)
        x = torch.randn(2, 4, 1, 8, 8)
        c = torch.randn(2, corr_block.hidden_size)
        context = corr_model._corr_context(corr_model._no_reference(x), c, torch.tensor([100.0, 200.0]))
        corr_block.set_corr_context(context, record=False)
        try:
            w_r, idx_r, _ = corr_block.compute_router(hidden2, labels)
            idx_r.zero_()
            w_r.sum().backward()
        finally:
            corr_block.set_corr_context(None)

    def test_default_dtype_float64_respected_by_router_weights(self):
        """router_weights must follow torch.get_default_dtype() just like torch.zeros."""
        prev_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            conf_block = conference.SparseMoeBlock(
                num_routed_experts=4,
                hidden_size=8,
                moe_intermediate_size=8,
                shared_expert_intermediate_size=8,
                top_k=1,
                use_shared_expert=False,
                use_uncond_expert=True,
                router_weight_mode="identity",
                routing_contrastive_lam=0.0,
            )
            hidden = torch.randn(2, 3, 8, dtype=torch.float64)
            for lbl in (
                torch.tensor([1, 2]),
                torch.tensor([1, 1000]),
                torch.tensor([1000, 1000]),
            ):
                w, _, _ = conf_block.compute_router(hidden, lbl)
                self.assertEqual(w.dtype, torch.float64)

            corr_m = h.build_corr().double()
            corr_block = corr_m.moe_blocks()[0]
            h2 = torch.randn(2, h.SEQ_LEN, corr_block.hidden_size, dtype=torch.float64)
            ctx2 = {
                "reference_embed": torch.randn(2, h.SEQ_LEN, corr_block.hidden_size, dtype=torch.float64),
                "condition": torch.randn(2, corr_block.hidden_size, dtype=torch.float64),
                "reference_sigma_embed": torch.randn(2, corr_block.hidden_size, dtype=torch.float64),
                "has_reference": torch.zeros(2, dtype=torch.bool),
                "is_null_reference": torch.zeros(2, dtype=torch.bool),
                "sample_sigma": torch.tensor([0.2, 0.8], dtype=torch.float64),
            }
            corr_block.set_corr_context(ctx2, record=False)
            try:
                for lbl in (
                    torch.tensor([1, 2]),
                    torch.tensor([1, 1000]),
                    torch.tensor([1000, 1000]),
                ):
                    w, _, _ = corr_block.compute_router(h2, lbl)
                    self.assertEqual(w.dtype, torch.float64)
            finally:
                corr_block.set_corr_context(None)
        finally:
            torch.set_default_dtype(prev_dtype)

    def test_corr_context_error_does_not_leak_block_state(self):
        """An exception inside _corr_context must leave all MoE block transient flags clean."""
        model = h.perturb_correctors(h.perturb(h.build_corr())).eval()
        x, timestep, _, _, sigma = h.batch()
        # Same total element count as x (6*1*4*8*8) so forward's numel check passes
        # and _corr_context itself raises inside x_embedder.
        bad_ref_x0 = x.reshape(x.shape[0], 1, 4, 8, 8)
        with mock.patch.object(model, "_corr_context", wraps=model._corr_context) as spy_ctx:
            with self.assertRaises(Exception):
                with torch.no_grad():
                    model(
                        x, timestep, h.LABELS.clone(),
                        corr_reference_x0=bad_ref_x0,
                        corr_reference_sigma=sigma.reshape(-1),
                    )
        self.assertEqual(spy_ctx.call_count, 1)
        for b in model.moe_blocks():
            self.assertIsNone(b._label_partition)
            self.assertFalse(b._skip_contrastive_loss)
            self.assertFalse(b._zero_sync_contrastive)
            self.assertIsNone(b._corr_context)
            self.assertFalse(b._corr_record)

    def test_reentrant_run_restores_outer_partition_and_flags(self):
        """A forward hook triggering a nested forward/_run must not clobber outer state."""
        x, timestep, z, noise, sigma = h.batch()
        inner_x = x[:2]
        inner_t = timestep[:2]
        inner_labels = torch.tensor([1, 2])

        # 1. Conference DiT.forward
        conf_m = h.perturb(h.build_conference()).eval()
        seen_outer_part = []
        entered = [False]

        def _conf_hook(_mod, _inp, _out):
            if not entered[0]:
                entered[0] = True
                with torch.no_grad():
                    conf_m(inner_x, inner_t, inner_labels)
                seen_outer_part.append(conf_m.blocks[1].mlp._label_partition)

        handle = conf_m.blocks[0].register_forward_hook(_conf_hook)
        try:
            with torch.no_grad():
                conf_m(x, timestep, h.LABELS.clone())
        finally:
            handle.remove()
        self.assertEqual(len(seen_outer_part), 1)
        self.assertIsNotNone(seen_outer_part[0])
        self.assertEqual(seen_outer_part[0].batch_size, x.shape[0])
        for b in conf_m.blocks:
            if b.use_moe:
                self.assertIsNone(b.mlp._label_partition)

        # 2. CleanRoute DiT._run
        clean_m = h.perturb(h.build_clean_route(align_lam=5e-4)).eval()
        seen_clean = []
        entered_clean = [False]

        def _clean_hook(_mod, _inp, _out):
            if not entered_clean[0]:
                entered_clean[0] = True
                with torch.no_grad():
                    y_in, lbl_in = clean_m.y_embedder(inner_labels, False)
                    clean_m._run(inner_x, inner_t, y_in, lbl_in)
                b0 = clean_m.moe_blocks()[0]
                seen_clean.append((b0._label_partition, b0._skip_contrastive_loss))

        h_clean = clean_m.blocks[0].register_forward_hook(_clean_hook)
        try:
            with torch.no_grad():
                y_out, lbl_out = clean_m.y_embedder(h.LABELS.clone(), False)
                clean_m._run(x, timestep, y_out, lbl_out)
        finally:
            h_clean.remove()
        self.assertIsNotNone(seen_clean[0][0])
        self.assertEqual(seen_clean[0][0].batch_size, x.shape[0])
        self.assertTrue(seen_clean[0][1])
        for b in clean_m.moe_blocks():
            self.assertIsNone(b._label_partition)
            self.assertFalse(b._skip_contrastive_loss)

        # 3. CorrRouter DiT._run (outer with reference, inner with reference=None)
        corr_m = h.perturb_correctors(h.perturb(h.build_corr())).eval()
        seen_corr = []
        entered_corr = [False]

        def _corr_hook(_mod, _inp, _out):
            if not entered_corr[0]:
                entered_corr[0] = True
                with torch.no_grad():
                    y_in, lbl_in = corr_m.y_embedder(inner_labels, False)
                    corr_m._run(inner_x, inner_t, y_in, lbl_in, reference=None)
                b0 = corr_m.moe_blocks()[0]
                seen_corr.append((b0._label_partition, b0._corr_context is not None, b0._skip_contrastive_loss))

        h_corr = corr_m.blocks[0].register_forward_hook(_corr_hook)
        try:
            with torch.no_grad():
                y_out, lbl_out = corr_m.y_embedder(h.LABELS.clone(), False)
                corr_m._run(x, timestep, y_out, lbl_out, reference=corr_m._no_reference(x))
        finally:
            h_corr.remove()
        self.assertIsNotNone(seen_corr[0][0])
        self.assertEqual(seen_corr[0][0].batch_size, x.shape[0])
        self.assertTrue(seen_corr[0][1])  # outer _corr_context restored intact
        self.assertTrue(seen_corr[0][2])
        for b in corr_m.moe_blocks():
            self.assertIsNone(b._label_partition)
            self.assertIsNone(b._corr_context)
            self.assertFalse(b._skip_contrastive_loss)

    def test_partition_cache_validates_uncond_label_and_batch_size(self):
        block = conference.SparseMoeBlock(
            num_routed_experts=4,
            hidden_size=8,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            top_k=1,
            use_shared_expert=False,
            use_uncond_expert=True,
            router_weight_mode="identity",
            routing_contrastive_lam=0.0,
        )
        lbl = torch.tensor([1, 10, 1000])
        p_1000 = conference.build_label_partition(lbl, uncond_label=1000, expected_batch_size=3)
        block.set_label_partition(p_1000)
        try:
            got_same = block._get_label_partition(lbl, 3, uncond_label=1000)
            self.assertIs(got_same, p_1000)
            got_diff = block._get_label_partition(lbl, 3, uncond_label=10)
            self.assertIsNot(got_diff, p_1000)
            self.assertEqual(got_diff.uncond_label, 10)
            self.assertEqual(got_diff.uncond_image_idx.tolist(), [1])
        finally:
            block.set_label_partition(None)

        # Mismatched label count vs batch_size must raise for both use_uncond_expert=True and False.
        with self.assertRaises(RuntimeError):
            block.compute_router(torch.randn(2, 3, 8), torch.tensor([1000]))

        block_no_uncond = conference.SparseMoeBlock(
            num_routed_experts=4,
            hidden_size=8,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            top_k=1,
            use_shared_expert=False,
            use_uncond_expert=False,
            router_weight_mode="identity",
            routing_contrastive_lam=0.0,
        )
        with self.assertRaises(RuntimeError):
            block_no_uncond.compute_router(torch.randn(2, 3, 8), torch.tensor([1000]))

    def test_phase_metric_enabled_in_compute_router_all_cond_and_mixed(self):
        torch.manual_seed(31)
        block = conference.SparseMoeBlock(
            num_routed_experts=4,
            hidden_size=8,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            top_k=1,
            use_shared_expert=False,
            use_uncond_expert=True,
            router_weight_mode="identity",
            routing_contrastive_lam=0.0,
            phase_metric_config={"enabled": True, "rank": 4, "num_fourier_bands": 2},
        )
        hidden = torch.randn(3, 4, 8)
        ts = torch.tensor([100.0, 500.0, 900.0])
        for lbl in (
            torch.tensor([1, 2, 3]),
            torch.tensor([1, 1000, 3]),
            torch.tensor([1000, 1000, 1000]),
        ):
            w, idx, aux = block.compute_router(hidden, lbl, timestep=ts)
            self.assertIsNone(aux)
            self.assertEqual(tuple(w.shape), (3, 4, 1))
            self.assertEqual(tuple(idx.shape), (3, 4, 1))
            self.assertTrue(torch.isfinite(w).all())

    def test_concurrent_eval_forwards_and_inplace_label_mutation_are_isolated(self):
        """Interleaved two-thread eval forwards must never leak _label_partition or flags."""
        model = h.perturb(h.build_conference()).eval()
        # Deepcopy must remain fully supported with thread-local MoE runtime state.
        cloned = copy.deepcopy(model)
        self.assertIsNotNone(cloned)

        x, timestep, _, _, _ = h.batch()
        x_a, t_a, lbl_a = x[:2], timestep[:2], torch.tensor([1, 1000])
        x_b, t_b, lbl_b = x[2:4], timestep[2:4], torch.tensor([2, 3])

        a_in = threading.Event()
        b_in = threading.Event()
        a_done = threading.Event()
        thread_ids = {}
        worker_post_state = {}
        errors = []
        moe = [b.mlp for b in model.blocks if b.use_moe][0]

        def _hook(_mod, _inp, _out):
            tid = threading.get_ident()
            if tid == thread_ids.get("A"):
                a_in.set()
                b_in.wait(timeout=5.0)
            elif tid == thread_ids.get("B"):
                b_in.set()
                a_done.wait(timeout=5.0)

        handle = model.blocks[0].register_forward_hook(_hook)
        try:
            def _run_a():
                try:
                    thread_ids["A"] = threading.get_ident()
                    with torch.no_grad():
                        model(x_a, t_a, lbl_a)
                    worker_post_state["A"] = (moe._label_partition, moe._zero_sync_contrastive)
                except Exception as exc:
                    errors.append(exc)
                finally:
                    a_done.set()

            def _run_b():
                try:
                    thread_ids["B"] = threading.get_ident()
                    a_in.wait(timeout=5.0)
                    with torch.no_grad():
                        model(x_b, t_b, lbl_b)
                    worker_post_state["B"] = (moe._label_partition, moe._zero_sync_contrastive)
                except Exception as exc:
                    errors.append(exc)

            ta = threading.Thread(target=_run_a)
            tb = threading.Thread(target=_run_b)
            ta.start()
            tb.start()
            ta.join(timeout=10.0)
            tb.join(timeout=10.0)
        finally:
            handle.remove()

        self.assertEqual(errors, [])
        self.assertEqual(worker_post_state, {"A": (None, False), "B": (None, False)})
        self.assertIsNone(moe._label_partition)
        self.assertFalse(moe._zero_sync_contrastive)

        # Interleaved two-thread CorrRouter eval forwards also keep _corr_context isolated per thread.
        corr_m = h.perturb_correctors(h.perturb(h.build_corr())).eval()
        corr_moe = corr_m.moe_blocks()[0]
        ca_in, cb_in, ca_done = threading.Event(), threading.Event(), threading.Event()
        ctids, cpost, cerrs = {}, {}, []
        ref_sigma_2 = torch.tensor([0.3, 0.7])

        def _chook(_mod, _inp, _out):
            tid = threading.get_ident()
            if tid == ctids.get("A"):
                ca_in.set()
                cb_in.wait(timeout=5.0)
            elif tid == ctids.get("B"):
                cb_in.set()
                ca_done.wait(timeout=5.0)

        chandle = corr_m.blocks[0].register_forward_hook(_chook)
        try:
            def _crun_a():
                try:
                    ctids["A"] = threading.get_ident()
                    with torch.no_grad():
                        corr_m(x_a, t_a, lbl_a, corr_reference_x0=x_a, corr_reference_sigma=ref_sigma_2)
                    cpost["A"] = (
                        corr_moe._label_partition,
                        corr_moe._zero_sync_contrastive,
                        corr_moe._corr_context,
                        corr_moe._corr_record,
                        corr_moe._corr_delta,
                    )
                except Exception as exc:
                    cerrs.append(exc)
                finally:
                    ca_done.set()

            def _crun_b():
                try:
                    ctids["B"] = threading.get_ident()
                    ca_in.wait(timeout=5.0)
                    with torch.no_grad():
                        corr_m(x_b, t_b, lbl_b, corr_reference_x0=x_b, corr_reference_sigma=ref_sigma_2)
                    cpost["B"] = (
                        corr_moe._label_partition,
                        corr_moe._zero_sync_contrastive,
                        corr_moe._corr_context,
                        corr_moe._corr_record,
                        corr_moe._corr_delta,
                    )
                except Exception as exc:
                    cerrs.append(exc)

            cta = threading.Thread(target=_crun_a)
            ctb = threading.Thread(target=_crun_b)
            cta.start()
            ctb.start()
            cta.join(timeout=10.0)
            ctb.join(timeout=10.0)
        finally:
            chandle.remove()

        self.assertEqual(cerrs, [])
        self.assertEqual(
            cpost,
            {"A": (None, False, None, False, None), "B": (None, False, None, False, None)},
        )
        # Subsequent 3-image direct compute_router must succeed with no leftover 2-image context.
        w3, idx3, _ = corr_moe.compute_router(
            torch.randn(3, h.SEQ_LEN, corr_moe.hidden_size), torch.tensor([1, 2, 3])
        )
        self.assertEqual(tuple(w3.shape), (3, h.SEQ_LEN, 1))
        self.assertEqual(tuple(idx3.shape), (3, h.SEQ_LEN, 1))

        # torch.inference_mode() creates inference tensors without version counters; forward
        # must work AND in-place fill_ inside inference_mode must never reuse a stale partition.
        with torch.inference_mode():
            inf_x = torch.randn(2, 4, 1, 8, 8)
            inf_t = torch.tensor([200.0, 600.0])
            inf_lbl = torch.tensor([4, 1000])
            inf_ref_s = torch.tensor([0.3, 0.7])
            out_base = model(inf_x, inf_t, inf_lbl)
            out_corr = corr_m(inf_x, inf_t, inf_lbl, corr_reference_x0=inf_x, corr_reference_sigma=inf_ref_s)
        self.assertTrue(torch.isfinite(out_base).all())
        self.assertTrue(torch.isfinite(out_corr).all())

        for target_model, target_moe, use_ref in (
            (model, moe, False),
            (corr_m, corr_moe, True),
        ):
            routed_ids = []
            with torch.inference_mode():
                mut_x = torch.randn(2, 4, 1, 8, 8)
                mut_t = torch.tensor([200.0, 600.0])
                mut_lbl = torch.tensor([1, 1000])
                mut_ref_s = torch.tensor([0.3, 0.7])

                def _mut_hook(_mod, _inp, _out, _lbl=mut_lbl):
                    _lbl.fill_(1000)

                orig_cr = target_moe.compute_router

                def _spy_cr(hidden_states, labels, timestep=None, _orig=orig_cr, _out=routed_ids):
                    w, idx, aux = _orig(hidden_states, labels, timestep)
                    _out.append(idx.clone())
                    return w, idx, aux

                h_mut = target_model.blocks[0].register_forward_hook(_mut_hook)
                target_moe.compute_router = _spy_cr
                try:
                    if use_ref:
                        target_model(mut_x, mut_t, mut_lbl, corr_reference_x0=mut_x, corr_reference_sigma=mut_ref_s)
                    else:
                        target_model(mut_x, mut_t, mut_lbl)
                finally:
                    h_mut.remove()
                    del target_moe.compute_router
            self.assertEqual(len(routed_ids), 1)
            self.assertTrue(torch.all(routed_ids[0] == target_moe.num_experts - 1))

        # In-place mutation of a cached label tensor must also invalidate any cached partition.
        lbl_mut = torch.tensor([1, 1000])
        p = conference.build_label_partition(lbl_mut, uncond_label=1000, expected_batch_size=2)
        moe.set_label_partition(p)
        try:
            lbl_mut.fill_(1000)
            _, idx, _ = moe.compute_router(torch.randn(2, 3, moe.hidden_size), lbl_mut)
            self.assertTrue(torch.all(idx == moe.num_experts - 1))
        finally:
            moe.set_label_partition(None)

    def test_empty_sequence_mixed_labels_compute_router(self):
        """seq_len == 0 with mixed labels returns (B, 0, top_k) cleanly on Base and CorrRouter."""
        labels = torch.tensor([1, 1000])
        conf_block = conference.SparseMoeBlock(
            num_routed_experts=4,
            hidden_size=8,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            top_k=1,
            use_shared_expert=False,
            use_uncond_expert=True,
            router_weight_mode="identity",
            routing_contrastive_lam=0.0,
        )
        w, idx, aux = conf_block.compute_router(torch.randn(2, 0, 8), labels)
        self.assertIsNone(aux)
        self.assertEqual(tuple(w.shape), (2, 0, 1))
        self.assertEqual(tuple(idx.shape), (2, 0, 1))

        corr_m = h.perturb_correctors(h.perturb(h.build_corr())).eval()
        corr_block = corr_m.moe_blocks()[0]
        ctx = {
            "reference_embed": torch.randn(2, 0, corr_block.hidden_size),
            "condition": torch.randn(2, corr_block.hidden_size),
            "reference_sigma_embed": torch.randn(2, corr_block.hidden_size),
            "has_reference": torch.zeros(2, dtype=torch.bool),
            "is_null_reference": torch.zeros(2, dtype=torch.bool),
            "sample_sigma": torch.tensor([0.2, 0.8]),
        }
        corr_block.set_corr_context(ctx, record=False)
        try:
            w2, idx2, aux2 = corr_block.compute_router(torch.randn(2, 0, corr_block.hidden_size), labels)
        finally:
            corr_block.set_corr_context(None)
        self.assertIsNone(aux2)
        self.assertEqual(tuple(w2.shape), (2, 0, 1))
        self.assertEqual(tuple(idx2.shape), (2, 0, 1))


if __name__ == "__main__":
    unittest.main()
