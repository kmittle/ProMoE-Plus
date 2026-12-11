import os
import tempfile
import unittest
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.utils import clip_grad_norm_

import train
from models import models_ProMoE_TC_corr_router as corr_router
from test import test_models_ProMoE_TC_corr_router as h


def _run_ddp_extrema_and_stats_worker(rank, world_size, init_file, output_dir, scenario):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model = h.perturb_correctors(
            h.perturb(
                h.build_clean_corr(
                    corr_overrides={"no_reference_prob": 0.5, "reference_dropout_mode": "null_class"},
                    align_lam=5e-4,
                    teacher_input="estimated",
                    align_detach_base=True,
                )
            )
        ).train()
        blocks = model.moe_blocks()

        if scenario == "empty_rank_negative_gates":
            # Rank 0 has strictly negative gates; Rank 1 has zero routed tokens.
            for idx, block in enumerate(blocks):
                if rank == 0:
                    table = torch.zeros(len(corr_router.CORR_BIN_ROWS), corr_router.NUM_SIGMA_BINS)
                    row = {name: i for i, name in enumerate(corr_router.CORR_BIN_ROWS)}
                    # 4 tokens in bin 1: 2 cond_ref (1 switch), 2 null_ref (2 switch)
                    table[row["delta_abs"], 1] = 2.0 + idx
                    table[row["tokens"], 1] = 4.0
                    table[row["switch_ref"], 1] = 3.0
                    table[row["ref_tokens"], 1] = 4.0
                    table[row["gate"], 1] = -2.0
                    table[row["gate_negative"], 1] = 4.0
                    table[row["delta_mean"], 1] = -1.2 if idx == 0 else 0.4
                    table[row["switch_cond_ref"], 1] = 1.0
                    table[row["cond_ref_tokens"], 1] = 2.0
                    table[row["switch_null_ref"], 1] = 2.0
                    table[row["null_ref_tokens"], 1] = 2.0
                    block.last_corr_bins = table
                    block.last_corr_extrema = torch.tensor(
                        [0.9 + 0.25 * idx, -0.8 - 0.1 * idx, -0.2 + 0.05 * idx]
                    )
                else:
                    block.last_corr_bins = torch.zeros(
                        len(corr_router.CORR_BIN_ROWS), corr_router.NUM_SIGMA_BINS
                    )
                    block.last_corr_extrema = torch.tensor(
                        [-float("inf"), float("inf"), -float("inf")]
                    )
            model.last_corr_reference = torch.tensor([4.0, 4.0, 0.2] if rank == 0 else [0.0, 0.0, 0.0])
            model.last_corr_null_ref_count = torch.tensor(2.0 if rank == 0 else 0.0)
            stats = {k: float(v) for k, v in train._collect_corr_router_stats(model).items()}
            torch.save(stats, os.path.join(output_dir, f"rank{rank}.pt"))

        elif scenario == "all_empty_ranks":
            for block in blocks:
                block.last_corr_bins = torch.zeros(
                    len(corr_router.CORR_BIN_ROWS), corr_router.NUM_SIGMA_BINS
                )
                block.last_corr_extrema = torch.tensor([-float("inf"), float("inf"), -float("inf")])
                zero = torch.zeros(())
                block.last_align_loss = zero
                block.last_align_weight = zero
                block.last_contrastive_loss = zero
                block.last_kl = zero
                block.last_agreement = zero
                block.last_student_entropy = zero
                block.last_teacher_entropy = zero
                block.last_gate_mean = zero
                block.last_gate_sum = zero
                block.last_gate_count = zero
                block.last_student_load = torch.zeros(block.num_routed_experts)
                block.last_teacher_load = torch.zeros(block.num_routed_experts)
                block.last_student_image_dominance = zero
                block.last_teacher_image_dominance = zero
                block.last_sigma_bins = torch.zeros(3, corr_router.NUM_SIGMA_BINS)
            model.last_corr_reference = torch.zeros(3)
            model.last_corr_null_ref_count = torch.zeros(())
            corr_stats = train._collect_corr_router_stats(model)
            clean_stats = train._collect_clean_route_stats(model)
            train._reduce_clean_route_stats(clean_stats)
            merged = {k: float(v) for k, v in {**corr_stats, **clean_stats}.items()}
            torch.save(merged, os.path.join(output_dir, f"rank{rank}.pt"))

        elif scenario == "unequal_ranks_full_parity":
            # Rank 0 has 1 routed image, Rank 1 has 3 routed images (unequal token counts).
            x_all, t_all, z_all, noise_all, sigma_all = h.batch()
            labels_all = h.LABELS.clone()
            if rank == 0:
                sl = slice(0, 2)  # 1 cond, 1 uncond
            else:
                sl = slice(2, 6)  # 3 cond, 1 uncond
            gen = torch.Generator().manual_seed(1234 + rank)
            with torch.no_grad():
                # Ensure identical dropout labels by setting y_embedder.dropout_prob = 0
                model.y_embedder.dropout_prob = 0.0
                model(
                    x_all[sl],
                    t_all[sl],
                    labels_all[sl],
                    clean_route_z=z_all[sl],
                    clean_route_noise=noise_all[sl],
                    clean_route_sigma=sigma_all[sl],
                    corr_router_sigma=sigma_all[sl],
                    corr_router_generator=gen,
                )
            corr_stats = train._collect_corr_router_stats(model)
            clean_stats = train._collect_clean_route_stats(model)
            train._reduce_clean_route_stats(clean_stats)
            with mock.patch.object(dist, "all_reduce", wraps=dist.all_reduce) as all_reduce:
                combined = train._collect_training_route_stats(model, clean_route=True, corr_router=True)
            assert [call.kwargs["op"] for call in all_reduce.call_args_list] == [dist.ReduceOp.SUM, dist.ReduceOp.MAX]
            for name, value in {**corr_stats, **clean_stats}.items():
                torch.testing.assert_close(combined[name], value, rtol=1e-6, atol=1e-7)
            payload = {
                "corr_stats": {k: float(v) for k, v in corr_stats.items()},
                "clean_stats": {k: float(v) for k, v in clean_stats.items()},
                "local_bins": [b.last_corr_bins.detach().clone() for b in blocks],
                "local_extrema": [b.last_corr_extrema.detach().clone() for b in blocks],
                "local_ref": model.last_corr_reference.detach().clone(),
                "local_null_ref": model.last_corr_null_ref_count.detach().clone(),
                "local_student_load": [b.last_student_load.detach().clone() for b in blocks],
                "local_gate_sum": [b.last_gate_sum.detach().clone() for b in blocks],
                "local_gate_count": [b.last_gate_count.detach().clone() for b in blocks],
            }
            torch.save(payload, os.path.join(output_dir, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


class ZeroNumericalSideEffectTests(unittest.TestCase):
    def test_clean_corr_zero_side_effect_and_fp32_gate_count_in_fp32_and_bf16(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                base = h.perturb(h.build_conference())
                clean = h.perturb(h.build_clean_route(align_lam=0.0))
                combo = h.perturb(h.build_clean_corr(align_lam=0.0))

                # Logging additions must not add any parameter or persistent buffer keys.
                self.assertEqual(set(base.state_dict()), set(clean.state_dict()))
                self.assertEqual(
                    set(base.state_dict()),
                    {k for k in combo.state_dict() if not h.is_corrector(k)},
                )

                x, timestep, z, noise, sigma = h.batch()
                y = h.LABELS.clone()

                def _step(model, kind):
                    model.train()
                    model.zero_grad(set_to_none=True)
                    torch.manual_seed(h.DROPOUT_SEED)
                    with torch.autocast(device_type="cpu", dtype=dtype, enabled=(dtype == torch.bfloat16)):
                        if kind == "base":
                            out = model(x, timestep, y)
                        elif kind == "clean":
                            out = model(
                                x, timestep, y,
                                clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                            )
                        else:
                            gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
                            out = model(
                                x, timestep, y,
                                clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                                corr_router_sigma=sigma, corr_router_generator=gen,
                            )
                        loss = out.float().square().mean()
                    loss.backward()
                    grads = {
                        name: p.grad.detach().clone()
                        for name, p in model.named_parameters()
                        if p.grad is not None and not h.is_corrector(name)
                    }
                    return out.detach().clone(), grads

                out_base, grads_base = _step(base, "base")
                out_clean, grads_clean = _step(clean, "clean")
                out_combo, grads_combo = _step(combo, "combo")

                self.assertTrue(torch.equal(out_base, out_clean))
                self.assertTrue(torch.equal(out_base, out_combo))
                self.assertEqual(set(grads_base), set(grads_clean))
                self.assertEqual(set(grads_base), set(grads_combo))
                for name in grads_base:
                    self.assertTrue(torch.equal(grads_base[name], grads_clean[name]), msg=f"clean grad {name}")
                    self.assertTrue(torch.equal(grads_base[name], grads_combo[name]), msg=f"combo grad {name}")

                # last_gate_count must stay float32 even under bf16 autocast to avoid integer rounding.
                for block in clean.moe_blocks() + combo.moe_blocks():
                    self.assertEqual(block.last_gate_count.dtype, torch.float32)
                    self.assertEqual(block.last_gate_sum.dtype, torch.float32)


class CorrRouterDiagnosticAccuracyTests(unittest.TestCase):
    def test_exact_delta_gate_extrema_bins_blocks_and_null_vs_cond_switch(self):
        model = h.perturb_correctors(h.perturb(h.build_corr(no_reference_prob=0.5, reference_dropout_mode="null_class")))
        blocks = model.moe_blocks()
        self.assertEqual(len(blocks), 2)

        # Construct controlled tokens across 2 blocks: 4 samples (1 uncond, 1 cond_ref, 1 null_ref, 1 noref).
        seq_len = 2
        # Sample 0: cond_ref, sigma=0.10 (bin 0)
        # Sample 1: null_ref, sigma=0.55 (bin 2)
        # Sample 2: noref,    sigma=0.85 (bin 4)
        # Sample 3: uncond,   sigma=0.30 (ignored)
        sample_sigma = torch.tensor([0.10, 0.55, 0.85, 0.30])
        has_reference = torch.tensor([True, True, False, False])
        is_null_reference = torch.tensor([False, True, False, False])
        cond_positions = torch.tensor([0, 1, 2, 3, 4, 5])  # 6 conditional tokens (samples 0,1,2)

        context = {
            "sample_sigma": sample_sigma,
            "has_reference": has_reference,
            "is_null_reference": is_null_reference,
        }

        # Block 0: known cosines (4 experts) and known deltas
        cos0 = torch.tensor([
            [0.6, 0.2, 0.1, 0.0],   # tok 0 (cond_ref, s0): raw top1=0
            [0.5, 0.4, 0.1, 0.0],   # tok 1 (cond_ref, s0): raw top1=0
            [0.3, 0.2, 0.1, 0.0],   # tok 2 (null_ref, s2): raw top1=0
            [0.2, 0.7, 0.1, 0.0],   # tok 3 (null_ref, s2): raw top1=1
            [0.4, 0.3, 0.1, 0.0],   # tok 4 (noref,    s4): raw top1=0
            [0.1, 0.2, 0.5, 0.0],   # tok 5 (noref,    s4): raw top1=2
        ])
        delta0 = torch.tensor([
            [-1.0, -1.0, -1.0, -1.0],  # stays 0, gate = -0.4 (<0), mean=-1.0, abs_max=1.0
            [0.0,  0.5,  0.0,  0.0],   # switches 0->1, gate = 0.9, mean=0.125
            [0.0,  0.4,  0.0,  0.0],   # switches 0->1, gate = 0.6, mean=0.1
            [-1.0, -1.2, -0.4, -1.0],  # switches 1->2, gate = -0.3 (<0), mean=-0.9
            [0.0,  0.0,  0.0,  0.0],   # stays 0, gate = 0.4, mean=0.0
            [0.0,  0.0, -0.8,  1.2],   # switches 2->3, gate = 1.2, mean=0.1, abs_max=1.2
        ])
        topk_scores0, topk_idx0 = torch.topk(cos0 + delta0, k=1, dim=1)
        blocks[0]._record_correction(cos0, delta0, topk_scores0, topk_idx0, cond_positions, seq_len, context)

        # Block 1: positive gates only, one extreme delta=-2.5
        cos1 = torch.full((6, 4), 0.2)
        cos1[:, 0] = 0.5
        delta1 = torch.zeros(6, 4)
        delta1[0, 1] = 0.8   # tok 0 (cond_ref, s0): switches 0->1, gate=1.0
        delta1[2, 3] = -2.5  # tok 2 (null_ref, s2): stays 0, gate=0.5, abs_max=2.5
        topk_scores1, topk_idx1 = torch.topk(cos1 + delta1, k=1, dim=1)
        blocks[1]._record_correction(cos1, delta1, topk_scores1, topk_idx1, cond_positions, seq_len, context)

        model.last_corr_reference = torch.tensor([2.0, 3.0, 0.15])
        model.last_corr_null_ref_count = torch.tensor(1.0)

        stats = train._collect_corr_router_stats(model)
        self.assertEqual(set(stats), set(train.CORR_ROUTER_STAT_NAMES))

        all_deltas = torch.cat([delta0, delta1], dim=0)
        all_gates = torch.cat([topk_scores0[:, 0], topk_scores1[:, 0]], dim=0)

        self.assertAlmostEqual(float(stats["corr_router_delta_mean"]), float(all_deltas.mean()), places=6)
        self.assertAlmostEqual(float(stats["corr_router_delta_abs_max"]), 2.5, places=6)
        self.assertAlmostEqual(float(stats["corr_router_gate_min"]), -0.4, places=6)
        self.assertAlmostEqual(float(stats["corr_router_gate_max"]), 1.2, places=6)
        self.assertAlmostEqual(float(stats["corr_router_gate_mean"]), float(all_gates.mean()), places=6)

        # Negative gate fractions:
        # Block 0: tok 0 (s0, -0.4) and tok 3 (s2, -0.3) -> 2/6; Block 1: 0/6
        self.assertAlmostEqual(float(stats["corr_router_gate_neg_frac"]), 2.0 / 12.0, places=6)
        self.assertAlmostEqual(float(stats["corr_router_gate_neg_frac_b0"]), 2.0 / 6.0, places=6)
        self.assertAlmostEqual(float(stats["corr_router_gate_neg_frac_b1"]), 0.0, places=6)
        for b_idx in range(2, train.CORR_ROUTER_NUM_LOGGED_BLOCKS):
            self.assertEqual(float(stats[f"corr_router_gate_neg_frac_b{b_idx}"]), 0.0)
        # Bins: s0 has 4 tokens (1 neg), s2 has 4 tokens (1 neg), s4 has 4 tokens (0 neg), s1/s3 empty (0.0)
        self.assertAlmostEqual(float(stats["corr_router_gate_neg_frac_s0"]), 1.0 / 4.0, places=6)
        self.assertEqual(float(stats["corr_router_gate_neg_frac_s1"]), 0.0)
        self.assertAlmostEqual(float(stats["corr_router_gate_neg_frac_s2"]), 1.0 / 4.0, places=6)
        self.assertEqual(float(stats["corr_router_gate_neg_frac_s3"]), 0.0)
        self.assertEqual(float(stats["corr_router_gate_neg_frac_s4"]), 0.0)

        # Switches:
        # cond_ref (4 tokens across 2 blocks): block0 tok1 switched, block1 tok0 switched -> 2/4 = 0.5
        # null_ref (4 tokens across 2 blocks): block0 tok2 & tok3 switched, block1 none -> 2/4 = 0.5
        # total ref (8 tokens): 4/8 = 0.5
        # noref (4 tokens): block0 tok5 switched -> 1/4 = 0.25
        self.assertAlmostEqual(float(stats["corr_router_switch_cond_ref"]), 2.0 / 4.0, places=6)
        self.assertAlmostEqual(float(stats["corr_router_switch_null_ref"]), 2.0 / 4.0, places=6)
        self.assertAlmostEqual(float(stats["corr_router_switch_ref"]), 4.0 / 8.0, places=6)
        self.assertAlmostEqual(float(stats["corr_router_switch_noref"]), 1.0 / 4.0, places=6)

    def test_legacy_context_without_is_null_reference_and_base_gate_extrema(self):
        model = h.perturb_correctors(
            h.perturb(h.build_clean_corr(corr_overrides={"gate_score_source": "base"}, align_lam=5e-4))
        ).eval()
        block = model.moe_blocks()[0]
        x, timestep, _, _, sigma = h.batch()
        hidden = torch.randn(h.BATCH, h.SEQ_LEN, block.hidden_size, generator=torch.Generator().manual_seed(77))
        labels = h.LABELS.clone()
        y = torch.randn(h.BATCH, block.hidden_size, generator=torch.Generator().manual_seed(78))
        reference = model._no_reference(x, sample_sigma=sigma.reshape(-1))
        context = model._corr_context(reference, y, timestep)
        # Simulate a legacy 4-key context without is_null_reference.
        context.pop("is_null_reference", None)
        block.set_corr_context(context, record=True)
        try:
            with torch.no_grad():
                weights, indices, _ = block.compute_router(hidden, labels, timestep)
                delta = block._corr_delta
        finally:
            block.set_corr_context(None)

        flat_labels = labels.view(-1, 1).expand(-1, h.SEQ_LEN).reshape(-1)
        cond = flat_labels != corr_router.UNCOND_LABEL
        gate = weights.reshape(-1, block.top_k)[cond, 0].float()
        self.assertAlmostEqual(float(block.last_corr_extrema[0]), float(delta.float().abs().max()), places=6)
        self.assertAlmostEqual(float(block.last_corr_extrema[1]), float(gate.min()), places=6)
        self.assertAlmostEqual(float(block.last_corr_extrema[2]), float(gate.max()), places=6)
        row = {name: i for i, name in enumerate(corr_router.CORR_BIN_ROWS)}
        self.assertEqual(float(block.last_corr_bins[row["null_ref_tokens"]].sum()), 0.0)

    def test_real_nonfinite_explosion_is_not_masked_when_tokens_present(self):
        model = h.perturb_correctors(h.perturb(h.build_corr()))
        blocks = model.moe_blocks()
        row = {name: i for i, name in enumerate(corr_router.CORR_BIN_ROWS)}
        for block in blocks:
            table = torch.zeros(len(corr_router.CORR_BIN_ROWS), corr_router.NUM_SIGMA_BINS)
            table[row["tokens"], 0] = 2.0
            block.last_corr_bins = table
            block.last_corr_extrema = torch.tensor([float("inf"), -1.0, float("inf")])
        model.last_corr_reference = torch.tensor([1.0, 1.0, 0.05])
        model.last_corr_null_ref_count = torch.tensor(0.0)
        stats = train._collect_corr_router_stats(model)
        self.assertTrue(torch.isinf(stats["corr_router_delta_abs_max"]))
        self.assertTrue(torch.isinf(stats["corr_router_gate_max"]))
        self.assertAlmostEqual(float(stats["corr_router_gate_min"]), -1.0, places=6)


class CleanRouteAndLoggingContractTests(unittest.TestCase):
    def test_clean_route_active_experts_per_block_max_share_and_weighted_gate(self):
        model = h.perturb(h.build_clean_route(align_lam=5e-4))
        blocks = model.moe_blocks()
        self.assertEqual(len(blocks), 2)
        zero = torch.zeros(())

        # Block 0: 3 active experts out of 4 -> [4, 2, 2, 0], max_share = 0.5; gate sum=2.0, count=8
        # Block 1: 2 active experts out of 4 -> [12, 4, 0, 0], max_share = 0.75; gate sum=16.0, count=16
        loads = [torch.tensor([4.0, 2.0, 2.0, 0.0]), torch.tensor([12.0, 4.0, 0.0, 0.0])]
        gate_sums = [torch.tensor(2.0), torch.tensor(16.0)]
        gate_counts = [torch.tensor(8.0), torch.tensor(16.0)]
        for block, load, g_sum, g_cnt in zip(blocks, loads, gate_sums, gate_counts):
            block.last_align_loss = torch.tensor(0.001)
            block.last_align_weight = torch.tensor(0.0005)
            block.last_contrastive_loss = torch.tensor(0.002)
            block.last_kl = torch.tensor(0.4)
            block.last_agreement = torch.tensor(0.75)
            block.last_student_entropy = torch.tensor(1.0)
            block.last_teacher_entropy = torch.tensor(0.9)
            block.last_gate_mean = g_sum / g_cnt
            block.last_gate_sum = g_sum
            block.last_gate_count = g_cnt
            block.last_student_load = load
            block.last_teacher_load = torch.tensor([2.0, 2.0, 2.0, 2.0])
            block.last_student_image_dominance = zero
            block.last_teacher_image_dominance = zero
            block.last_sigma_bins = torch.zeros(3, corr_router.NUM_SIGMA_BINS)

        stats = train._collect_clean_route_stats(model)
        self.assertEqual(set(stats), set(train.CLEAN_ROUTE_STAT_NAMES))
        self.assertAlmostEqual(float(stats["clean_route_student_active_experts"]), 2.5, places=6)
        self.assertAlmostEqual(float(stats["clean_route_student_min_active_experts"]), 2.0, places=6)
        self.assertAlmostEqual(float(stats["clean_route_student_max_share_b0"]), 0.5, places=6)
        self.assertAlmostEqual(float(stats["clean_route_student_max_share_b1"]), 0.75, places=6)
        for idx in range(2, train.CLEAN_ROUTE_NUM_LOGGED_BLOCKS):
            self.assertEqual(float(stats[f"clean_route_student_max_share_b{idx}"]), 0.0)
        # Global token-weighted gate mean = (2 + 16) / (8 + 16) = 0.75 (not unweighted mean 0.625)
        self.assertAlmostEqual(float(stats["clean_route_gate_mean"]), 18.0 / 24.0, places=6)

        # Partial empty block: active_experts and min_active_experts both average/min over counted blocks.
        blocks[1].last_student_load = torch.zeros(4)
        stats_partial = train._collect_clean_route_stats(model)
        self.assertAlmostEqual(float(stats_partial["clean_route_student_active_experts"]), 3.0, places=6)
        self.assertAlmostEqual(float(stats_partial["clean_route_student_min_active_experts"]), 3.0, places=6)
        self.assertAlmostEqual(float(stats_partial["clean_route_student_max_share_b0"]), 0.5, places=6)
        self.assertEqual(float(stats_partial["clean_route_student_max_share_b1"]), 0.0)

    def test_clean_route_total_loss_and_grad_norm_preclip_formatting_and_tb(self):
        model = h.perturb_correctors(h.perturb(h.build_clean_corr(align_lam=5e-4))).train()
        x, timestep, z, noise, sigma = h.batch()
        gen = torch.Generator().manual_seed(h.GENERATOR_SEED)
        torch.manual_seed(h.DROPOUT_SEED)
        out = model(
            x, timestep, h.LABELS.clone(),
            clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
            corr_router_sigma=sigma, corr_router_generator=gen,
        )
        pred, _ = out.chunk(2, dim=1)
        mse = (pred.unsqueeze(2) - (noise - z)).square().mean()

        loss_dict = {}
        loss_dict.update(train._collect_clean_route_stats(model))
        loss_dict.update(train._collect_corr_router_stats(model))
        loss_dict["mse_loss"] = mse
        loss_dict["total_loss"] = mse
        loss_dict["loss"] = mse

        # Backward uses ONLY loss (auxiliary losses are already injected via AddAuxiliaryLoss).
        loss_dict["loss"].backward()
        logged = train.average_loss_dict(train.accumulate_loss_dict(None, loss_dict), 1)
        logged["clean_route_total_loss"] = (
            logged["mse_loss"]
            + logged["clean_route_align_loss"]
            + logged["clean_route_contrastive_loss"]
        ).detach()
        grad_norm = clip_grad_norm_(model.parameters(), 1.0)
        logged["grad_norm_preclip"] = grad_norm.detach().float()

        self.assertFalse(logged["clean_route_total_loss"].requires_grad)
        expected_total = (
            float(logged["mse_loss"])
            + float(logged["clean_route_align_loss"])
            + float(logged["clean_route_contrastive_loss"])
        )
        self.assertAlmostEqual(float(logged["clean_route_total_loss"]), expected_total, places=6)
        self.assertAlmostEqual(float(logged["total_loss"]), float(logged["mse_loss"]), places=6)
        self.assertGreater(float(logged["grad_norm_preclip"]), 0.0)

        log_line = train.format_loss_log(0, 10, logged)
        self.assertIn("clean_route_total_loss:", log_line)
        self.assertIn("grad_norm_preclip:", log_line)
        self.assertIn("corr_router_delta_mean:", log_line)
        self.assertIn("corr_router_delta_abs_max:", log_line)
        self.assertIn("corr_router_gate_min:", log_line)
        self.assertIn("corr_router_gate_max:", log_line)
        self.assertIn("corr_router_switch_cond_ref:", log_line)
        self.assertIn("corr_router_switch_null_ref:", log_line)
        self.assertIn("clean_route_student_active_experts:", log_line)
        self.assertIn("clean_route_student_min_active_experts:", log_line)
        self.assertIn("clean_route_student_max_share_b0:", log_line)
        self.assertTrue(log_line.endswith(f"total_loss: {float(logged['total_loss']):.4f}"))

        recorded = {}

        class _StubWriter:
            def add_scalar(self, tag, value, step):
                recorded[tag] = (value, step)

        train.write_loss_dict_to_tensorboard(_StubWriter(), logged, step=10)
        self.assertIn("Loss/clean_route_total_loss", recorded)
        self.assertIn("Loss/grad_norm_preclip", recorded)
        self.assertAlmostEqual(recorded["Loss/clean_route_total_loss"][0], expected_total, places=5)
        self.assertAlmostEqual(recorded["Loss/grad_norm_preclip"][0], float(grad_norm), places=5)


class DistributedDiagnosticReductionTests(unittest.TestCase):
    def _spawn(self, scenario):
        world_size = 2
        with tempfile.TemporaryDirectory() as output_dir:
            mp.spawn(
                _run_ddp_extrema_and_stats_worker,
                args=(world_size, os.path.join(output_dir, "init"), output_dir, scenario),
                nprocs=world_size,
                join=True,
            )
            return [
                torch.load(os.path.join(output_dir, f"rank{rank}.pt"), weights_only=False)
                for rank in range(world_size)
            ]

    def test_ddp_empty_rank_does_not_pollute_negative_gate_max_or_extrema(self):
        r0, r1 = self._spawn("empty_rank_negative_gates")
        self.assertEqual(set(r0), set(r1))
        for k in r0:
            self.assertAlmostEqual(r0[k], r1[k], places=6, msg=k)
        # Strictly negative max gate (-0.15 from block 1) must NOT be polluted to 0.0 by empty rank 1.
        self.assertAlmostEqual(r0["corr_router_gate_max"], -0.15, places=6)
        self.assertAlmostEqual(r0["corr_router_gate_min"], -0.9, places=6)
        self.assertAlmostEqual(r0["corr_router_delta_abs_max"], 1.15, places=6)
        self.assertAlmostEqual(r0["corr_router_delta_mean"], (-1.2 + 0.4) / 8.0, places=6)
        self.assertAlmostEqual(r0["corr_router_switch_cond_ref"], 0.5, places=6)
        self.assertAlmostEqual(r0["corr_router_switch_null_ref"], 1.0, places=6)

    def test_ddp_all_empty_ranks_report_zero_not_inf_or_nan(self):
        r0, r1 = self._spawn("all_empty_ranks")
        self.assertEqual(r0, r1)
        for k, v in r0.items():
            self.assertEqual(v, 0.0, msg=f"{k}={v}")

    def test_ddp_unequal_ranks_match_exact_global_reduction(self):
        r0, r1 = self._spawn("unequal_ranks_full_parity")
        self.assertEqual(set(r0["corr_stats"]), set(r1["corr_stats"]))
        self.assertEqual(set(r0["clean_stats"]), set(r1["clean_stats"]))
        for k in r0["corr_stats"]:
            self.assertAlmostEqual(r0["corr_stats"][k], r1["corr_stats"][k], places=5, msg=k)
        for k in r0["clean_stats"]:
            self.assertAlmostEqual(r0["clean_stats"][k], r1["clean_stats"][k], places=5, msg=k)

        # Recompute global truth by summing per-rank local tables / taking global MAX/MIN.
        row = {name: i for i, name in enumerate(corr_router.CORR_BIN_ROWS)}
        bins_global = torch.stack([b0 + b1 for b0, b1 in zip(r0["local_bins"], r1["local_bins"])])
        per_bin = bins_global.sum(dim=0)
        total = per_bin.sum(dim=1)
        ext0 = torch.stack(r0["local_extrema"])
        ext1 = torch.stack(r1["local_extrema"])
        expected_delta_abs_max = float(torch.maximum(ext0[:, 0], ext1[:, 0]).max())
        expected_gate_min = float(torch.minimum(ext0[:, 1], ext1[:, 1]).min())
        expected_gate_max = float(torch.maximum(ext0[:, 2], ext1[:, 2]).max())

        self.assertAlmostEqual(
            r0["corr_stats"]["corr_router_delta_mean"],
            float(total[row["delta_mean"]] / total[row["tokens"]]),
            places=5,
        )
        self.assertAlmostEqual(r0["corr_stats"]["corr_router_delta_abs_max"], expected_delta_abs_max, places=5)
        self.assertAlmostEqual(r0["corr_stats"]["corr_router_gate_min"], expected_gate_min, places=5)
        self.assertAlmostEqual(r0["corr_stats"]["corr_router_gate_max"], expected_gate_max, places=5)

        loads_global = torch.stack([l0 + l1 for l0, l1 in zip(r0["local_student_load"], r1["local_student_load"])])
        active_per_block = (loads_global > 0).sum(dim=1).float()
        max_share_per_block = loads_global.max(dim=1).values / loads_global.sum(dim=1)
        self.assertAlmostEqual(
            r0["clean_stats"]["clean_route_student_active_experts"], float(active_per_block.mean()), places=5
        )
        self.assertAlmostEqual(
            r0["clean_stats"]["clean_route_student_min_active_experts"], float(active_per_block.min()), places=5
        )
        for b_idx in range(loads_global.shape[0]):
            self.assertAlmostEqual(
                r0["clean_stats"][f"clean_route_student_max_share_b{b_idx}"],
                float(max_share_per_block[b_idx]),
                places=5,
            )

        total_gate_sum = sum(float(x) for x in r0["local_gate_sum"] + r1["local_gate_sum"])
        total_gate_cnt = sum(float(x) for x in r0["local_gate_count"] + r1["local_gate_count"])
        self.assertAlmostEqual(
            r0["clean_stats"]["clean_route_gate_mean"], total_gate_sum / total_gate_cnt, places=5
        )


if __name__ == "__main__":
    unittest.main()
