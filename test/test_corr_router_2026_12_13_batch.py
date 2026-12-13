"""CPU math, pass structure and launch definitions for the 2026-12-13 batch."""

import copy
from contextlib import ExitStack
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
import yaml

from hw_monitor import StepForwardTimer, detect_teacher_kind
from models import moe_grouped_gemm
from models.models_ProMoE_TC_corr_router import UNCOND_LABEL, parse_corr_router_config
from test import test_models_ProMoE_TC_corr_router as h


ROOT = Path(__file__).resolve().parents[1]
DATED = ROOT / "scripts/_run_times/2026_12_13"
SHAPE = (-1, 1, 1, 1, 1)
NULL_SETTINGS = dict(
    reference_dropout_mode="null_class", no_reference_prob=1.0,
    reference_velocity_use_corrector=False, zero_reference_at_t1000=True,
)


def combo(teacher="estimated_null", **overrides):
    return h.build_clean_corr(
        dict(NULL_SETTINGS, **overrides), teacher_input=teacher, align_lam=5e-4, align_detach_base=True,
    )


class ConfigTests(unittest.TestCase):
    def test_null_teacher_is_exclusive_to_full_null_reference_dropout(self):
        self.assertEqual(combo().teacher_input, "estimated_null")
        self.assertEqual(h.build_clean_corr().teacher_input, "clean")
        for mode, prob in (("zero", 0.5), ("zero", 1.0), ("null_class", 0.0), ("null_class", 0.75)):
            with self.subTest(mode=mode, prob=prob), self.assertRaisesRegex(
                ValueError, "reference_dropout_mode|no_reference_prob"
            ):
                combo(reference_dropout_mode=mode, no_reference_prob=prob)
        with self.assertRaisesRegex(ValueError, "reference_mode"):
            combo(reference_mode="current")
        for value in ("null", "ESTIMATED_NULL", None, True, 1, []):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "teacher_input"):
                combo(value)
        with self.assertRaisesRegex(ValueError, "teacher_input"):
            h.build_clean_route(teacher_input="estimated_null")

    def test_null_rollback_requires_previous_model_velocity(self):
        key = "previous_state_null_class"
        self.assertIs(parse_corr_router_config(h.corr_config())[key], False)
        self.assertIs(h.build_corr(previous_state_null_class=True).previous_state_null_class, True)
        for value in (0, 1, "true", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, key):
                parse_corr_router_config(h.corr_config(previous_state_null_class=value))
        for invalid in (
            dict(previous_state_mode="same_noise"), dict(reference_mode="current"),
            dict(reference_mode="current_history"), dict(reference_mode="current_refined"),
        ):
            with self.subTest(**invalid), self.assertRaisesRegex(ValueError, key):
                h.build_corr(previous_state_null_class=True, **invalid)
        with self.assertRaisesRegex(ValueError, "null class embedding"):
            h.corr_router.DiT(
                **h.MODEL_KWARGS, MoE_config=h.moe_config(), class_dropout_prob=0,
                corr_router_config=h.corr_config(previous_state_null_class=True),
            )


class ReferenceTests(unittest.TestCase):
    def trace(self, model, *, endpoints=(), labels=h.LABELS, record=True):
        """Capture real velocity outputs and the partitions used before each pass."""
        h.perturb_correctors(h.perturb(model)).train()
        model.y_embedder.dropout_prob = 0.0  # keep the embedding row and fix the routed images
        labels = labels.clone()
        _, _, z, noise, _ = h.batch()
        t = torch.tensor([220., 300., 995., 650., 800., 120.])
        t[list(endpoints)] = 1000
        sigma = t / 1000
        x = (1 - sigma.view(SHAPE)) * z + sigma.view(SHAPE) * noise
        kind = "clean_corr" if hasattr(model, "teacher_input") else "corr"
        inputs = h.model_inputs(kind, labels, z, noise, sigma)
        calls = []
        original_run = model._run
        original_plan = model._plan_training_reference
        plan = None
        initial = []

        def remember_plan(*args, **kwargs):
            nonlocal plan
            plan = original_plan(*args, **kwargs)
            return plan

        def remember_student(_module, args, outputs):
            if args[1]:
                initial.extend((v, v._version, v.detach().clone()) for v in outputs)

        def run(x, timestep, y, labels, reference=None, **kwargs):
            part = model._active_label_partition()
            self.assertIs(part.labels, labels)
            self.assertEqual(part.labels_version, labels._version)
            if torch.is_grad_enabled():
                self.assertIs(part, plan.student_partition)
                self.assertIs(y, initial[0][0])
                self.assertIs(labels, initial[1][0])
            else:
                self.assertFalse(y.requires_grad)
            row = SimpleNamespace(
                x=x.detach().clone(), t=timestep.clone(), y=y.detach().clone(), labels=labels.clone(),
                ref=reference, grad=torch.is_grad_enabled(), phase=getattr(model.moe_blocks()[0], "_phase", None),
                final=kwargs.get("final_layer", True), limit=kwargs.get("output_batch_limit"),
                corr_limit=kwargs.get("corrector_batch_limit"), partition=part,
                cache=getattr(moe_grouped_gemm._NOGRAD_WEIGHT_CACHE_LOCAL, "cache", None),
            )
            calls.append(row)
            out = original_run(x, timestep, y, labels, reference, **kwargs)
            if out is not None:
                row.velocity = out.detach()[:, :model.in_channels].unsqueeze(2)
            return out

        with (
            model.y_embedder.register_forward_hook(remember_student),
            mock.patch.object(model, "_plan_training_reference", side_effect=remember_plan),
            mock.patch.object(model, "_run", side_effect=run),
            mock.patch.object(model, "_reference_velocity", wraps=model._reference_velocity) as velocity,
            mock.patch.object(h.corr_router, "build_label_partition", side_effect=AssertionError("fallback")),
            mock.patch.object(h.conference, "build_label_partition", side_effect=AssertionError("fallback")),
        ):
            output = model(x, t, **inputs, record_diagnostics=record, validate_timestep_sigma=False)

        for value, version, snapshot in initial:
            self.assertEqual(value._version, version)
            self.equal(value, snapshot)
        self.assertIsNone(model._active_label_partition())
        self.assertEqual([c.grad for c in calls], [False] * (len(calls) - 1) + [True])
        if len(calls) > 1:
            self.assertIsNotNone(calls[0].cache)
            self.assertTrue(all(c.cache is calls[0].cache for c in calls[:-1]))
        self.assertIsNone(calls[-1].cache)
        self.assertTrue(torch.isfinite(output).all())
        output.square().mean().backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
        self.assertGreater(model.x_embedder.proj.weight.grad.abs().sum().item(), 0)
        if plan.routed_ids:
            for block in model.moe_blocks():
                self.assertGreater(block.corrector.out.weight.grad.abs().sum().item(), 0)
        return calls, plan, velocity.call_count

    def equal(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def check_rollback(self, model, calls):
        first, student = calls[0], calls[-1]
        routed = student.labels != UNCOND_LABEL
        labels = student.labels[routed]
        if model.previous_state_null_class:
            labels = torch.full_like(labels, UNCOND_LABEL)
        self.equal(first.labels, labels)
        self.equal(first.y, model.y_embedder(labels, False)[0])
        self.equal(first.x, student.x[routed])
        self.equal(first.t, student.t[routed])
        self.assertIsNone(first.ref)
        sigma = student.t / 1000
        _, ref_sigma = h.expected_draws(model.no_reference_prob, sigma, student.labels)
        previous = first.x + (ref_sigma[routed] - sigma[routed]).view(SHAPE) * first.velocity
        self.equal(calls[1].x[:len(labels)], previous)
        self.equal(calls[1].t[:len(labels)], ref_sigma[routed] * 1000)
        return routed, previous, ref_sigma[routed]

    def test_shared_estimate_is_one_null_batch_even_at_all_masked_endpoints(self):
        import train

        for rollback in (False, True):
            for endpoints in ((), (0, 3), (0, 2, 3, 5)):
                with self.subTest(rollback=rollback, endpoints=endpoints):
                    model = combo(previous_state_null_class=rollback)
                    calls, plan, velocities = self.trace(model, endpoints=endpoints)
                    self.assertEqual(velocities, 2)
                    self.assertEqual([c.phase for c in calls], [None, None, "teacher", "student"])
                    _, second, teacher, student = calls
                    routed, previous, ref_sigma = self.check_rollback(model, calls)
                    n = len(plan.routed_ids)
                    self.assertEqual(plan.estimate_ids, plan.routed_ids)
                    self.assertEqual(second.x.shape[0], n)
                    self.assertIsNone(second.ref)
                    self.assertFalse(second.partition.has_cond)
                    self.equal(second.partition.uncond_image_idx, torch.arange(n))
                    null = torch.full_like(student.labels[routed], UNCOND_LABEL)
                    self.equal(second.labels, null)
                    self.equal(second.y, model.y_embedder(null, False)[0])
                    x0_null = previous - ref_sigma.view(SHAPE) * second.velocity
                    self.assertIsNone(teacher.ref)
                    self.assertFalse(teacher.final)
                    self.equal(teacher.x, x0_null)
                    self.equal(teacher.t, torch.zeros_like(ref_sigma))
                    self.equal(teacher.labels, student.labels[routed])
                    self.equal(teacher.y, student.y[routed])
                    self.assertTrue((teacher.x.flatten(1).abs().sum(1) > 0).all())

                    x0, levels, use, _ = student.ref
                    active = routed & (student.t != 1000)
                    expected = torch.zeros_like(student.x)
                    expected[routed] = x0_null
                    self.equal(use, active)
                    self.equal(x0, torch.where(active.view(SHAPE), expected, 0.0))
                    self.equal(levels[routed], torch.where(active[routed], ref_sigma, 1.0))
                    self.assertFalse(x0.requires_grad)
                    self.assertEqual(len(plan.dropped_local_ids), int(active.sum()))
                    stats = train._collect_corr_router_stats(model)
                    self.assertAlmostEqual(float(stats["corr_router_null_ref_frac"]), int(active.sum()) / n)
                    self.equal(stats["corr_router_switch_null_ref"], stats["corr_router_switch_ref"])
                    self.assertGreater(float(train._collect_clean_route_stats(model)["clean_route_kl"]), 0)

    def test_2a_and_2b_have_the_same_timing_slots_but_different_s2_batch_sizes(self):
        for teacher, factor in (("estimated_null", 1), ("estimated", 2)):
            with self.subTest(teacher=teacher):
                model = combo(teacher)
                timer = StepForwardTimer(
                    device=torch.device("cpu"), teacher_kind=detect_teacher_kind(model), enabled=True,
                )
                timer.begin_step(active=True)
                timer.begin_microbatch_compute()
                with timer.instrument_model(model):
                    calls, plan, _ = self.trace(model)
                metrics = timer.finish_step(grad_mix=1)
                self.assertEqual(metrics["teacher_kind"], teacher)
                self.assertEqual(metrics["fwd_passes_per_microbatch"], 4)
                for slot in ("ref_prev", "ref_est", "teacher", "student"):
                    self.assertEqual(metrics[f"count_{slot}"], 1)
                n = len(plan.routed_ids)
                self.assertEqual([len(c.x) for c in calls], [n, factor * n, n, h.BATCH])

    def test_endpoint_mask_off_keeps_the_shared_estimate_at_t1000(self):
        model = combo(zero_reference_at_t1000=False)
        calls, _, _ = self.trace(model, endpoints=range(h.BATCH))
        teacher, student = calls[-2:]
        routed = student.labels != UNCOND_LABEL
        self.equal(student.ref[2], routed)
        self.equal(student.ref[0][routed], teacher.x)

    def test_null_rollback_preserves_clean_fusion_and_estimated_teacher_split(self):
        for teacher in ("clean", "estimated"):
            with self.subTest(teacher=teacher):
                model = combo(teacher, previous_state_null_class=True)
                calls, _, velocities = self.trace(model)
                routed, previous, ref_sigma = self.check_rollback(model, calls)
                n = len(previous)
                second, student = calls[1], calls[-1]
                real_labels = student.labels[routed]
                null = torch.full_like(real_labels, UNCOND_LABEL)
                self.assertIsNone(second.ref)
                if teacher == "clean":
                    self.assertEqual(velocities, 1)  # S2 is fused via _run
                    self.assertEqual([c.phase for c in calls], [None, "teacher", "student"])
                    self.assertEqual(second.limit, n)
                    self.equal(second.labels, torch.cat((null, real_labels)))
                    self.equal(second.y[n:], student.y[routed])
                    self.equal(second.x[n:], h.batch()[2][routed])
                    self.equal(second.t[n:], torch.zeros_like(ref_sigma))
                else:
                    self.assertEqual(velocities, 2)
                    self.assertEqual([c.phase for c in calls], [None, None, "teacher", "student"])
                    self.equal(second.labels, torch.cat((real_labels, null)))
                    self.equal(second.x[n:], previous)
                    target = calls[2]
                    self.assertIsNone(target.ref)
                    self.assertFalse(target.final)
                    self.equal(target.labels, real_labels)
                    self.equal(target.y, student.y[routed])
                    self.equal(target.x, previous - ref_sigma.view(SHAPE) * second.velocity[:n])
                    self.equal(target.t, torch.zeros_like(ref_sigma))
                self.equal(student.ref[0][routed], previous - ref_sigma.view(SHAPE) * second.velocity[-n:])

    def test_null_rollback_without_dropped_references_keeps_conditional_endpoint(self):
        for mode in ("null_class", "zero"):
            with self.subTest(mode=mode):
                model = h.build_corr(
                    previous_state_null_class=True, reference_dropout_mode=mode,
                    no_reference_prob=0.0, reference_velocity_use_corrector=False,
                )
                calls, plan, count = self.trace(model)
                self.assertEqual((len(calls), count, plan.dropped_local_ids), (3, 2, ()))
                routed, previous, ref_sigma = self.check_rollback(model, calls)
                _, second, student = calls
                self.assertIsNone(second.ref)
                self.equal(second.labels, student.labels[routed])
                self.equal(second.y, student.y[routed])
                self.equal(student.ref[0][routed], previous - ref_sigma.view(SHAPE) * second.velocity)

    def test_no_diagnostics_and_all_unconditional_batch(self):
        for labels in (h.LABELS, torch.arange(h.BATCH), torch.full_like(h.LABELS, UNCOND_LABEL)):
            with self.subTest(labels=labels):
                model = combo(previous_state_null_class=True)
                calls, plan, count = self.trace(model, labels=labels, record=False)
                self.assertEqual((len(calls), count), (4, 2) if plan.routed_ids else (1, 0))
                self.assertIsNone(model.last_corr_reference)
                self.assertIsNone(model.last_corr_null_ref_count)
                for block in model.moe_blocks():
                    self.assertIsNone(block.last_corr_bins)
                    self.assertIsNone(block.last_kl)
                    self.assertIsNone(block._teacher)
                if not plan.routed_ids:
                    self.assertFalse(calls[-1].ref[2].any())

    def test_no_post_plan_index_uploads_or_host_label_reads(self):
        for rollback in (False, True):
            model = combo(previous_state_null_class=rollback)
            model.y_embedder.dropout_prob = 0
            for sigma_value in (0.5, 1.0):
                with self.subTest(rollback=rollback, sigma_value=sigma_value):
                    x, t, z, noise, sigma = h.batch(sigma_value=sigma_value)
                    inputs = h.model_inputs("clean_corr", h.LABELS, z, noise, sigma)
                    plan = model._plan_training_reference(
                        x, t, sigma.flatten(), h.LABELS, inputs["corr_router_generator"], estimate_all=True,
                    )
                    self.assertEqual(bool(plan.dropped_local_ids), sigma_value < 1.0)
                    with (
                        mock.patch.object(model, "_plan_training_reference", return_value=plan),
                        mock.patch.object(torch.Tensor, "tolist", side_effect=AssertionError("host label read")),
                        mock.patch.object(torch.Tensor, "item", side_effect=AssertionError("host scalar read")),
                        mock.patch.object(torch, "tensor", side_effect=AssertionError("post-plan upload")),
                    ):
                        model(x, t, **inputs, record_diagnostics=False, validate_timestep_sigma=False)

    def test_fused_clean_teacher_is_excluded_even_with_auxiliary_corrector_on(self):
        model = combo("clean", previous_state_null_class=True, reference_velocity_use_corrector=True)
        calls, plan, _ = self.trace(model)
        self.assertEqual(len(calls), 3)
        self.assertIsNotNone(calls[1].ref)
        self.assertEqual(calls[1].limit, len(plan.routed_ids))
        self.assertEqual(calls[1].corr_limit, calls[1].limit)
        self.assertEqual(calls[1].partition.prefix_cond_count, 0)

    def test_detach_base_only_blocks_the_direct_kl_gradient(self):
        model = h.perturb_correctors(h.perturb(combo()))
        block = model.moe_blocks()[-1]
        raw = torch.randn(8, 4, requires_grad=True)
        delta = torch.randn_like(raw, requires_grad=True)
        block.set_phase("student", record_diagnostics=False)
        block._corr_delta = delta
        block._teacher = {"log_q": torch.log_softmax(torch.randn_like(raw), dim=1)}
        kl = block._student_losses(None, None, None, raw, None, 4)
        kl.backward()
        self.assertIsNone(raw.grad)
        self.assertGreater(delta.grad.abs().sum().item(), 0)
        block.set_phase(None)
        x, t, z, _, sigma = h.batch()
        # Inference has no auxiliary losses. Its velocity still depends on both scores.
        model.eval()(x, t, h.LABELS, corr_reference_x0=z, corr_reference_sigma=sigma).square().mean().backward()
        self.assertGreater(block.cluster_centers.grad.abs().sum().item(), 0)
        self.assertGreater(block.corrector.out.weight.grad.abs().sum().item(), 0)

    def test_step_zero_delta_and_inference_parity_with_nonzero_correctors(self):
        model = combo(previous_state_null_class=True)
        with ExitStack() as stack:
            deltas = [stack.enter_context(h.captured_outputs(b.corrector)) for b in model.moe_blocks()]
            h.train_step(model, "clean_corr")
        for values in deltas:
            self.assertEqual(len(values), 1)
            self.equal(values[0], torch.zeros_like(values[0]))

        standard = h.perturb_correctors(h.perturb(h.build_clean_corr())).eval()
        model.load_state_dict(standard.state_dict(), strict=True)
        model.eval()
        x, t, z, _, sigma = h.batch()
        with torch.no_grad():
            for ref in ({}, dict(corr_reference_x0=z, corr_reference_sigma=sigma)):
                self.assertTrue(torch.equal(model(x, t, h.LABELS, **ref), standard(x, t, h.LABELS, **ref)))


# The launch order intentionally puts the L counterparts and the two
# conditional-reference controls ahead of the S1 ablations.
B_ANCHOR = "B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0"
L_CLEAN = "L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p75"
L_EST = "L_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p75"
HUB = B_ANCHOR + "_ref_vel_no_corr"
SHARED = HUB.replace("clean_route_student_ratio0", "estimated_null_route_student")
EST = HUB.replace("clean_route_student_ratio0", "estimated_route_student")
ARMS = (
    HUB, SHARED, EST, "L" + HUB[1:], "L" + EST[1:],
    HUB.replace("drop1p0", "drop0p0"), EST.replace("drop1p0", "drop0p0"),
    HUB + "_s1_null", SHARED + "_s1_null", EST + "_s1_null",
)


def config_path(stem):
    return ROOT / f"configs/004_ProMoE_{stem}.yaml"


def config(stem):
    return yaml.safe_load(config_path(stem).read_text())


class LaunchDefinitionTests(unittest.TestCase):
    def test_exact_overrides_relative_to_each_parent(self):
        for rank, parent, changes in (
            (1, B_ANCHOR, dict(reference_velocity_use_corrector=False)),
            (2, HUB, dict(teacher_input="estimated_null")),
            (3, HUB, dict(teacher_input="estimated")),
            (4, L_CLEAN, dict(no_reference_prob=1.0, reference_velocity_use_corrector=False)),
            (5, L_EST, dict(no_reference_prob=1.0, reference_velocity_use_corrector=False)),
            (6, HUB, dict(no_reference_prob=0.0)),
            (7, EST, dict(no_reference_prob=0.0)),
            (7, ARMS[5], dict(teacher_input="estimated")),
            (8, HUB, dict(previous_state_null_class=True)),
            (9, SHARED, dict(previous_state_null_class=True)),
            (10, EST, dict(previous_state_null_class=True)),
        ):
            with self.subTest(rank=rank, parent=parent):
                expected = config(parent)
                dit = expected[f"DiT_{parent[0]}_config"]
                for field, value in changes.items():
                    section = dit["clean_route_config" if field == "teacher_input" else "corr_router_config"]
                    self.assertNotEqual(section.get(field), value)
                    section[field] = value
                self.assertEqual(config(ARMS[rank - 1]), expected)
        for parent, variant in ((HUB, ARMS[5]), (EST, ARMS[6])):
            self.assertEqual(
                config_path(variant).read_text(),
                config_path(parent).read_text().replace("no_reference_prob: 1.0", "no_reference_prob: 0.0"),
            )

    def test_ten_registered_configs_run_a_tiny_cpu_step_and_eval(self):
        import sample
        import train
        from config import cfg
        from utils import deep_update

        x, t, z, _, sigma = h.batch()
        for stem in ARMS:
            with self.subTest(stem=stem):
                data = config(stem)
                self.assertEqual(data["model_name"], f"ProMoE_TC_{stem[0]}_clean_route_corr_router")
                self.assertEqual(data["gpu_ids"], [0, 1, 2, 3])
                self.assertEqual(data["total_train_batch_size"], 256)
                self.assertEqual(data["corr_reference_velocity"], "cfg")
                self.assertEqual(data["step_list_for_sample"], [300000, 500000])
                self.assertEqual(data["guide_scale_list"], [1.0, 1.5])
                self.assertEqual((data["num_fid_samples"], data["sample_steps"]), (50000, 250))
                cls, key = train.model_dict[data["model_name"]]
                self.assertEqual(sample.model_dict[data["model_name"]], (cls, key))
                self.assertEqual((cls, key), (h.clean_corr.DiT, f"DiT_{stem[0]}_config"))
                merged = copy.deepcopy(cfg)
                deep_update(merged, data)
                kwargs = dict(merged[key], **h.MODEL_KWARGS)
                moe = kwargs["MoE_config"]
                moe.moe_intermediate_size = moe.shared_expert_intermediate_size = 32
                torch.manual_seed(data["global_seed"])
                model = h.perturb_correctors(h.perturb(cls(**kwargs)))
                self.assertFalse(model.reference_velocity_use_corrector)
                self.assertIs(model.previous_state_null_class, stem.endswith("_s1_null"))
                optimizer = torch.optim.SGD(model.parameters(), lr=data["lr"])
                pred, grads = h.train_step(model, "clean_corr", autocast=True, training_step=0)
                self.assertTrue(torch.isfinite(pred).all())
                self.assertEqual(set(grads), {n for n, p in model.named_parameters() if p.requires_grad})
                self.assertTrue(all(torch.isfinite(g).all() for g in grads.values()))
                optimizer.step()
                with torch.no_grad():
                    result = model.eval()(x, t, h.LABELS, corr_reference_x0=z, corr_reference_sigma=sigma)
                self.assertEqual(result.shape, pred.shape)
                self.assertTrue(torch.isfinite(result).all())

    def test_exact_launch_order_scripts_and_descriptions(self):
        self.assertEqual({p.stem for p in DATED.glob("*.sh")}, set(ARMS))
        self.assertEqual({p.name for p in DATED.glob("*-describe.txt")}, {f"{s}-describe.txt" for s in ARMS})
        table = (DATED / "commands.md").read_text()
        self.assertNotIn("`", table)
        lines = table.splitlines()
        self.assertEqual(lines[:2], ["| 实验描述 | git分支 | 启动命令 | 输出位置 |", "|---|---|---|---|"])
        self.assertEqual(len(lines), 12)
        # The generated wrappers must contain only the standard four-GPU launch logic.
        template = (DATED.parent / "2026_12_09" / f"{B_ANCHOR}.sh").read_text()
        for rank, stem in enumerate(ARMS, start=1):
            with self.subTest(rank=rank):
                cfg_path = config_path(stem).relative_to(ROOT)
                model_name = config(stem)["model_name"]
                wrapper = DATED / f"{stem}.sh"
                output = f"outputs/{model_name}/{cfg_path.stem}/"
                cells = lines[rank + 1].split(" | ")
                self.assertEqual(len(cells), 4)
                self.assertTrue(cells[0].startswith(f"| {rank}. "))
                self.assertIn("关闭参考速度修正", cells[0])
                if stem == SHARED:
                    self.assertIn("S2 单批空类速度", cells[0])
                suffix = "（无 300K 停机门槛，4 卡）" if stem.startswith("L_") else "（4 卡）"
                self.assertTrue(cells[0].endswith(suffix))
                self.assertEqual(cells[1:], ["repa", f"bash {wrapper.relative_to(ROOT)}", output + " |"])
                self.assertEqual(wrapper.read_text(), template.replace("2026_12_09", DATED.name).replace(B_ANCHOR, stem))
                script = ROOT / "scripts/corr_router" / f"run_{stem}_train_sample_eval.sh"
                self.assertTrue(os.access(wrapper, os.X_OK), wrapper)
                self.assertTrue(os.access(script, os.X_OK), script)
                helper = "_L_corr_router" if stem.startswith("L_") else "_reference_dropout"
                self.assertEqual(script.read_text().splitlines(), [
                    "#!/usr/bin/env bash",
                    "set -euo pipefail",
                    "",
                    'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
                    'REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"',
                    f'CONFIG="{cfg_path}"',
                    f'LOG="${{REPO_ROOT}}/logs/log_{stem}_train_sample_eval.log"',
                    f'source "${{SCRIPT_DIR}}/{helper}_train_sample_eval.sh"',
                ])
                self.assertTrue((script.parent / f"{helper}_train_sample_eval.sh").is_file())
                desc = (DATED / f"{stem}-describe.txt").read_text()
                self.assertIn(f"实验 / Experiment: {stem}", desc)
                self.assertIn(f"model_name: {model_name}  |  config: {cfg_path}", desc)
                self.assertIn(output, desc)


if __name__ == "__main__":
    unittest.main()
