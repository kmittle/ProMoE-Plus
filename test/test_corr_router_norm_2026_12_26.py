"""CPU coverage for the 2026-12-26 corrector inputs and two-host launches."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from models import models_ProMoE_TC_corr_router as router
import sample
from scripts._run_times import two_node, two_node_control as control
from test import test_models_ProMoE_TC_corr_router as h
from test.test_align_loss_and_no_align_2026_12_21 import EXPECTED_LATENT_PATH, load_yaml, make_batch
from test.test_corr_router_detach_inputs_2026_12_22 import (
    _ddp_worker, capture_corrector_deltas, tiny_model, training_step,
)
import train


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("scripts/_run_times/2026_12_26")
BASE = "clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref"
ARMS = (
    ("L", True, "l_ref_token_ds_ln3"),
    ("L", False, "l_ref_ds_ln3"),
    ("B", True, None),
    ("B", False, None),
)
FIELDS = ("input_norm", "hidden_norm", "post_act_norm")
LN3 = dict.fromkeys(FIELDS, "layernorm")


def stem(scale, token):
    return f"{scale}_{BASE}{'_token' if token else ''}_delta_sigma_ln3"


def reference_norm(x, mode):
    if mode == "none":
        return x
    if mode == "layernorm":
        x = x - x.mean(dim=-1, keepdim=True)
    return x / (x.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()


class CorrectorNormTests(unittest.TestCase):
    def test_modes_are_strict_and_independent(self):
        defaults = router.parse_corr_router_config(h.corr_config())
        for field in FIELDS:
            self.assertEqual(defaults[field], "none")
            for value in ("none", "layernorm", "rmsnorm"):
                settings = {field: value}
                self.assertEqual(router.parse_corr_router_config(h.corr_config(**settings)), {**defaults, **settings})
                model = h.build_clean_corr(settings)
                for block in model.moe_blocks():
                    if field == "hidden_norm":
                        norm = block.corrector.hidden_norm
                        self.assertEqual(norm is None, value == "none")
                        if norm is not None:
                            self.assertEqual(isinstance(norm, torch.nn.LayerNorm), value == "layernorm")
                    else:
                        self.assertEqual(getattr(block.corrector, field), value)
            for value in (None, True, 0, [], "LayerNorm", "rms", " none"):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        router.parse_corr_router_config(h.corr_config(**{field: value}))
                    with self.assertRaisesRegex(ValueError, field):
                        router.RoutingCorrector(8, 4, 16, **{field: value})

    def test_omitted_and_explicit_none_are_bit_identical(self):
        def build(**norms):
            model = h.build_clean_corr(dict(use_token_input=True, **norms), align_lam=0.0005)
            return h.perturb_correctors(h.perturb(model))

        default, explicit = build(), build(**dict.fromkeys(FIELDS, "none"))
        for autocast in (False, True):
            first, grads = h.train_step(default, "clean_corr", autocast=autocast)
            second, other = h.train_step(explicit, "clean_corr", autocast=autocast)
            self.assertTrue(torch.equal(first, second))
            self.assertEqual(grads.keys(), other.keys())
            for key in grads:
                self.assertTrue(torch.equal(grads[key], other[key]), key)

    def test_initialization_and_zero_correction(self):
        for mode in ("layernorm", "rmsnorm"):
            for use_token in (False, True):
                options = dict(use_token_input=use_token, reference_time_mode="delta_sigma")
                base = h.build_clean_corr(options)
                rng = torch.get_rng_state()
                model = h.build_clean_corr({**options, **dict.fromkeys(FIELDS, mode)})
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                state = model.state_dict()
                for name, value in base.state_dict().items():
                    self.assertTrue(torch.equal(state[name], value), name)
                # Avoid a trivial prediction match from the backbone's zero final layer.
                h.perturb(base)
                h.perturb(model)
                for autocast in (False, True):
                    base_out, _ = h.train_step(base, "clean_corr", autocast=autocast)
                    out, _ = h.train_step(model, "clean_corr", autocast=autocast)
                    self.assertTrue(torch.equal(out, base_out))
                    for block, original in zip(model.moe_blocks(), base.moe_blocks()):
                        self.assertEqual(block.last_corr_extrema[0].item(), 0)
                        self.assertTrue(torch.equal(block.last_student_load, original.last_student_load))

    def test_only_hidden_norm_has_parameters_and_reset_preserves_rng(self):
        width = 256
        for mode in ("none", "layernorm", "rmsnorm"):
            plain = router.RoutingCorrector(16, 12, width, use_token_input=True)
            m = router.RoutingCorrector(16, 12, width, use_token_input=True,
                                        input_norm="layernorm", hidden_norm=mode, post_act_norm="layernorm")
            keys = {"hidden_norm.weight"} if mode != "none" else set()
            if mode == "layernorm":
                keys.add("hidden_norm.bias")
            self.assertEqual(m.state_dict().keys() - plain.state_dict().keys(), keys)
            count = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in plain.parameters())
            self.assertEqual(count, width * len(keys))
            if m.hidden_norm is not None:
                with torch.no_grad():
                    for param in m.hidden_norm.parameters():
                        self.assertTrue(param.requires_grad)
                        param.fill_(3.)
            gen = torch.Generator().manual_seed(42)
            control = torch.Generator().manual_seed(42)
            rng = torch.get_rng_state()
            m.reset_parameters(gen)
            plain.reset_parameters(control)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertTrue(torch.equal(gen.get_state(), control.get_state()))
            for name, value in plain.state_dict().items():
                self.assertTrue(torch.equal(m.state_dict()[name], value), name)
            for key in keys:
                expected = 1. if key.endswith("weight") else 0.
                self.assertTrue(torch.equal(m.state_dict()[key], torch.full((width,), expected)))

    def test_formula_and_backward_both_heads_and_broadcast(self):
        # reference_embed arrives pre-normalized by DiT._corr_context.
        for mode in ("layernorm", "rmsnorm"):
            for time_mode in ("sigma_ref", "delta_sigma", "log_gap"):
                with self.subTest(norm=mode, time=time_mode):
                    m = router.RoutingCorrector(
                        8, 4, 12, use_token_input=True, use_gate_head=True, reference_time_mode=time_mode,
                        **dict.fromkeys(FIELDS, mode),
                    ).double()
                    ref, score, token, cond, time = [
                        torch.randn(n, width, dtype=torch.double, requires_grad=True)
                        for n, width in [(6, 8), (6, 4), (6, 8), (2, 8), (2, 66 if time_mode == "log_gap" else 8)]
                    ]
                    sample_part = m.sample_hidden(cond, time)
                    expected_sample = m.condition_proj(reference_norm(cond, mode)) + m.reference_sigma_proj(
                        reference_norm(time, mode) if time_mode == "sigma_ref" else time
                    )
                    summed = (m.reference_proj(ref) + m.score_proj(reference_norm(score, mode))
                              + expected_sample.repeat_interleave(3, 0) + m.token_proj(reference_norm(token, mode)))
                    with torch.no_grad():
                        m.hidden_norm.weight.uniform_(0.6, 1.4)
                        if mode == "layernorm":
                            m.hidden_norm.bias.uniform_(-0.4, 0.4)
                    hidden = reference_norm(summed, mode) * m.hidden_norm.weight
                    if mode == "layernorm":
                        hidden = hidden + m.hidden_norm.bias
                    act = reference_norm(F.silu(hidden), mode)
                    expected = (m.out(act), m.gate_out(act))
                    targets = (ref, score, token, cond, time, *m.parameters())
                    weights = tuple(torch.randn_like(x) for x in expected)
                    expected_grads = torch.autograd.grad(expected, targets, weights)
                    for count in (None, 3):
                        per_sample = sample_part if count else sample_part.repeat_interleave(3, 0)
                        actual = m(ref, score, per_sample, token, tokens_per_image=count, return_gate=True)
                        torch.testing.assert_close(actual, expected)
                        grads = torch.autograd.grad(actual, targets, weights, retain_graph=count is None)
                        torch.testing.assert_close(grads, expected_grads)

    def test_fusion_only_when_activation_is_unmodified(self):
        ref, score, per_sample, token = (torch.randn(6, 8), torch.randn(6, 4),
                                         torch.randn(2, 12), torch.randn(6, 8))
        for options, can_fuse in (({}, True), ({"input_norm": "layernorm"}, True),
                                  ({"hidden_norm": "layernorm"}, False), ({"post_act_norm": "rmsnorm"}, False)):
            m = router.RoutingCorrector(8, 4, 12, use_token_input=True, **options)
            with mock.patch.object(router, "_can_use_triton_ops", return_value=True), \
                    mock.patch.object(router, "fused_corrector_silu", return_value=torch.zeros(6, 12)) as fused:
                actual = m(ref, score, per_sample, token, tokens_per_image=3)
            self.assertEqual(fused.called, can_fuse)
            if not can_fuse:
                summed = m.reference_proj(ref) + m.score_proj(score) + per_sample.repeat_interleave(3, 0)
                hidden = reference_norm(summed + m.token_proj(token), options.get("hidden_norm", "none"))
                torch.testing.assert_close(actual, m.out(reference_norm(F.silu(hidden), m.post_act_norm)))

    def test_zero_and_constant_features_remain_finite(self):
        for mode in ("layernorm", "rmsnorm"):
            m = router.RoutingCorrector(8, 4, 256, hidden_norm=mode, post_act_norm=mode)
            for value in (0., 3.):
                for dtype in (torch.float32, torch.bfloat16):
                    m.zero_grad(set_to_none=True)
                    x = torch.full((4, 256), value, dtype=dtype, requires_grad=True)
                    with torch.autocast("cpu", torch.bfloat16, enabled=dtype == torch.bfloat16):
                        act = m._activate(x)
                    act.backward(torch.randn_like(act))
                    for t in (act, x.grad, *(p.grad for p in m.hidden_norm.parameters())):
                        self.assertTrue(torch.isfinite(t).all())
                    if mode == "layernorm" or value == 0:
                        self.assertEqual(act.count_nonzero().item(), 0)

    def test_rmsnorm_without_native_kernel(self):
        x = torch.randn(5, 16, dtype=torch.bfloat16, requires_grad=True)
        with mock.patch.object(router, "F", SimpleNamespace()):
            actual = router._corrector_norm(x, "rmsnorm")
            m = router.RoutingCorrector(8, 4, 16, hidden_norm="rmsnorm")
            m.reset_parameters(torch.Generator().manual_seed(5))
            self.assertEqual(set(m.hidden_norm.state_dict()), {"weight"})
            scaled = m.hidden_norm(x)
            torch.testing.assert_close(scaled, actual.to(scaled.dtype))
            scaled.sum().backward()
            self.assertTrue(m.hidden_norm.weight.grad.isfinite().all())
        self.assertEqual(actual.dtype, x.dtype)
        torch.testing.assert_close(actual, reference_norm(x.float(), "rmsnorm").to(x.dtype))
        actual.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_delta_sigma_normalized_once_for_the_batch_and_log_gap_unchanged(self):
        gaps = torch.tensor([0., 1., 4., 5., 10., 20., 50.])
        for mode in ("none", "layernorm", "rmsnorm"):
            for time_mode in ("delta_sigma", "log_gap"):
                # Isolate the time branch. All blocks must reuse the same prepared tensor.
                model = h.build_clean_corr(dict(
                    reference_time_mode=time_mode, input_norm=mode,
                    use_reference_embedding=False, use_condition_input=False,
                ))
                cond = torch.randn(len(gaps), model.pos_embed.shape[-1])
                ref = (torch.randn(len(gaps), 4, 8, 8), gaps / 1000, gaps > 0, None)
                if time_mode == "delta_sigma":
                    raw = router.TimestepEmbedder.timestep_embedding(gaps, dim=cond.shape[-1])
                    expected = reference_norm(raw, mode)
                else:
                    u = torch.log1p(gaps)
                    pos = router.TimestepEmbedder.timestep_embedding(u * 4, dim=64, max_period=100)
                    expected = torch.cat([pos, torch.stack([gaps / 1000, u / torch.log(torch.tensor(1001.))], 1)], 1)
                with mock.patch.object(router, "_corrector_norm", wraps=router._corrector_norm) as norm:
                    ctx = model._corr_context(ref, cond, torch.zeros_like(gaps))
                    time = ctx["reference_sigma_embed"]
                    torch.testing.assert_close(time, expected)
                    for block in model.moe_blocks():
                        m = block.corrector
                        self.assertTrue(torch.equal(m.sample_hidden(cond, time), m.reference_sigma_proj(time)))
                    self.assertEqual(norm.call_count, int(time_mode == "delta_sigma" and mode != "none"))

    def test_reference_normalized_once_before_prestaging(self):
        x, t, labels, z, _, sigma = make_batch()
        for mode in ("layernorm", "rmsnorm"):
            model = tiny_model(stem("B", False), corr_overrides={"input_norm": mode})
            condition = torch.randn(len(x), model.pos_embed.shape[-1])
            ref = z, sigma + 0.02, labels != 1000, sigma
            expected = reference_norm(model.x_embedder(z) + model.pos_embed, mode)
            for y in (labels, labels.clamp_max(9)):
                part = router.build_label_partition(y, uncond_label=1000)
                # Drive only the cache eligibility check as CUDA. All tensors stay on CPU.
                with mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True), \
                        mock.patch.object(torch, "is_autocast_enabled", return_value=True), \
                        mock.patch.object(torch, "get_autocast_dtype", return_value=torch.bfloat16):
                    ctx = model._corr_context(ref, condition, t, partition=part)
                torch.testing.assert_close(ctx["reference_embed"], expected, atol=1e-6, rtol=1e-5)
                idx, staged = ctx["conditional_reference"]
                selected = ctx["reference_embed"][y != 1000].flatten(0, 1)
                self.assertTrue(torch.equal(staged, selected.bfloat16()))
                uncached = model._corr_context(ref, condition, t)
                self.assertTrue(torch.equal(ctx["reference_embed"], uncached["reference_embed"]))
                scores = torch.randn(len(staged), 12)
                seq = expected.shape[1]
                for block in model.moe_blocks():
                    def correct(context):
                        return block._correction_for_images(scores, idx, seq, context, all_cond=part.all_cond)

                    # Forward hooks disable prestaging, so spy on the linear call instead.
                    proj = block.corrector.reference_proj
                    with torch.autocast("cpu", torch.bfloat16), \
                            mock.patch.object(proj, "forward", wraps=proj.forward) as spy:
                        cached, ordinary = correct(ctx), correct(uncached)
                    self.assertIs(spy.call_args_list[0].args[0], staged)
                    self.assertTrue(torch.equal(spy.call_args_list[1].args[0], selected))
                    self.assertTrue(torch.equal(cached, ordinary))

    def test_reference_detach_and_depthwise_convolution(self):
        inputs = make_batch()
        for detach in (True, False):
            for dwconv in (True, False):
                with self.subTest(detach=detach, dwconv=dwconv):
                    model = tiny_model(stem("B", False), corr_overrides=dict(
                        detach_inputs=detach, use_reference_dwconv=dwconv))
                    if dwconv:
                        with torch.no_grad():
                            model.corr_ref_dwconv.weight.fill_(0.05)
                    x, t, _, z, _, sigma = inputs
                    patch = model.x_embedder(z)
                    expected = patch + model.pos_embed
                    if dwconv:
                        grid = patch.transpose(1, 2).reshape(len(x), -1, 4, 4)
                        expected = patch + model.corr_ref_dwconv(grid).flatten(2).transpose(1, 2) + model.pos_embed
                    ctx = model._corr_context((z, sigma, sigma > 0, sigma), torch.zeros_like(patch[:, 0]), t)
                    torch.testing.assert_close(ctx["reference_embed"], reference_norm(expected, "layernorm"))
                    self.assertEqual(ctx["reference_embed"].requires_grad, dwconv or not detach)
                    deltas = capture_corrector_deltas(model, *inputs)
                    sum(d.square().mean() for d in deltas).backward()
                    grad = model.x_embedder.proj.weight.grad
                    if detach:
                        self.assertIsNone(grad)
                    else:
                        self.assertGreater(grad.abs().max().item(), 0)
                    if dwconv:
                        self.assertGreater(model.corr_ref_dwconv.weight.grad.abs().max().item(), 0)

    def test_masked_reference_keeps_zero_gradient(self):
        model = tiny_model(stem("B", True), corr_overrides={
            "use_reference_embedding": False, "reference_time_mode": "sigma_ref",
        })
        x, t, _, z, _, sigma = make_batch()
        condition = torch.zeros(len(x), model.pos_embed.shape[-1])
        with mock.patch.object(router, "_corrector_norm", side_effect=AssertionError("masked reference")):
            model._corr_context((z, sigma, sigma > 0, sigma), condition, t)
        training_step(model)
        for block in model.moe_blocks():
            projection = block.corrector.reference_proj
            self.assertEqual(projection.weight.grad.count_nonzero().item(), 0)
            self.assertGreater(projection.bias.grad.abs().max().item(), 0)

    def test_corrector_batch_limit_only_corrects_no_grad_prefix(self):
        model = tiny_model(stem("B", True))
        block = model.moe_blocks()[0]
        hidden = torch.randn(4, h.SEQ_LEN, block.hidden_size)
        x, t, _, z, _, sigma = make_batch()
        ctx = model._corr_context((z[:2], sigma[:2] + 0.01, sigma[:2] > 0, None),
                                  torch.randn(2, block.hidden_size), t[:2])
        limited = dict(ctx, corrector_batch_limit=2)
        for labels in (torch.tensor([1000, 1000, 1, 2]), torch.tensor([0, 1000, 1, 2]), torch.arange(4)):
            block.set_corr_context(limited)
            with self.assertRaisesRegex(RuntimeError, "no-grad"):
                block.compute_router(hidden, labels)
            with torch.no_grad():
                merged = block.compute_router(hidden, labels)
                block.set_corr_context(ctx)
                prefix = block.compute_router(hidden[:2], labels[:2])
                block.set_corr_context(None)
                suffix = block.compute_router(hidden[2:], labels[2:])
                for i in (0, 1):
                    torch.testing.assert_close(merged[i], torch.cat([prefix[i], suffix[i]]))

    def test_two_rank_ddp_with_one_unconditional_rank(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "test") as tmp:
            init = (Path(tmp) / "init").as_uri()
            torch.multiprocessing.spawn(_ddp_worker, args=(init, stem("B", True)), nprocs=2, join=True)

    def test_all_four_combinations_at_full_depth(self):
        for scale, token, _ in ARMS:
            with self.subTest(scale=scale, token=token):
                name = stem(scale, token)
                model = tiny_model(name, full_depth=True)
                self.assertEqual(len(model.moe_blocks()), 12 if scale == "L" else 6)
                for labels in ((0, 1000, 2, 3), (1000, 1000)):
                    model.zero_grad(set_to_none=True)
                    self.assertTrue(training_step(model, labels=labels).isfinite().all())
                    for key, p in model.named_parameters():
                        if p.requires_grad:
                            self.assertIsNotNone(p.grad, key)
                            self.assertTrue(p.grad.isfinite().all(), key)
                    for block in model.moe_blocks():
                        m = block.corrector
                        self.assertTrue(block.detach_inputs)
                        self.assertEqual(m.token_proj is not None, token)
                        self.assertEqual((m.input_norm, m.post_act_norm), ("layernorm", "layernorm"))
                        self.assertIsInstance(m.hidden_norm, torch.nn.LayerNorm)
                        self.assertTrue(m.hidden_norm.elementwise_affine)
                        if labels[0] == 1000:
                            for key, p in m.named_parameters():
                                self.assertEqual(p.grad.count_nonzero().item(), 0, key)
                        else:
                            for p in m.hidden_norm.parameters():
                                self.assertGreater(p.grad.abs().max().item(), 0.)
                        for proj in (m.reference_proj, m.reference_sigma_proj, m.score_proj,
                                     m.condition_proj, m.token_proj):
                            if proj is not None:
                                active = labels[0] != 1000 and proj not in (m.score_proj, m.condition_proj)
                                self.assertEqual(bool(proj.weight.grad.count_nonzero()), active)
                model.eval()
                x, t, y, z, _, sigma = make_batch()
                with torch.no_grad():
                    for kwargs in ({}, dict(corr_reference_x0=z, corr_reference_sigma=sigma + 0.01)):
                        self.assertTrue(model(x, t, y, **kwargs).isfinite().all())


class TwoNodeSettingsTests(unittest.TestCase):
    def test_ssh_only_forwards_distributed_options(self):
        options = {
            "NCCL_DEBUG": "INFO", "TORCH_NCCL_TRACE_BUFFER_SIZE": "2048",
            "TORCH_FR_DUMP_TEMP_FILE": "/repo/logs/test 'dir/rank_", "PROMOE_DATALOADER_TIMEOUT_SEC": "47.5",
            "PROMOE_DIST_TIMEOUT_SEC": "2100", "PROMOE_DDP_BUCKET_CAP_MB": "32",
        }
        env = dict(options, CUDA_VISIBLE_DEVICES="1", TORCH_OTHER="private", PROMOE_GPU_IDS_OVERRIDE="1")
        cmd = two_node.ssh_command("peer", "/repo", "wrapper.sh", "node0", 29600, "s", env)
        args = shlex.split(cmd[-1])
        remote = dict(arg.split("=", 1) for arg in args[5:-2])
        self.assertEqual({k: remote[k] for k in env if k in remote}, options)

    def test_defaults_dump_paths_and_manual_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(REPO_ROOT=tmp, CONFIG="configs/run.yaml", PROMOE_SESSION_ID="../manual/one")
            defaults = {
                "PROMOE_DIST_TIMEOUT_SEC": "1800", "PROMOE_DATALOADER_TIMEOUT_SEC": "600",
                "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1", "TORCH_NCCL_DUMP_ON_TIMEOUT": "1",
                "TORCH_NCCL_TRACE_BUFFER_SIZE": "10000", "TORCH_NCCL_ENABLE_MONITORING": "1",
                "NCCL_DEBUG": "WARN",
            }
            for rank in (0, 1):
                values = control.launcher_env(env, rank, "1,3,5,7")
                self.assertEqual({k: values[k] for k in defaults}, defaults)
                for key in ("NCCL_IB_TIMEOUT", "NCCL_IB_RETRY_CNT", "TORCH_NCCL_BLOCKING_WAIT"):
                    self.assertNotIn(key, values)
                prefix = Path(values["TORCH_FR_DUMP_TEMP_FILE"])
                self.assertEqual(prefix.parent, Path(tmp).resolve() / "logs")
                self.assertTrue(prefix.parent.is_dir())
                self.assertRegex(prefix.name, rf"^nccl_fr_.+_node{rank}_rank_$")
            self.assertNotIn("NCCL_DEBUG", env)
            overrides = dict.fromkeys(defaults, "0")
            overrides.update(PROMOE_DIST_TIMEOUT_SEC="7200", NCCL_DEBUG="INFO",
                             TORCH_FR_DUMP_TEMP_FILE=str(Path(tmp) / "logs" / "custom_"))
            result = control.launcher_env({**env, **overrides}, 0, "0,1,2,3")
            self.assertEqual({k: result[k] for k in overrides}, overrides)

    def test_verify_compares_effective_timeouts_and_bucket_before_claim(self):
        meta = dict(config_sha256="sha", yaml_gpu_count="8", resume="0", pin_resume="0", gate="", git_head="rev")
        defaults = dict(dist_timeout=1800, ddp_bucket_cap_mb=100, dataloader_timeout=600.)
        for env, expected in (
            ({}, defaults),
            (dict(PROMOE_DIST_TIMEOUT_SEC="3000", PROMOE_DDP_BUCKET_CAP_MB="025",
                  PROMOE_DATALOADER_TIMEOUT_SEC="0.5"),
             dict(dist_timeout=3000, ddp_bucket_cap_mb=25, dataloader_timeout=.5)),
        ):
            for mismatch in defaults:
                sup = mock.Mock()
                with mock.patch.object(control.Pipeline, "action", return_value=meta):
                    pipe = control.Pipeline(sup, dict(env, REPO_ROOT=str(ROOT)))
                link = mock.Mock(session="sid")

                def peer(kind, values):
                    self.assertEqual(kind, "VERIFY")
                    self.assertEqual({k: values[k] for k in expected}, expected)
                    return {**values, mismatch: 999}

                link.exchange.side_effect = peer
                with self.assertRaisesRegex(control.Aborted, "mismatch"):
                    pipe.run(link, 1, "node0", 29000, "key", None)
                sup.claim.assert_not_called()

    def test_loader_timeout_default_zero_workers_and_invalid_values(self):
        key = "PROMOE_DATALOADER_TIMEOUT_SEC"
        runtime = SimpleNamespace(launcher="torchrun")

        def options(workers):
            return train._training_dataloader_kwargs(SimpleNamespace(img_num_workers=workers, prefetch_factor=2), runtime)

        with mock.patch.dict(os.environ):
            os.environ.pop(key, None)
            self.assertNotIn("timeout", options(8))
            os.environ[key] = "0"
            self.assertNotIn("timeout", options(8))
            os.environ[key] = "45.25"
            self.assertNotIn("timeout", options(0))
            self.assertEqual(options(8)["timeout"], 45.25)
            self.assertEqual(options(8)["multiprocessing_context"], "spawn")
            for value in ("nan", "inf", "-inf", "-1", "bad", ""):
                os.environ[key] = value
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, key):
                    options(8)


class ExperimentContractTests(unittest.TestCase):
    def test_only_declared_config_changes_and_output_guard(self):
        for scale, token, _ in ARMS:
            name = stem(scale, token)
            with self.subTest(stem=name):
                got = load_yaml(name)
                expected = load_yaml(f"{scale}_{BASE}_token_delta_sigma")
                expected["save_ckpt_interval"] = 10000
                if scale == "L":
                    expected.update(gpu_ids=list(range(8)), img_num_workers=8)
                key = f"DiT_{scale}_config"
                expected[key]["corr_router_config"].update(**LN3, use_token_input=token)
                self.assertEqual(got, expected)
                self.assertEqual(got["latent_data_path"], EXPECTED_LATENT_PATH)
                self.assertEqual(got["img_num_workers"], 8 if scale == "L" else 16)
                self.assertEqual(got["gpu_ids"], list(range(8 if scale == "L" else 4)))
                self.assertEqual(got["total_train_batch_size"], 256)
                self.assertEqual(got["model_name"], f"ProMoE_TC_{scale}_clean_route_corr_router")
                self.assertEqual(train.model_dict[got["model_name"]], (h.clean_corr.DiT, key))
                self.assertEqual(sample.model_dict[got["model_name"]], train.model_dict[got["model_name"]])
                self.assertFalse(got[key]["qk_norm"])
                corr = router.parse_corr_router_config(got[key]["corr_router_config"])
                self.assertTrue(corr["detach_inputs"])
                self.assertFalse(corr["use_score_input"] or corr["use_condition_input"])
                self.assertEqual(corr["reference_time_mode"], "delta_sigma")
                guard = subprocess.run(
                    [sys.executable, "-B", "scripts/check_output_dir.py", "--config", f"configs/004_ProMoE_{name}.yaml"],
                    cwd=ROOT, check=True, capture_output=True, text=True,
                )
                self.assertIn("RESULT        : OK", guard.stdout)

    def test_launch_table_semantic_scripts_and_descriptions(self):
        folder = ROOT / RUNS
        text = (folder / "commands.md").read_text()
        self.assertNotIn("`", text)
        blocks = [block.splitlines() for block in text.strip().split("\n\n")]
        self.assertEqual(len(blocks), 2)
        stop_header, stop_sep, *stop_rows = blocks[0]
        self.assertEqual(stop_header, "| 可停止实验 | 当前进度 | 建议操作 | 可停止原因 |")
        self.assertEqual(stop_sep, "|---|---|---|---|")
        self.assertGreaterEqual(len(stop_rows), 1)
        for row in stop_rows:
            cols = [v.strip() for v in row.strip("|").split("|")]
            self.assertEqual(len(cols), 4)
            self.assertTrue(all(cols))
            self.assertTrue((ROOT / "configs" / f"004_ProMoE_{cols[0]}.yaml").is_file(), cols[0])
        header, separator, *rows = blocks[1]
        self.assertEqual(header, "| 实验描述 | git分支 | 启动命令 | 输出位置 |")
        self.assertEqual(separator, "|---|---|---|---|")
        self.assertEqual(len(rows), len(ARMS))
        for n, (scale, token, scope) in enumerate(ARMS, 1):
            name = stem(scale, token)
            config = f"configs/004_ProMoE_{name}.yaml"
            model = f"ProMoE_TC_{scale}_clean_route_corr_router"
            semantic = f"scripts/corr_router/run_{name}_train_sample_eval.sh"
            wrapper = RUNS / f"{name}.sh"
            output = f"outputs/{model}/004_ProMoE_{name}/"
            command = f"bash {wrapper}"
            if scope:
                command = f"PROMOE_JOB_SCOPE={scope} {command} --auto"
            with self.subTest(name=name):
                desc, branch, launch, bucket = (v.strip() for v in rows[n - 1].strip("|").split("|"))
                self.assertTrue(desc.startswith(f"P{n} "))
                self.assertEqual((branch, launch, bucket), ("repa", command, output))
                for path in (ROOT / semantic, ROOT / wrapper):
                    self.assertTrue(os.access(path, os.X_OK))
                    subprocess.run(["bash", "-n", str(path)], check=True)
                script = (ROOT / semantic).read_text()
                self.assertIn(f'CONFIG="{config}"', script)
                self.assertIn(f'LOG="${{REPO_ROOT}}/logs/log_{name}_train_sample_eval.log"', script)
                entry = (ROOT / wrapper).read_text()
                self.assertIn(f'exec bash "${{REPO_ROOT}}/{semantic}"', entry)
                note = (folder / f"{name}-describe.txt").read_text()
                for label in (name, config, model, output, "LayerNorm", "save_ckpt_interval: 10000",
                              "相对步距编码", "可学习缩放和偏置", "无仿射"):
                    self.assertIn(label, note)
                if scope:
                    self.assertIn('CFG1_300K_FID_GATE_LIMIT="14.29"', script)
                    self.assertIn('source "${SCRIPT_DIR}/_L_corr_router_train_sample_eval.sh"', script)
                    self.assertIn("GPUs needed: 8 (2 nodes x 4 local GPUs)", entry)
                    self.assertIn("export PROMOE_TWO_NODE_MODE=1 PROMOE_NNODES=2", entry)
                    self.assertTrue(entry.rstrip().endswith('"$@"'))
                    for label in (scope, "2×4", "14.29", "NCCL", "30 分钟"):
                        self.assertIn(label, note)
                else:
                    self.assertNotIn("CFG1_300K_FID_GATE_LIMIT", script)
                    self.assertIn('source "${SCRIPT_DIR}/_reference_dropout_train_sample_eval.sh"', script)
                    self.assertIn("GPUs needed: 4", entry)
                    self.assertIn("promoe_claim_gpus 4", entry)
                    self.assertIn("30.86", note)
                    self.assertIn("9.73", note)


if __name__ == "__main__":
    unittest.main()
