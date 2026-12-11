"""CPU and offline validation of the eager training fast paths."""

import copy
import gc
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import weakref

import torch
import torch.nn.functional as F
from torch import nn

from models import moe_grouped_gemm as mgg
from models import triton_dit_kernels as dit
from models import triton_grouped_gemm as gemm
from models import triton_moe_bridge as bridge
from models import triton_router_ops as router_ops
from models.modules import MoeMLP, adaln_modulate


class TrainingFastPathTests(unittest.TestCase):
    def test_host_threads_and_rng(self):
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
        from utils import configure_training_threads, init_training_loader_worker, sample_preencoded_latents

        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch("utils.os.cpu_count", return_value=48),
            mock.patch.object(torch, "set_num_threads") as set_threads,
        ):
            configure_training_threads(4)
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "4")
            self.assertEqual(os.environ["MKL_NUM_THREADS"], "4")
            set_threads.assert_called_once_with(4)
            init_training_loader_worker(0)
            set_threads.assert_called_with(1)
        with (
            mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "3"}, clear=True),
            mock.patch.object(torch, "set_num_threads") as set_threads,
        ):
            configure_training_threads(4)
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "2")
            self.assertEqual(os.environ["MKL_NUM_THREADS"], "3")
            set_threads.assert_not_called()

        parameters = torch.linspace(-32, 23, 48).reshape(2, 6, 2, 2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73)
            old = DiagonalGaussianDistribution(parameters).sample()
            old_noise = torch.randn_like(old)
            old_rng = torch.get_rng_state()
            torch.manual_seed(73)
            actual = sample_preencoded_latents(parameters)
            torch.testing.assert_close(actual, old, rtol=0, atol=0)
            torch.testing.assert_close(torch.randn_like(actual), old_noise, rtol=0, atol=0)
            self.assertTrue(torch.equal(torch.get_rng_state(), old_rng))

    def test_batched_metrics_keep_monitor_loss_without_duplicate_logging(self):
        import train
        import train_with_MoS_repa
        import train_with_mae
        import train_with_repa
        from utils import TrainingMonitor, training_loss_scalars

        metrics = {"loss": torch.tensor(2.), "total_loss": torch.tensor(3.), "mse_loss": torch.tensor(2.)}
        with mock.patch.object(torch, "stack", wraps=torch.stack) as stack:
            snapshot = training_loss_scalars(metrics)
            self.assertEqual(snapshot["loss"], 2.0)
            for entry in (train, train_with_MoS_repa, train_with_mae, train_with_repa):
                with self.subTest(entry=entry.__name__):
                    self.assertEqual(
                        entry.format_loss_log(1, 10, snapshot),
                        "epoch 1-step 10 mse_loss: 2.0000 total_loss: 3.0000",
                    )
                    writer = mock.Mock()
                    entry.write_loss_dict_to_tensorboard(writer, snapshot, 10)
                    self.assertEqual(writer.add_scalar.call_args_list, [
                        mock.call("Loss/train", 3.0, 10),
                        mock.call("Loss/total_loss", 3.0, 10),
                        mock.call("Loss/mse_loss", 2.0, 10),
                    ])
            stack.assert_called_once()

        writer = mock.Mock()
        monitor = TrainingMonitor(nn.Identity(), writer=writer, log_every=10, capture_grads=False)
        self.addCleanup(monitor.close)
        monitor.on_step(9, losses={"loss": torch.tensor(1.)})
        monitor.on_step(10, losses=snapshot)
        writer.add_scalar.assert_any_call("monitor/loss_ema/loss", 1.05, 10)

    def test_clip_in_optimizer_matches_eager_for_finite_and_nonfinite_norms(self):
        from train import _step_with_clipped_grad

        class CpuAdamWWithScale(torch.optim.AdamW):
            @torch.no_grad()
            def step(self):
                if hasattr(self, "grad_scale"):
                    scale = self.grad_scale
                    for p in self.param_groups[0]["params"]:
                        if p.grad is not None:
                            p.grad.div_(scale.reshape(()))
                    del self.grad_scale
                    try:
                        return super().step()
                    finally:
                        self.grad_scale = scale
                return super().step()

        for value in (0., 0.25, 2., float("inf"), float("nan")):
            with self.subTest(value=value):
                expected = nn.Parameter(torch.tensor([0.25, -0.5, 1.]))
                actual = nn.Parameter(expected.detach().clone())
                eager = torch.optim.AdamW([expected], lr=0.01)
                fused = CpuAdamWWithScale([actual], lr=0.01)
                for p in (expected, actual):
                    p.grad = torch.tensor([value, -value, value / 3])
                want = _step_with_clipped_grad(eager, torch.amp.GradScaler("cpu", enabled=False), (expected,), 1.0, fused=False)
                got = _step_with_clipped_grad(fused, torch.amp.GradScaler("cpu", enabled=False), (actual,), 1.0, fused=True)
                self.assertFalse(hasattr(fused, "grad_scale"))
                torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)
                torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7, equal_nan=True)
                for name, value in fused.state[actual].items():
                    torch.testing.assert_close(value, eager.state[expected][name], rtol=1e-6, atol=1e-7, equal_nan=True)

        actual.grad = torch.ones_like(actual)
        with mock.patch.object(fused, "step", side_effect=RuntimeError("failed update")):
            with self.assertRaisesRegex(RuntimeError, "failed update"):
                _step_with_clipped_grad(fused, torch.amp.GradScaler("cpu", enabled=False), (actual,), 1.0, fused=True)
        self.assertFalse(hasattr(fused, "grad_scale"))

    def test_expert_eligibility_scope_observes_new_hooks(self):
        experts = nn.ModuleList(MoeMLP(16, 32) for _ in range(4))
        device = torch.device("cpu")
        with (
            mock.patch.object(mgg._HOMOGENEOUS_LOCAL, "step", {}, create=True),
            mock.patch.object(mgg, "_validate_homogeneous_experts", wraps=mgg._validate_homogeneous_experts) as check,
        ):
            self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, device))
            self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, device))
            check.assert_called_once()
            hook = experts[2].up_proj.register_forward_hook(lambda *_: None)
            try:
                self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(experts, device))
            finally:
                hook.remove()
            self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, device))
            activation = experts[1].act_fn
            experts[1].act_fn = nn.ReLU()
            self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(experts, device))
            experts[1].act_fn = activation
            self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, device))
            activation.approximate = "none"
            self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(experts, device))
            activation.approximate = "tanh"
            self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, device))
            self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(nn.ModuleList([nn.Identity()]), device))

    def test_expert_eligibility_scope_observes_activation_overrides_and_bias_changes(self):
        experts = nn.ModuleList(MoeMLP(16, 16) for _ in range(2))
        device = torch.device("cpu")
        with mock.patch.object(mgg._HOMOGENEOUS_LOCAL, "step", {}, create=True):
            self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, device))
            with mock.patch.object(experts[1].act_fn, "forward", side_effect=lambda x: x):
                self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(experts, device))
                self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(nn.ModuleList(experts), device))
            self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, device))
            for projection in (experts[1].up_proj, experts[1].down_proj):
                with mock.patch.object(projection, "bias", None):
                    self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(experts, device))
                self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, device))

    def test_sort_boundaries_cache_respects_modes_and_clear(self):
        ids = torch.tensor([0, 0, 2, 2], dtype=torch.uint8)
        expected = torch.tensor([2, 2, 4], dtype=torch.int32)
        arange = torch.arange

        def cpu_arange(*args, device, **kwargs):
            self.assertEqual(device.type, "cuda")
            return arange(*args, **kwargs)

        with (
            mock.patch.object(mgg, "_SORT_BOUNDARIES", {}),
            mock.patch.object(torch.Tensor, "device", new_callable=mock.PropertyMock,
                              return_value=torch.device("cuda", 0)),
            mock.patch.object(torch, "arange", side_effect=cpu_arange) as allocate,
            mock.patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=1)) as stream,
        ):
            for _ in range(2):
                result = mgg._compute_unpadded_group_offs(ids, 3)
            self.assertEqual(result.tolist(), expected.tolist())
            allocate.assert_called_once()
            self.assertEqual(len(mgg._SORT_BOUNDARIES), 1)

            for owner, name, value in (
                (mgg, "_is_plain_cacheable_tensor", False),
                (mgg, "_ARE_FUNCTORCH_TRANSFORMS_ACTIVE", True),
                (mgg, "_IS_TORCH_FUNCTION_MODE_ENABLED", True),
                (mgg, "_get_current_dispatch_mode", object()),
                (torch.jit, "is_tracing", True),
            ):
                with self.subTest(guard=name), mock.patch.object(owner, name, return_value=value):
                    stream.reset_mock()
                    allocate.reset_mock()
                    self.assertEqual(mgg._compute_unpadded_group_offs(ids, 3).tolist(), expected.tolist())
                    stream.assert_not_called()
                    allocate.assert_called_once()
            mgg.clear_capability_cache()
            self.assertEqual(mgg._SORT_BOUNDARIES, {})

    def test_fused_clean_teacher_dispatches_prefix_only(self):
        from models.models_ProMoE_TC import _moe_runtime_state
        from test import test_models_ProMoE_TC_corr_router as h

        moe = h.build_clean_corr(align_lam=5e-4).blocks[-1].mlp
        moe.keep_cosines = True
        labels = torch.tensor([1, 1000, 2, 1000, 3, 4])
        hidden = torch.randn(6, 7, moe.hidden_size)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            moe.set_phase("teacher", teacher_batch_offset=2, record_diagnostics=True)
            expected, _ = moe(hidden, labels)
            teacher = dict(moe._teacher)
            moe.set_phase("teacher", teacher_batch_offset=2, record_diagnostics=True)
            with (
                mock.patch.dict(_moe_runtime_state(moe), {"teacher_prefix": True}),
                mock.patch.object(moe, "_dispatch_experts", wraps=moe._dispatch_experts) as dispatch,
            ):
                actual, _ = moe(hidden, labels)
            self.assertEqual(dispatch.call_args.args[0].shape[0], 2)
            torch.testing.assert_close(actual, expected[:2], rtol=0, atol=0)
            for name, value in teacher.items():
                if value is None:
                    self.assertIsNone(moe._teacher[name])
                else:
                    torch.testing.assert_close(value, moe._teacher[name], rtol=0, atol=0, msg=name)

    def test_shared_silu_preserves_separate_backward_rounding_and_hooks(self):
        from models.modules import modulation_from_condition

        torch.manual_seed(9)
        modules = nn.ModuleList(nn.Sequential(nn.SiLU(), nn.Linear(13, 8)) for _ in range(3))
        c = torch.randn(4, 13, requires_grad=True)
        shared = (F.silu(c.detach()), c._version)
        eager = sum(layer(c).square().sum() for layer in modules)
        fast = sum(modulation_from_condition(layer, c, shared).square().sum() for layer in modules)
        torch.testing.assert_close(fast, eager, rtol=0, atol=0)
        inputs = (c, *modules.parameters())
        for a, b in zip(torch.autograd.grad(fast, inputs), torch.autograd.grad(eager, inputs)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        seen = []
        handle = modules[0][1].register_forward_pre_hook(lambda *_: seen.append(1))
        try:
            with mock.patch("models.modules._SharedSiluValue.apply", side_effect=AssertionError("bypassed hook")):
                modulation_from_condition(modules[0], c, shared)
        finally:
            handle.remove()
        self.assertEqual(seen, [1])

    def test_modulation_silu_precompute_respects_execution_modes(self):
        from models import modules

        c = torch.linspace(-1, 1, 12).view(3, 4).requires_grad_()
        with mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True):
            value, version = modules.precompute_modulation_silu(c)
            torch.testing.assert_close(value, F.silu(c), rtol=0, atol=0)
            self.assertFalse(value.requires_grad)
            self.assertEqual(version, c._version)
            for owner, name, value in (
                (modules, "_ARE_FUNCTORCH_TRANSFORMS_ACTIVE", True),
                (modules, "_IS_FUNCTIONAL_TENSOR", True),
                (modules, "_IS_TORCH_FUNCTION_MODE_ENABLED", True),
                (modules, "_get_current_dispatch_mode", object()),
                (torch.jit, "is_tracing", True),
            ):
                with self.subTest(guard=name), mock.patch.object(owner, name, return_value=value):
                    self.assertIsNone(modules.precompute_modulation_silu(c))
            with torch.autograd.forward_ad.dual_level():
                self.assertIsNone(modules.precompute_modulation_silu(c))

    def test_shared_silu_respects_inplace_condition_and_linear_overrides(self):
        from models import modules

        first, later = (nn.Sequential(nn.SiLU(), nn.Linear(4, 4, bias=False)) for _ in range(2))

        def change_condition(_layer, args):
            args[0].fill_(2.)

        with torch.no_grad():
            later[1].weight.copy_(torch.eye(4))
        with mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True):
            with torch.inference_mode():
                c = torch.ones(2, 4)
                shared = modules.precompute_modulation_silu(c)
                handle = first.register_forward_pre_hook(change_condition)
                try:
                    modules.modulation_from_condition(first, c, shared)
                finally:
                    handle.remove()
                torch.testing.assert_close(
                    modules.modulation_from_condition(later, c, shared), later(c), rtol=0, atol=0,
                )
                self.assertIsNone(shared)

            with torch.no_grad():
                c = torch.ones(2, 4)
                shared = modules.precompute_modulation_silu(c)
                self.assertIsNotNone(shared)
                linear_forward = first[1].forward
                with mock.patch.object(first[1], "forward", side_effect=lambda x: linear_forward(x.add_(2.))):
                    torch.testing.assert_close(
                        modules.modulation_from_condition(first, c, shared), first(c), rtol=0, atol=0,
                    )
                torch.testing.assert_close(
                    modules.modulation_from_condition(later, c, shared), later(c), rtol=0, atol=0,
                )

    def test_reference_staging_cannot_reuse_an_in_flight_buffer(self):
        from models import models_ProMoE_TC_corr_router as corr

        class Buffer:
            def __init__(self, capacity):
                self.capacity = capacity

            def numel(self):
                return self.capacity

            def __getitem__(self, span):
                self.count = span.stop
                return self

            def copy_(self, source):
                self.values = source.tolist()

            def to(self, device, *, non_blocking):
                if not non_blocking:
                    raise AssertionError("staging must be asynchronous")
                return self, self.values

        event = mock.Mock()
        event.query.side_effect = (False, True)
        device = torch.device("cuda", 0)
        stream = object()
        with (
            mock.patch.object(corr._REFERENCE_INDEX_LOCAL, "slots", {}, create=True),
            mock.patch.object(torch, "empty", side_effect=lambda count, **_: Buffer(count)) as allocate,
            mock.patch.object(torch.cuda, "Event", return_value=event),
            mock.patch.object(torch.cuda, "current_stream", return_value=stream),
        ):
            first, data = corr._upload_reference_indices([2, 1, 6], device)
            self.assertEqual(data, [2, 1, 6])
            second, data = corr._upload_reference_indices([3, 5], device)
            self.assertIsNot(second, first)
            self.assertEqual(first.values, [2, 1, 6])
            self.assertEqual(data, [3, 5])
            third, data = corr._upload_reference_indices([8, 7], device)
            self.assertIs(third, first)
            self.assertEqual(data, [8, 7])
            self.assertEqual(allocate.call_count, 2)
            self.assertTrue(all(call.kwargs["pin_memory"] for call in allocate.call_args_list))
            self.assertEqual(event.record.call_args_list, [mock.call(stream), mock.call(stream)])

    def test_linear_gelu_cpu_fallback_and_scoped_cast_cache(self):
        from models import modules

        linear = nn.Linear(16, 8)
        activation = nn.GELU(approximate="tanh")
        x = torch.randn(2, 3, 16, dtype=torch.bfloat16)
        with (
            torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16),
            mock.patch.object(modules, "_check_addmm_tanh_gelu", side_effect=AssertionError("CPU probe")),
        ):
            expected = activation(linear(x))
            torch.testing.assert_close(modules.linear_tanh_gelu(linear, activation, x), expected, rtol=0, atol=0)

        with torch.no_grad(), modules.cache_linear_gelu_weights():
            first = modules._linear_gelu_parameters(linear, torch.bfloat16)
            reused = modules._linear_gelu_parameters(linear, torch.bfloat16)
            self.assertTrue(all(a is b for a, b in zip(first, reused)))
            linear.weight.add_(2)
            refreshed = modules._linear_gelu_parameters(linear, torch.bfloat16)
            self.assertIsNot(first[1], refreshed[1])
            torch.testing.assert_close(refreshed[1], linear.weight.bfloat16().T, rtol=0, atol=0)

    def test_linear_gelu_skips_empty_inputs_and_strips_switch_value(self):
        from models import modules

        linear = nn.Linear(16, 8, dtype=torch.bfloat16)
        activation = nn.GELU(approximate="tanh")
        for rows, enabled in ((0, "1"), (3, " 0 ")):
            x = torch.ones(rows, 16, dtype=torch.bfloat16)
            with (
                self.subTest(rows=rows, switch=enabled), torch.no_grad(),
                mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
                mock.patch.dict(os.environ, {"PROMOE_FUSED_ADDMM_GELU": enabled}),
                mock.patch.object(modules, "_check_addmm_tanh_gelu") as probe,
            ):
                torch.testing.assert_close(modules.linear_tanh_gelu(linear, activation, x),
                                           activation(linear(x)), rtol=0, atol=0)
                probe.assert_not_called()

    def test_linear_gelu_preserves_forward_ad_and_execution_modes(self):
        from models import modules

        linear = nn.Linear(16, 8, dtype=torch.bfloat16)
        activation = nn.GELU(approximate="tanh")
        x = torch.ones(3, 16, dtype=torch.bfloat16)
        with (
            torch.no_grad(),
            mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
            mock.patch.dict(os.environ, {"PROMOE_FUSED_ADDMM_GELU": "1"}),
            mock.patch.object(modules, "_check_addmm_tanh_gelu") as probe,
        ):
            with torch.autograd.forward_ad.dual_level():
                dual = torch.autograd.forward_ad.make_dual(x, x)
                actual = torch.autograd.forward_ad.unpack_dual(modules.linear_tanh_gelu(linear, activation, dual))
                expected = torch.autograd.forward_ad.unpack_dual(activation(linear(dual)))
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)
            for owner, name, value in (
                (modules, "_ARE_FUNCTORCH_TRANSFORMS_ACTIVE", True),
                (modules, "_IS_FUNCTIONAL_TENSOR", True),
                (modules, "_IS_TORCH_FUNCTION_MODE_ENABLED", True),
                (modules, "_get_current_dispatch_mode", object()),
                (torch.jit, "is_tracing", True),
            ):
                with self.subTest(guard=name), mock.patch.object(owner, name, return_value=value):
                    torch.testing.assert_close(modules.linear_tanh_gelu(linear, activation, x),
                                               activation(linear(x)), rtol=0, atol=0)
            probe.assert_not_called()

    def test_addmm_gelu_probe_checks_exact_inputs_and_one_ulp(self):
        from models import modules

        device = torch.device("cpu")
        for dtype in (torch.bfloat16, torch.float16):
            for approximate, ulps, supported in (
                ("tanh", 0, True), ("tanh", 1, True), ("tanh", 2, False), ("none", 0, False),
            ):
                with self.subTest(dtype=dtype, approximate=approximate, ulps=ulps):
                    def addmm(bias, x, weight_t, *, use_gelu):
                        self.assertTrue(use_gelu)
                        self.assertTrue((bias != 0).all())
                        pre = x.float() @ weight_t.float() + bias.float()
                        torch.testing.assert_close(pre, F.linear(x, weight_t.T, bias).float(), rtol=0, atol=0)
                        self.assertEqual((pre.min().item(), pre.max().item()), (-2.5, 2.5))
                        actual = F.gelu(pre, approximate=approximate).to(dtype)
                        toward = actual.new_tensor(torch.inf)
                        for _ in range(ulps):
                            actual[0, 0] = torch.nextafter(actual[0, 0], toward)
                        return actual

                    with (
                        mock.patch.object(modules, "_ADDMM_GELU_SUPPORT", {}),
                        mock.patch.object(torch.ops.aten, "_addmm_activation", side_effect=addmm) as op,
                    ):
                        self.assertIs(modules._check_addmm_tanh_gelu(device, dtype), supported)
                        self.assertIs(modules._check_addmm_tanh_gelu(device, dtype), supported)
                        op.assert_called_once()

    def test_dw_split_m_is_explicit_opt_in(self):
        device = torch.device("cuda")
        with mock.patch.dict(os.environ, clear=True):
            self.assertEqual(gemm._dw_splits(16384, device), 1)
            for setting, expected in (("", 1), ("auto", 1), ("1", 1), ("4", 4)):
                os.environ["PROMOE_TRITON_DW_SPLIT_M"] = setting
                self.assertEqual(gemm._dw_splits(16384, device), expected)

    def test_triton_version_accepts_release_suffixes(self):
        for version, expected in (
            ("", False), ("main", False), ("3", False), ("3.2.0+local", False),
            ("3.5rc1", True), ("3.5.1", True), ("v3.5.1+cuda", True), ("4.0.dev0", True),
        ):
            with self.subTest(version=version):
                self.assertIs(gemm._triton_supports_large_epilogues(version), expected)

    def test_down_projections_reject_unpaired_and_differentiable_residuals(self):
        y = torch.ones(2, 4, dtype=torch.bfloat16)
        w = torch.ones(1, 4, 4, dtype=y.dtype)
        weights = torch.ones(2)
        order = torch.arange(2)
        offs = torch.tensor([2], dtype=torch.int32)
        residual = torch.zeros(2, 4)
        gate = torch.ones(1, 4)
        for down, gate_name in (
            (lambda **kw: gemm.triton_moe_down(y, w, None, weights, order, offs, **kw), "residual_gate"),
            (lambda **kw: bridge.unpad_bias_weight_unpermute(y, None, weights, order, offs, offs, **kw), "gate"),
        ):
            for kwargs in ({"residual": residual}, {gate_name: gate}):
                with torch.no_grad(), self.assertRaisesRegex(ValueError, "provided together"):
                    down(**kwargs)
            with self.assertRaisesRegex(ValueError, "requires no gradients"):
                down(residual=residual.clone().requires_grad_(), **{gate_name: gate})
            with self.assertRaisesRegex(ValueError, "requires no gradients"):
                down(residual=residual, **{gate_name: gate.clone().requires_grad_()})

    def test_adaln_backward_without_output_gradients(self):
        self.assertEqual(dit._AdaLNModulate.backward(None, None, None), (None,) * 6)

    def test_ddp_gradient_views_and_debug_environment(self):
        from utils import training_ddp_kwargs

        root = Path(__file__).resolve().parents[1]
        for script in ("train.py", "train_with_repa.py", "train_with_MoS_repa.py", "train_with_mae.py"):
            source = (root / script).read_text()
            self.assertNotIn("TORCH_DISTRIBUTED_DEBUG", source, script)
            self.assertIn("DistributedDataParallel(model, device_ids=[gpu], **training_ddp_kwargs())", source)
        with mock.patch.dict(os.environ, {"TORCH_DISTRIBUTED_DEBUG": "INFO"}, clear=True):
            kwargs = training_ddp_kwargs()
            self.assertEqual(kwargs, {"gradient_as_bucket_view": True, "bucket_cap_mb": 100})
            self.assertEqual(os.environ["TORCH_DISTRIBUTED_DEBUG"], "INFO")
            os.environ["PROMOE_DDP_BUCKET_CAP_MB"] = "42"
            self.assertEqual(training_ddp_kwargs()["bucket_cap_mb"], 42)

        dist = torch.distributed
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
        try:
            initial = nn.Linear(8, 5)
            ref = copy.deepcopy(initial)
            ddp = nn.parallel.DistributedDataParallel(initial, **kwargs)
            fast_optim = torch.optim.AdamW(ddp.parameters(), lr=0.001)
            ref_optim = torch.optim.AdamW(ref.parameters(), lr=0.001)
            sample = torch.arange(24, dtype=torch.float32).reshape(3, 8) / 16
            for _ in range(3):
                for model, optim in ((ddp, fast_optim), (ref, ref_optim)):
                    optim.zero_grad(set_to_none=True)
                    model(sample).square().mean().backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1)
                    optim.step()
                for a, b in zip(ddp.module.parameters(), ref.parameters()):
                    self.assertIsNotNone(a.grad._base)
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
        finally:
            dist.destroy_process_group()

    def test_cached_ema_reuses_lists_and_tracks_live_slots(self):
        from train import update_ema
        from test.test_stage1_zero_sync_accel import _legacy_update_ema

        model = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 3))
        model.register_buffer("counter", torch.arange(3))
        ema = copy.deepcopy(model).requires_grad_(False)
        ref = copy.deepcopy(ema)
        update_ema(ema, model)
        _legacy_update_ema(ref, model)
        with (
            mock.patch.object(ema, "named_parameters", side_effect=AssertionError("rebuilt EMA names")),
            mock.patch.object(model, "named_buffers", side_effect=AssertionError("rebuilt buffer names")),
            mock.patch.object(torch, "_foreach_lerp_", wraps=torch._foreach_lerp_) as lerp,
        ):
            for i in range(2):
                model[0].weight.data = torch.full_like(model[0].weight, i + 4)
                model.counter.add_(2)
                update_ema(ema, model, decay=0.75)
            self.assertIs(lerp.call_args_list[0].args[0], lerp.call_args_list[1].args[0])
        # Reproduce the two steps on the reference with uncached name lookup.
        for i in range(2):
            model[0].weight.data.fill_(i + 4)
            _legacy_update_ema(ref, model, decay=0.75)
        for name, value in ema.state_dict().items():
            torch.testing.assert_close(value, ref.state_dict()[name], rtol=1e-6, atol=1e-7)

        model[0].weight = nn.Parameter(torch.full_like(model[0].weight, 8))
        model.counter = torch.tensor([12, 13, 14])
        model[1].double()
        ema[1].double()
        ref[1].double()
        update_ema(ema, model, decay=0.5)
        _legacy_update_ema(ref, model, decay=0.5)
        for name, value in ema.state_dict().items():
            torch.testing.assert_close(value, ref.state_dict()[name], rtol=1e-6, atol=1e-7)
        weak_model, weak_ema = weakref.ref(model), weakref.ref(ema)
        del model, ema
        gc.collect()
        self.assertIsNone(weak_model())
        self.assertIsNone(weak_ema())

    def test_teacher_tail_is_bitwise_identical_and_respects_expert_hooks(self):
        from models import (
            models_ProMoE_TC_clean_route as clean,
            models_ProMoE_TC_clean_route_corr_router as combo,
            models_ProMoE_TC_clean_route_dual_teacher as dual,
            models_ProMoE_TC_clean_route_projector as projector,
            models_ProMoE_TC_clean_route_token_corrector as token,
        )
        from test import test_models_ProMoE_TC_corr_router as h

        factories = (
            (clean.DiT, {}),
            (combo.DiT, {"corr_router_config": h.corr_config(reference_velocity_use_corrector=False)}),
            (dual.DiT, {"reference_config": {"skip_intervals": [1, 4]}}),
            (projector.DiT, {"alignment_projector_config": {"hidden_dim": 16}}),
            (token.DiT, {"token_corrector_config": {"hidden_dim": 16}}),
        )
        x, t, _, _, _ = h.batch()
        x, t = x[:4], t[:4]
        labels = torch.tensor([1, 1000, 1, 1000])
        for cls, extra in factories:
            for mode, record in (("student", True), ("student", False), ("teacher", False)):
                if mode == "teacher" and cls in (dual.DiT, projector.DiT, token.DiT):
                    continue
                with self.subTest(model=cls.__module__, contrastive=mode, diagnostics=record):
                    torch.manual_seed(42)
                    route = h.route_config(align_lam=5e-4, contrastive_source=mode)
                    if cls is dual.DiT:
                        route["estimated_align_lam"] = 5e-4
                    model = h.perturb(cls(
                        **h.MODEL_KWARGS, MoE_config=h.moe_config(), clean_route_config=route, **extra
                    )).train()
                    tail = model.blocks[-1].mlp
                    tail.keep_cosines = True
                    expert = tail.experts[0].up_proj
                    shared = tail.shared_expert.up_proj
                    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                        y, label = model.y_embedder(labels, False)
                        model._set_phase("teacher", record_diagnostics=record)
                        with (
                            mock.patch.object(expert, "forward", wraps=expert.forward) as expert_fwd,
                            mock.patch.object(shared, "forward", wraps=shared.forward) as shared_fwd,
                            mock.patch.object(tail, "compute_router", wraps=tail.compute_router) as route_pass,
                        ):
                            model._run(x, t, y, label, final_layer=False)
                        expert_fwd.assert_not_called()
                        shared_fwd.assert_not_called()
                        self.assertEqual(route_pass.call_count, int(record or mode == "teacher"))
                        fast = {
                            **tail._teacher,
                            **{k: v for k, v in vars(tail).items() if k.startswith("last_teacher_")}
                        }

                        model._set_phase("teacher", record_diagnostics=record)
                        seen = []
                        handle = expert.register_forward_pre_hook(lambda *args: seen.append(1))
                        try:
                            model._run(x, t, y, label, final_layer=False)
                        finally:
                            handle.remove()
                        self.assertTrue(seen)
                        for key, value in fast.items():
                            expected = tail._teacher[key] if key in tail._teacher else getattr(tail, key)
                            if value is None:
                                self.assertIsNone(expected, key)
                            else:
                                torch.testing.assert_close(value, expected, rtol=0, atol=0, msg=key)

    def test_teacher_tail_respects_custom_block_forward(self):
        from test import test_models_ProMoE_TC_corr_router as h

        x, t, _, _, _ = h.batch()
        for build in (h.build_clean_route, h.build_clean_corr):
            model = build(align_lam=5e-4).train()
            block = model.blocks[-1]
            standard = block.forward

            def custom(hidden, condition, labels):
                return standard(hidden, condition, labels)

            with self.subTest(model=type(model)), torch.no_grad():
                y, labels = model.y_embedder(h.LABELS, False)
                model._set_phase("teacher", record_diagnostics=False)
                with mock.patch.object(block, "forward", side_effect=custom) as forward:
                    model._run(x, t, y, labels, final_layer=False)
                forward.assert_called_once()
                self.assertEqual(forward.call_args.kwargs, {})
                self.assertIsNotNone(block.mlp._teacher)

    def test_teacher_tail_respects_instance_mlp_forward(self):
        from models import models_ProMoE_TC_clean_route as clean
        from test import test_models_ProMoE_TC_corr_router as h

        model = h.perturb(h.build_clean_route(align_lam=5e-4)).train()
        x, t, _, _, _ = h.batch(seed=7)
        block = model.blocks[-1]
        original = block.mlp.forward
        select_tail = clean.independent_teacher_tail
        log_q = []
        with torch.no_grad():
            y, labels = model.y_embedder(h.LABELS, False)
            for force_tail in (False, True):
                model._set_phase("teacher", record_diagnostics=False)
                with (
                    self.subTest(force_tail=force_tail),
                    mock.patch.object(block.mlp, "forward", side_effect=lambda hidden, labels: original(-hidden, labels))
                    as forward,
                    mock.patch.object(clean, "independent_teacher_tail",
                                      side_effect=(lambda *_: block) if force_tail else select_tail),
                ):
                    self.assertIsNone(select_tail(model.blocks, False))
                    model._run(x, t, y, labels, final_layer=False)
                    forward.assert_called_once()
                    log_q.append(block.mlp._teacher["log_q"])
        torch.testing.assert_close(*log_q, rtol=0, atol=0)

    def test_corrector_preserves_instance_forward_signature(self):
        from test import test_models_ProMoE_TC_corr_router as h

        block = h.perturb_correctors(h.build_corr()).blocks[-1].mlp
        corrector = block.corrector
        tokens, width = 3, block.hidden_size
        reference = torch.randn(2, tokens, width)
        scores = torch.randn(2 * tokens, block.num_routed_experts)
        context = {
            "reference_embed": reference,
            "condition": torch.randn(2, width),
            "reference_sigma_embed": torch.randn(2, width),
            "conditional_reference": (None, reference.flatten(0, 1).bfloat16()),
        }
        original = corrector.forward
        sample = corrector.sample_hidden(context["condition"], context["reference_sigma_embed"])
        expanded = sample.repeat_interleave(tokens, dim=0)
        expected = original(reference.flatten(0, 1), scores, expanded)

        def legacy_forward(ref, raw_scores, sample_hidden, hidden_tokens=None, *, return_gate=False):
            torch.testing.assert_close(ref, reference.flatten(0, 1), rtol=0, atol=0)
            torch.testing.assert_close(sample_hidden, expanded, rtol=0, atol=0)
            return original(ref, raw_scores, sample_hidden, hidden_tokens, return_gate=return_gate)

        with mock.patch.object(corrector, "forward", side_effect=legacy_forward) as wrapper:
            actual = block._correction_for_images(scores, None, tokens, context, all_cond=True)
        wrapper.assert_called_once()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_corrector_rejects_strided_reference_projection_for_fusion(self):
        from models import models_ProMoE_TC_corr_router as corr

        corrector = corr.RoutingCorrector(4, 3, 8)
        ref, scores, sample = torch.ones(6, 4), torch.ones(6, 3), torch.ones(2, 8)
        projected = corrector.reference_proj(ref)
        strided = torch.stack((projected, projected), dim=-1)[..., 0]
        self.assertFalse(strided.is_contiguous())
        with (
            mock.patch.object(corrector.reference_proj, "forward", return_value=strided),
            mock.patch.object(corr, "_can_use_triton_ops", return_value=True),
            mock.patch.object(corr, "fused_corrector_silu") as fused,
        ):
            actual = corrector(ref, scores, sample, tokens_per_image=3)
        fused.assert_not_called()
        hidden = (projected + corrector.score_proj(scores)).view(2, 3, 8) + sample[:, None, :]
        torch.testing.assert_close(actual, corrector.out(F.silu(hidden).view(6, 8)), rtol=0, atol=0)

    def test_expert_pack_is_direct_and_returns_cast_gradient_views(self):
        torch.manual_seed(17)
        experts = nn.ModuleList(MoeMLP(7, 9) for _ in range(3))
        for expert in experts:
            expert.up_proj.bias = expert.down_proj.bias = None
        weights = tuple(expert.up_proj.weight for expert in experts)
        reference = torch.stack(weights).to(torch.bfloat16)
        with (
            mock.patch.object(mgg, "_is_triton_interpret", return_value=True),
            mock.patch.object(torch, "stack", side_effect=AssertionError("unexpected FP32 stack")),
            mock.patch.object(torch, "_foreach_copy_", wraps=torch._foreach_copy_) as copy_,
        ):
            packed, _, _, _ = mgg._get_or_pack_expert_weights(
                experts, compute_dtype=torch.bfloat16, contiguous_b=False, device=torch.device("cpu"),
                has_up_bias=False, has_down_bias=False,
            )
        self.assertEqual(copy_.call_count, 2)
        packed = packed.transpose(-2, -1)
        torch.testing.assert_close(packed, reference, rtol=0, atol=0)
        grad = torch.randn_like(packed)
        actual = torch.autograd.grad(packed, weights, grad)
        expected = torch.autograd.grad(reference, weights, grad)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual(len({tensor.untyped_storage().data_ptr() for tensor in actual}), 1)

    def test_module_normalization_hook_and_switch_keep_eager_path(self):
        norm = nn.LayerNorm(4, elementwise_affine=False, eps=1e-6)
        x = torch.randn(2, 3, 4)
        shift, scale = torch.randn(2, 4), torch.randn(2, 4)
        handle = norm.register_forward_hook(lambda _m, _i, result: result + 2)
        try:
            ref = norm(x) * (1 + scale[:, None, :]) + shift[:, None, :]
            with (
                mock.patch("models.modules.can_fuse_adaln", return_value=True),
                mock.patch("models.modules._apply_adaln", side_effect=AssertionError("bypassed hook")),
            ):
                torch.testing.assert_close(adaln_modulate(norm, x, shift, scale), ref, rtol=0, atol=0)
        finally:
            handle.remove()
        with mock.patch.dict(os.environ, {"PROMOE_TRITON_FUSED_OPS": "0"}):
            g = torch.randn(2, 4)
            torch.testing.assert_close(dit.fused_gated_residual_add(x, g, x), x + g[:, None] * x, rtol=0, atol=0)


class _ReferenceMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        packed = w.to(x.dtype)
        ctx.save_for_backward(x, packed)
        ctx.weight_dtype = w.dtype
        return x.float() @ packed.float().T

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        grad = grad.to(x.dtype).float()
        return (grad @ w.float()).to(x.dtype), (grad.T @ x.float()).to(ctx.weight_dtype)


def _reference_moe(experts, x, ids, weights, dtype):
    tokens, top_k = ids.shape
    slot_x = x.repeat_interleave(top_k, dim=0).to(dtype)
    output = torch.zeros_like(slot_x, dtype=torch.float32)
    for expert_id, expert in enumerate(experts):
        rows = torch.where(ids.flatten() == expert_id)[0]
        up = _ReferenceMatmul.apply(slot_x[rows], expert.up_proj.weight)
        if expert.up_proj.bias is not None:
            up = up + expert.up_proj.bias
        h = (up * torch.sigmoid(1.5957691216057308 * (up + 0.044715 * (up * up * up)))).to(dtype)
        down = _ReferenceMatmul.apply(h, expert.down_proj.weight)
        if expert.down_proj.bias is not None:
            down = down + expert.down_proj.bias
        output = output.index_copy(0, rows, down * weights.flatten()[rows, None])
    return output.reshape(tokens, top_k, -1).sum(dim=1)


class _InterpreterCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from triton import language as tl
        from triton.runtime.interpreter import InterpreterBuilder, TensorHandle, _get_np_dtype

        # The CPU interpreter stores BF16 as bits, truncates casts to BF16,
        # and passes the bits as integers to NumPy dot. Match CUDA rounding
        # and decode the values before a dot in this test process.
        if _get_np_dtype(tl.bfloat16) != _get_np_dtype(tl.uint16):
            return
        original_cast = InterpreterBuilder.cast_impl
        original_dot = InterpreterBuilder.create_dot

        def cast(builder, src, dst):
            if src.dtype.scalar == tl.float32 and dst.scalar == tl.bfloat16:
                data = torch.from_numpy(src.data.copy()).to(torch.bfloat16).view(torch.uint16).numpy()
                return TensorHandle(data, tl.bfloat16)
            return original_cast(builder, src, dst)

        def dot(builder, a, b, d, *args):
            if a.dtype.scalar == tl.bfloat16:
                a = cast(builder, a, tl.float32)
                b = cast(builder, b, tl.float32)
            return original_dot(builder, a, b, d, *args)

        for method, implementation in (("cast_impl", cast), ("create_dot", dot)):
            patch = mock.patch.object(InterpreterBuilder, method, implementation)
            patch.start()
            cls.addClassCleanup(patch.stop)

    def test_teacher_cosine_is_fused_with_or_without_diagnostics_and_tail(self):
        from models import models_ProMoE_TC_clean_route as clean
        from test import test_models_ProMoE_TC_corr_router as h

        model = h.perturb(clean.DiT(
            **{**h.MODEL_KWARGS, "depth": 1}, MoE_config=h.moe_config(interleave=False),
            clean_route_config=h.route_config(align_lam=5e-4),
        )).train()
        tail = model.blocks[-1].mlp
        self.assertIs(type(tail.cluster_centers), nn.Parameter)
        route = tail._routing_cosines
        is_cuda = torch.Tensor.is_cuda

        def cache_routing_on_cpu(tokens, hidden, labels):
            # Exercise the production cache while the kernel still runs on the CPU.
            cuda_hidden = property(lambda tensor: tensor is hidden or is_cuda.__get__(tensor))
            with mock.patch.object(torch.Tensor, "is_cuda", new=cuda_hidden):
                result = route(tokens, hidden, labels)
            self.assertIsNotNone(tail._cached_routing_inputs(hidden, labels))
            return result

        x, t, _, _, _ = h.batch(seed=7)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            y, labels = model.y_embedder(h.LABELS, False)
            expected = None
            for record in (False, True):
                for skip_tail in (False, True):
                    model._set_phase("teacher", record_diagnostics=record)
                    tail_block = model.blocks[-1] if skip_tail else None
                    with (
                        self.subTest(diagnostics=record, skip_tail=skip_tail),
                        mock.patch.object(clean, "independent_teacher_tail", return_value=tail_block),
                        mock.patch.object(tail, "_routing_cosines", side_effect=cache_routing_on_cpu) as router,
                        mock.patch.object(clean, "fused_cosine_router", wraps=router_ops.fused_cosine_router) as fused,
                    ):
                        model._run(x, t, y, labels, final_layer=False)
                        self.assertEqual(router.call_count, int(record or not skip_tail))
                        fused.assert_called_once()
                        self.assertEqual(fused.call_args.args[1].tolist(), [0, 2, 3, 5])
                        log_q = tail._teacher["log_q"]
                        if expected is None:
                            expected = log_q.clone()
                        torch.testing.assert_close(log_q, expected, rtol=0, atol=0)

    def test_merged_teacher_uses_same_cosines_as_independent_suffix(self):
        from models import models_ProMoE_TC_clean_route as clean
        from models.models_ProMoE_TC import _moe_runtime_state
        from test import test_models_ProMoE_TC_corr_router as h

        block = h.build_clean_corr(align_lam=5e-4).blocks[-1].mlp
        hidden = torch.randn(6, 9, block.hidden_size, generator=torch.Generator().manual_seed(20261211))
        offset = 2
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            for teacher_label in (7, 1000):
                labels = torch.tensor([1000, 5, 3, teacher_label, 8, 9])
                for diagnostics in (False, True):
                    block.set_phase("teacher", record_diagnostics=diagnostics)
                    block(hidden[offset:], labels[offset:])
                    expected = block._teacher["log_q"]
                    for prefix in (False, True):
                        block.set_phase("teacher", teacher_batch_offset=offset, record_diagnostics=diagnostics)
                        with (
                            self.subTest(label=teacher_label, diagnostics=diagnostics, prefix=prefix),
                            mock.patch.dict(_moe_runtime_state(block), {"teacher_prefix": prefix}),
                            mock.patch.object(clean, "fused_cosine_router", wraps=router_ops.fused_cosine_router) as fused,
                            mock.patch.object(block, "_get_label_partition", wraps=block._get_label_partition) as partition,
                        ):
                            block(hidden, labels)
                            fused.assert_called_once()
                            self.assertTrue(all(call.args[0] is labels for call in partition.call_args_list))
                            torch.testing.assert_close(block._teacher["log_q"], expected, rtol=0, atol=0)

    def test_full_tile_grouped_gemm_and_deterministic_zero_tail(self):
        rng = torch.Generator().manual_seed(61)
        for dtype in (torch.bfloat16, torch.float16):
            a = (torch.randint(-2, 3, (70, 64), generator=rng).to(dtype) / 4).requires_grad_()
            b = (torch.randint(-2, 3, (3, 64, 64), generator=rng).to(dtype) / 4).requires_grad_()
            offs = torch.tensor([66, 66, 68], dtype=torch.int32)
            with (
                mock.patch.object(gemm, "_select_2d_3d_config", return_value=(64, 64, 64, 4, 2, 1)),
                mock.patch.object(gemm, "_select_dw_config", return_value=(64, 64, 64, 4, 2)),
            ):
                actual = gemm.triton_grouped_mm(a, b, offs=offs)
                actual_grads = torch.autograd.grad(actual.sum(), (a, b))
            expected = torch.cat((a[:66] @ b[0], a[66:68] @ b[2], torch.zeros_like(a[68:])))
            expected_grads = torch.autograd.grad(expected.sum(), (a, b))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for grad, expected_grad in zip(actual_grads, expected_grads):
                torch.testing.assert_close(grad, expected_grad, rtol=0, atol=0)

    def test_split_dw_fp32_and_cached_weight_attachment(self):
        torch.manual_seed(11)
        dtype = torch.bfloat16
        experts = nn.ModuleList(MoeMLP(16, 16) for _ in range(4))
        x = torch.randn(41, 16, requires_grad=True)
        ids = torch.arange(41).view(-1, 1) % 2
        weights = torch.rand(41, 1, requires_grad=True)
        options = dict(top_k=1, grouped_mm_fn=gemm.triton_grouped_mm_unchecked, requires_padding=False, compute_dtype=dtype)
        cotangent = torch.randn_like(x)
        with mgg.grouped_moe_nograd_weight_cache():
            with torch.no_grad():
                aux = mgg.grouped_moe_mlp_forward(experts, x, ids, weights, **options)
            with (
                mock.patch.object(torch, "_foreach_copy_", side_effect=AssertionError("student repacked weights")),
                mock.patch.dict(os.environ, {"PROMOE_TRITON_DW_SPLIT_M": "4"}),
            ):
                fast = mgg.grouped_moe_mlp_forward(experts, x, ids, weights, **options)
                inputs = (x, weights, *experts.parameters())
                actual = torch.autograd.grad(fast, inputs, cotangent, retain_graph=True)
                again = torch.autograd.grad(fast, inputs, cotangent)
            with torch.no_grad():
                experts[0].up_proj.weight.add_(1)
            with mock.patch.object(torch, "_foreach_copy_", wraps=torch._foreach_copy_) as pack:
                changed = mgg.grouped_moe_mlp_forward(experts, x, ids, weights, **options)
            self.assertEqual(pack.call_count, 2)
            self.assertFalse(torch.equal(changed, fast))
            with torch.no_grad():
                experts[0].up_proj.weight.sub_(1)
        torch.testing.assert_close(aux, fast, rtol=0, atol=0)
        expected = _reference_moe(experts, x, ids, weights, dtype)
        expected_grads = torch.autograd.grad(expected, inputs, cotangent)
        for got, duplicate, reference in zip(actual, again, expected_grads):
            torch.testing.assert_close(got, duplicate, rtol=0, atol=0)
            torch.testing.assert_close(got, reference, rtol=2e-5, atol=2e-7)
        self.assertFalse(torch.equal(actual[2], actual[2].bfloat16().float()))

    def test_split_dw_preserves_each_expert_matrix_layout(self):
        rows, k_dim, n_dim = 47, 7, 11
        a = ((torch.arange(rows * k_dim).view(rows, k_dim) % 13 - 6) / 8).to(torch.bfloat16)
        dy = ((torch.arange(rows * n_dim).view(rows, n_dim) % 11 - 5) / 8).to(torch.bfloat16)
        offs = torch.tensor([0, 20, 20, 43], dtype=torch.int32)
        expected = torch.stack([a[start:end].float().T @ dy[start:end].float()
                                for start, end in zip([0, *offs.tolist()], offs.tolist())])
        packed = torch.empty((len(offs), n_dim, k_dim), dtype=torch.bfloat16)
        for rhs in (packed.transpose(-2, -1), packed.transpose(-2, -1).contiguous()):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(strides=rhs.stride(), dtype=dtype):
                    with mock.patch.dict(os.environ, {"PROMOE_TRITON_DW_SPLIT_M": "4"}):
                        split = gemm._launch_dw(a, dy, offs, like_b=rhs, out_dtype=dtype)
                    with mock.patch.dict(os.environ, {"PROMOE_TRITON_DW_SPLIT_M": "auto"}):
                        regular = gemm._launch_dw(a, dy, offs, like_b=rhs, out_dtype=dtype)
                    self.assertEqual(split.stride(), rhs.stride())
                    self.assertEqual(regular.stride(), rhs.stride())
                    torch.testing.assert_close(split, expected.to(dtype), rtol=0, atol=0)
                    torch.testing.assert_close(regular, split, rtol=0, atol=0)

    def test_gather_cast_wide_tiles_and_tail(self):
        rows, repeats = 19, 2
        order = torch.randperm(rows * repeats, generator=torch.Generator().manual_seed(59))
        raw = torch.tensor([7, 7, 29, 38], dtype=torch.int32)
        pad = torch.tensor([16, 32, 64, 80], dtype=torch.int32)
        valid = torch.cat((torch.arange(7), torch.arange(32, 54), torch.arange(64, 73)))
        for width in (63, 129):
            x = ((torch.arange(rows * width).view(rows, width) % 149 - 74) / 17).requires_grad_()
            for padded in (False, True):
                with self.subTest(width=width, padded=padded):
                    layout = dict(raw=raw, pad=pad, padded_rows=80) if padded else {}
                    actual = bridge.gather_cast_expert_rows(x, order, repeats, torch.bfloat16, **layout)
                    expected = x.index_select(0, order // repeats).to(torch.bfloat16)
                    if padded:
                        expected = expected.new_zeros((80, width)).index_copy(0, valid, expected)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    grad = ((torch.arange(actual.numel()).view_as(actual) % 17 - 8) / 8).to(actual.dtype)
                    torch.testing.assert_close(
                        torch.autograd.grad(actual, x, grad)[0],
                        torch.autograd.grad(expected, x, grad)[0],
                        rtol=0, atol=0,
                    )

    def test_padding_bridge_and_fused_shared_residual(self):
        from test.test_moe_grouped_gemm import _strict_mock_grouped_mm

        torch.manual_seed(37)
        for top_k in (1, 2):
            experts = nn.ModuleList(MoeMLP(16, 16) for _ in range(4))
            ids = torch.arange(39 * top_k).view(-1, top_k) % 2
            x = torch.randn(39, 16).mul_(0.25).requires_grad_()
            weights = torch.rand(39, top_k, requires_grad=True)
            shared = torch.randn(3, 13, 16, dtype=torch.bfloat16, requires_grad=True)
            gate = torch.randn(3, 16, dtype=torch.bfloat16)
            residual = torch.randn(3, 13, 16)
            options = dict(top_k=top_k, grouped_mm_fn=_strict_mock_grouped_mm, requires_padding=True)
            fast = mgg.grouped_moe_mlp_forward(experts, x, ids, weights, shared_output=shared, **options)
            with mock.patch.dict(os.environ, {"PROMOE_TRITON_FUSED_MOE_EPILOGUE": "0"}):
                base = mgg.grouped_moe_mlp_forward(experts, x, ids, weights, shared_output=shared, **options)
            torch.testing.assert_close(fast, base, rtol=1e-6, atol=1e-7)
            cotangent = torch.randn_like(fast)
            inputs = (x, weights, shared, *experts.parameters())
            got = torch.autograd.grad(fast, inputs, cotangent, retain_graph=True)
            again = torch.autograd.grad(fast, inputs, cotangent)
            expected = torch.autograd.grad(base, inputs, cotangent)
            for idx, (a, b, c) in enumerate(zip(got, expected, again)):
                torch.testing.assert_close(a, c, rtol=0, atol=0)
                if idx >= 3 and (idx - 3) % 4 in (1, 3):
                    # The eager down-bias backward reduces previously rounded
                    # CUTLASS grad_y only at the grouped GEMM boundary.
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=4e-7)
                else:
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-7)

            with torch.no_grad():
                wanted = residual + gate[:, None] * fast.reshape_as(residual)
                full = mgg.grouped_moe_mlp_forward(
                    experts, x, ids, weights, shared_output=shared, residual=residual, residual_gate=gate, **options,
                )
                torch.testing.assert_close(full, wanted.view_as(full), rtol=0, atol=0)
                if top_k == 1:
                    triton_options = dict(options, grouped_mm_fn=gemm.triton_grouped_mm_unchecked, requires_padding=False)
                    solo = mgg.grouped_moe_mlp_forward(experts, x, ids, weights, **triton_options)
                    merged = mgg.grouped_moe_mlp_forward(
                        experts, x, ids, weights, shared_output=shared, residual=residual, residual_gate=gate, **triton_options,
                    )
                    wanted = residual + gate[:, None] * (solo.reshape_as(residual) + shared)
                    torch.testing.assert_close(merged, wanted.view_as(merged), rtol=0, atol=0)

    def test_down_projection_partial_offsets_preserve_shared_and_residual(self):
        rows, width = 6, 19
        offs = torch.tensor([2, 4], dtype=torch.int32)
        pad = torch.tensor([16, 32], dtype=torch.int32)
        order = torch.tensor([2, 5, 0, 4, 1, 3])
        x = ((torch.arange(rows * 16).view(rows, 16) % 7 - 3) / 2).bfloat16().requires_grad_()
        eye = torch.eye(16, width, dtype=torch.bfloat16)
        b = torch.stack((eye, 2 * eye)).requires_grad_()
        bias = (torch.arange(2 * width).view(2, width) / 8).requires_grad_()
        weights = torch.tensor([1.0, 0.5, -0.5, 0.25, 2.0, -1.0], requires_grad=True)
        shared = torch.arange(rows * width, dtype=torch.bfloat16).view(rows, width).requires_grad_()
        residual = (torch.arange(rows * width).view(rows, width) % 9 - 4).float()
        gate = torch.tensor([-0.5, 0.25]).view(2, 1).expand(2, width).contiguous()
        cotangent = (torch.arange(rows * width).view(rows, width) % 9 - 4).float() / 2

        def reference(sorted_y):
            routed = (sorted_y + bias.repeat_interleave(2, dim=0)) * weights[:4, None]
            return shared.float().index_add(0, order[:4], routed)

        sorted_y = torch.cat(tuple(_ReferenceMatmul.apply(a, matrix.T) for a, matrix in zip(x[:4].chunk(2), b)))
        expected = reference(sorted_y)
        actual = gemm.triton_moe_down(x, b, bias, weights, order, offs, shared=shared)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        inputs = (x, b, bias, weights, shared)
        grads = torch.autograd.grad(actual, inputs, cotangent)
        for got, want in zip(grads, torch.autograd.grad(expected, inputs, cotangent)):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        self.assertEqual(grads[3][4:].tolist(), [0.0, 0.0])
        torch.testing.assert_close(grads[4], cotangent.to(shared.dtype), rtol=0, atol=0)

        projected = torch.full((rows, width), 17.0).index_copy(0, order[:4], sorted_y.detach()).requires_grad_()
        padded = bridge.gather_cast_expert_rows(projected, order, 1, torch.bfloat16, raw=offs, pad=pad, padded_rows=32)
        expected = reference(projected.index_select(0, order[:4]).bfloat16().float())
        actual = bridge.unpad_bias_weight_unpermute(padded, bias, weights, order, offs, pad, shared=shared)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        inputs = (projected, bias, weights, shared)
        grads = torch.autograd.grad(actual, inputs, cotangent)
        for got, want in zip(grads, torch.autograd.grad(expected, inputs, cotangent)):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        self.assertEqual(grads[2][4:].tolist(), [0.0, 0.0])
        torch.testing.assert_close(grads[3], cotangent.to(shared.dtype), rtol=0, atol=0)

        with torch.no_grad():
            want = residual + gate.repeat_interleave(3, dim=0) * expected
            unpadded = gemm.triton_moe_down(x, b, bias, weights, order, offs, shared=shared,
                                            residual=residual, residual_gate=gate)
            bridged = bridge.unpad_bias_weight_unpermute(padded, bias, weights, order, offs, pad,
                                                         shared=shared, residual=residual, gate=gate)
            torch.testing.assert_close(unpadded, want, rtol=0, atol=0)
            torch.testing.assert_close(bridged, want, rtol=0, atol=0)

    def test_padded_down_projection_with_empty_order_returns_zero_gradients(self):
        y = torch.ones(32, 4, dtype=torch.bfloat16, requires_grad=True)
        bias = torch.ones(2, 4, requires_grad=True)
        weights = torch.empty(0, requires_grad=True)
        shared = torch.empty(0, 4, dtype=y.dtype, requires_grad=True)
        order = torch.empty(0, dtype=torch.int64)
        raw = torch.tensor([0, 0], dtype=torch.int32)
        pad = torch.tensor([16, 32], dtype=torch.int32)
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        fill_memory = torch.utils.deterministic.fill_uninitialized_memory
        try:
            torch.use_deterministic_algorithms(True)
            torch.utils.deterministic.fill_uninitialized_memory = True
            actual = bridge.unpad_bias_weight_unpermute(y, bias, weights, order, raw, pad, shared=shared)
            self.assertEqual(actual.shape, (0, 4))
            inputs = (y, bias, weights, shared)
            for got, arg in zip(torch.autograd.grad(actual.sum(), inputs), inputs):
                torch.testing.assert_close(got, torch.zeros_like(arg), rtol=0, atol=0)
        finally:
            torch.utils.deterministic.fill_uninitialized_memory = fill_memory
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)

    def test_zero_inner_dimension_keeps_moe_epilogues_and_gradients(self):
        rows, width = 6, 19
        x = torch.empty(rows, 0, dtype=torch.bfloat16, requires_grad=True)
        b = torch.empty(2, 0, width, dtype=x.dtype, requires_grad=True)
        offs = torch.tensor([2, 4], dtype=torch.int32)
        order = torch.tensor([2, 5, 0, 4, 1, 3])
        bias = torch.tensor([-0.5, 1.0])[:, None].repeat(1, width).requires_grad_()
        weights = torch.tensor([1.0, 0.5, -1.0, 0.25, 2.0, 3.0], requires_grad=True)
        shared = torch.ones(rows, width, dtype=x.dtype, requires_grad=True)
        active_bias = bias.repeat_interleave(2, dim=0)
        cotangent = ((torch.arange(rows * width).view(rows, width) % 5) - 2).float()

        up = gemm.triton_moe_up(x, b, bias, offs)
        want_up = torch.cat((F.gelu(active_bias, approximate="tanh"), torch.zeros(2, width))).bfloat16()
        torch.testing.assert_close(up, want_up, rtol=0, atol=0)
        up_dx, up_dw, up_db = torch.autograd.grad(up, (x, b, bias), cotangent.bfloat16(), retain_graph=True)
        torch.testing.assert_close(up_dx, torch.zeros_like(x), rtol=0, atol=0)
        torch.testing.assert_close(up_dw, torch.zeros_like(b), rtol=0, atol=0)
        torch.testing.assert_close(up_db, torch.autograd.grad(want_up, bias, cotangent.bfloat16(), retain_graph=True)[0],
                                   rtol=1e-6, atol=1e-7)

        actual = gemm.triton_moe_down(x, b, bias, weights, order, offs, shared=shared)
        want = shared.float().index_add(0, order[:4], active_bias * weights[:4, None])
        torch.testing.assert_close(actual, want, rtol=0, atol=0)
        dx, dw, *grads = torch.autograd.grad(actual, (x, b, bias, weights, shared), cotangent)
        torch.testing.assert_close(dx, torch.zeros_like(x), rtol=0, atol=0)
        torch.testing.assert_close(dw, torch.zeros_like(b), rtol=0, atol=0)
        for got, expected in zip(grads, torch.autograd.grad(want, (bias, weights, shared), cotangent)):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)

        residual = torch.arange(rows * width).view(rows, width).float()
        gate = torch.tensor([0.5, -0.25])[:, None].repeat(1, width)
        with torch.no_grad():
            result = gemm.triton_moe_down(x, b, bias, weights, order, offs, shared=shared,
                                          residual=residual, residual_gate=gate)
        torch.testing.assert_close(result, residual + gate.repeat_interleave(3, dim=0) * want, rtol=0, atol=0)

    def test_padded_projection_attaches_unrounded_fp32_weight_gradients(self):
        from test.test_moe_grouped_gemm import _strict_mock_grouped_mm

        torch.manual_seed(41)
        x = torch.randn(48, 16, dtype=torch.bfloat16, requires_grad=True)
        weights = tuple(nn.Parameter(torch.randn(32, 16)) for _ in range(3))
        packed = torch.stack(weights).detach().bfloat16().transpose(-2, -1)
        offs = torch.tensor([16, 32, 48], dtype=torch.int32)
        actual = bridge.project_padded_experts(_strict_mock_grouped_mm, x, packed, offs, False, weights)
        expected = _strict_mock_grouped_mm(x, packed, offs=offs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        grad = torch.randn_like(expected)
        dx, *dw = torch.autograd.grad(actual, (x, *weights), grad)
        torch.testing.assert_close(dx, torch.autograd.grad(expected, x, grad)[0], rtol=0, atol=0)
        for g, (grad_group, x_group) in enumerate(zip(grad.chunk(3), x.chunk(3))):
            wanted = grad_group.float().T @ x_group.float()
            torch.testing.assert_close(dw[g], wanted, rtol=1e-6, atol=1e-7)
        self.assertFalse(torch.equal(dw[0], dw[0].bfloat16().float()))

    def test_cosines_and_segmented_means_use_original_rows(self):
        torch.manual_seed(82)
        x = torch.randn(4, 5, 27, requires_grad=True)
        centers = F.normalize(torch.randn(4, 27), dim=-1).requires_grad_()
        images = torch.tensor([2, 0])
        for selected in (None, images):
            tokens = x if selected is None else x.index_select(0, selected)
            expected = F.normalize(tokens.flatten(0, 1), dim=-1) @ centers.T
            actual = router_ops.fused_cosine_router(x, selected, centers)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
            cotangent = torch.randn_like(actual)
            for a, b in zip(torch.autograd.grad(actual, (x, centers), cotangent),
                            torch.autograd.grad(expected, (x, centers), cotangent)):
                torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-7)
            with torch.no_grad():
                torch.testing.assert_close(router_ops.fused_cosine_router(x, selected, centers), actual, rtol=0, atol=0)
        slots = x.flatten(0, 1)
        ids = torch.tensor([1, 3, 1, 1, 0, 3, 1, 1, 0, 1] * 2)
        order = ids.argsort()
        ends = torch.searchsorted(ids[order], torch.arange(1, 4), out_int32=True)
        want = torch.stack([slots[ids == g].sum(0) / max(1, int((ids == g).sum())) for g in range(3)])
        got = router_ops.segmented_cluster_means(slots, order, ends)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-7)
        grad = torch.randn_like(got)
        a = torch.autograd.grad(got, x, grad, retain_graph=True)[0]
        b = torch.autograd.grad(want, x, grad)[0]
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(a, torch.autograd.grad(got, x, grad)[0], rtol=0, atol=0)
        self.assertEqual(torch.count_nonzero(got[2]).item(), 0)

    def test_segmented_cluster_means_with_strided_rows_or_columns(self):
        order = torch.tensor([2, 0, 3, 1])
        ends = torch.tensor([2, 2, 3], dtype=torch.int32)
        values = torch.arange(24.0)
        for view in (values.reshape(4, 6)[:, ::2], values.reshape(4, 2, 3)[:, :1, :].view(4, 3)):
            self.assertFalse(view.is_contiguous())
            x = view.detach().requires_grad_()
            actual = router_ops.segmented_cluster_means(x, order, ends)
            expected = torch.stack((x[order[:2]].mean(dim=0), x.new_zeros(3), x[order[2]]))
            cotangent = torch.arange(9.0).reshape(3, 3)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(torch.autograd.grad(actual, x, cotangent)[0],
                                       torch.autograd.grad(expected, x, cotangent)[0], rtol=0, atol=0)

    def test_segmented_cluster_means_backward_uses_contiguous_fp32(self):
        order = torch.tensor([4, 1, 3, 0, 2])
        ends = torch.tensor([3, 3, 4], dtype=torch.int32)
        ctx = SimpleNamespace(saved_tensors=(order, ends), tokens=5)
        grad = torch.arange(18, dtype=torch.bfloat16).reshape(3, 6)[:, ::2]
        actual, _, _ = router_ops._ClusterMeans.backward(ctx, grad)
        expected = torch.zeros(5, 3)
        expected[order[:3]] = grad[0].float() / 3
        expected[order[3]] = grad[2].float()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_model_segment_layout_respects_triton_eligibility(self):
        from test import test_models_ProMoE_TC_corr_router as h

        moe = h.build_conference().blocks[-1].mlp
        moe.train()
        moe._zero_sync_contrastive = True
        original = torch.arange(2 * 3 * 2 * moe.hidden_size, dtype=torch.float32).view(2, 3, -1)
        strided = original[..., ::2]
        plain = strided.contiguous()
        labels = torch.tensor([8, 3])
        for x, expected in ((strided, None), (plain, [])):
            with mock.patch.object(moe, "_dispatch_experts", wraps=moe._dispatch_experts) as dispatch:
                moe(x, labels)
            self.assertEqual(dispatch.call_args.args[3], expected)
        with (
            mock.patch.object(dit, "_get_current_dispatch_mode", return_value=object()),
            mock.patch.object(moe, "_dispatch_experts", wraps=moe._dispatch_experts) as dispatch,
        ):
            moe(plain, labels)
        self.assertIsNone(dispatch.call_args.args[3])

    def test_segmented_contrastive_respects_instance_override(self):
        from models import models_ProMoE_TC as conference
        from test.test_moe_grouped_gemm import _strict_mock_grouped_mm
        from test import test_models_ProMoE_TC_corr_router as h

        block = h.build_conference().train().blocks[-1].mlp
        block._zero_sync_contrastive = True
        hidden = torch.randn(2, 3, block.hidden_size)
        labels = torch.tensor([1, 7])
        cap = mgg.GroupedMmCapability(supported=True, op=_strict_mock_grouped_mm)
        with (
            mock.patch.object(conference, "can_use_grouped_gemm", return_value=(True, cap)),
            mock.patch.object(conference, "segmented_cluster_means", wraps=router_ops.segmented_cluster_means) as segments,
        ):
            block(hidden, labels)
            segments.assert_called_once()
            segments.reset_mock()
            override = mock.Mock(return_value=hidden.new_tensor(123.0))
            with mock.patch.object(block, "compute_routing_contrastive_loss", override):
                _, loss = block(hidden, labels)
            override.assert_called_once()
            segments.assert_not_called()
            self.assertEqual(loss.item(), 123.0 * block.routing_contrastive_lam)

    def test_cosine_backward_promotes_incoming_gradient(self):
        values = torch.arange(48.0).view(2, 3, 8) / 16 + 1
        centers = F.normalize(values.reshape(-1, 8)[:3], dim=1)
        ctx = SimpleNamespace(needs_input_grad=(True, False, True))
        ctx.save_for_backward = lambda *tensors: setattr(ctx, "saved_tensors", tensors)
        scores = router_ops._CosineRouter.forward(ctx, values, None, centers)
        grad = (torch.arange(scores.numel()).view_as(scores) / 16).bfloat16()
        dx, _, dc = router_ops._CosineRouter.backward(ctx, grad)
        dx_fp32, _, dc_fp32 = router_ops._CosineRouter.backward(ctx, grad.float())
        torch.testing.assert_close(dx, dx_fp32, rtol=0, atol=0)
        torch.testing.assert_close(dc, dc_fp32, rtol=0, atol=0)

    def test_corrector_silu_has_broadcast_backwards(self):
        torch.manual_seed(13)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for use_token in (False, True):
                ref = torch.randn(21, 34, dtype=dtype, requires_grad=True)
                score = torch.randn_like(ref, requires_grad=True)
                sample = torch.randn(3, 34, dtype=dtype, requires_grad=True)
                token = torch.randn_like(ref, requires_grad=True) if use_token else None
                pre = ((ref + score).reshape(3, 7, -1) + sample[:, None]).reshape_as(ref)
                expected = F.silu(pre + token if use_token else pre)
                actual = router_ops.fused_corrector_silu(ref, score, sample, token, 7)
                tolerance = dict(rtol=2e-6, atol=5e-7) if dtype == torch.float32 else dict(rtol=0, atol=0)
                torch.testing.assert_close(actual, expected, **tolerance)
                grad = torch.randn_like(actual)
                args = (ref, score, sample, token) if use_token else (ref, score, sample)
                for a, b in zip(torch.autograd.grad(actual, args, grad), torch.autograd.grad(expected, args, grad)):
                    torch.testing.assert_close(a, b, **tolerance)

    def test_corrector_broadcast_projection_inputs_use_eager_path(self):
        from models import models_ProMoE_TC_corr_router as corr

        corrector = corr.RoutingCorrector(4, 4, 4, use_token_input=True)
        with torch.no_grad():
            for parameter in corrector.parameters():
                parameter.zero_()
            corrector.out.weight.copy_(torch.eye(4))
        zeros = torch.zeros(4, 4)
        sample = torch.stack((torch.zeros(4), torch.full((4,), 3.0)))
        for raw, per_image, token in ((zeros, sample[:1], zeros), (zeros[:1], sample, zeros), (zeros, sample, zeros[:1])):
            with mock.patch.dict(os.environ, {"PROMOE_TRITON_FUSED_OPS": "0"}):
                expected = corrector(zeros, raw, per_image, token, tokens_per_image=2)
            with (
                mock.patch.dict(os.environ, {"PROMOE_TRITON_FUSED_OPS": "1"}),
                mock.patch.object(corr, "fused_corrector_silu", wraps=router_ops.fused_corrector_silu) as fused,
            ):
                actual = corrector(zeros, raw, per_image, token, tokens_per_image=2)
                fused.assert_not_called()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_adaln_dual_dtype_with_direct_parameter_reductions(self):
        torch.manual_seed(18)
        x = torch.randn(3, 35, 33, requires_grad=True)
        shift, scale, gate = torch.randn(3, 99).chunk(3, dim=1)
        shift, scale, gate = (t.detach().requires_grad_() for t in (shift, scale, gate))
        with mock.patch.object(dit, "_get_num_sms", return_value=1):
            hi, lo = dit.fused_adaln_modulate(x, shift, scale, also_bf16=True)
            residual = dit.fused_gated_residual_add(x, gate, hi)
            grads = torch.autograd.grad(residual.sum() + lo.float().sum(), (x, shift, scale, gate))
        expected = F.layer_norm(x, (33,), eps=1e-6) * (1 + scale[:, None]) + shift[:, None]
        ref = x + gate[:, None] * expected
        torch.testing.assert_close(lo, hi.bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(residual, ref, rtol=2e-5, atol=2e-6)
        for a, b in zip(grads, torch.autograd.grad(ref.sum() + expected.bfloat16().float().sum(), (x, shift, scale, gate))):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)

    def test_adaln_constant_rows_match_eager_layernorm(self):
        for width, value in ((768, 2.3), (768, 1.01e9), (1152, 2.3)):
            with self.subTest(width=width, value=value):
                x = torch.full((1, 2, width), value, requires_grad=True)
                shift = torch.zeros(1, width, requires_grad=True)
                scale = torch.zeros_like(shift, requires_grad=True)
                actual = dit.fused_adaln_modulate(x, shift, scale)
                expected = F.layer_norm(x, (width,), eps=1e-6) * (1 + scale[:, None, :]) + shift[:, None, :]
                torch.testing.assert_close(actual, torch.zeros_like(actual), rtol=0, atol=0)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                inputs = (x, shift, scale)
                for got, want in zip(torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs)):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_dit_block_keeps_routing_input_fp32_under_autocast(self):
        from models.models_ProMoE_TC import DiTBlock
        from models.modules import FinalLayer
        from test.test_models_ProMoE_TC_corr_router import moe_config

        torch.manual_seed(81)
        block = DiTBlock(16, 4, MoE_config=moe_config(), use_moe=True)
        final = FinalLayer(16, 2, 4)
        x = torch.randn(2, 3, 16, requires_grad=True)
        c = torch.randn(2, 16, requires_grad=True)
        seen = []
        handle = block.mlp.register_forward_pre_hook(lambda _m, args: seen.append(args[0].dtype))
        try:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                output = final(block(x, c, torch.tensor([1000, 1])), c)
            output.float().sum().backward()
        finally:
            handle.remove()
        self.assertEqual(seen, [torch.float32])
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_moe_epilogue_values_gradients_and_empty_experts(self):
        cases = (
            (torch.bfloat16, 1, True, True, False),
            (torch.bfloat16, 2, True, True, False),
            (torch.bfloat16, 1, False, True, True),
            (torch.float16, 2, True, False, True),
            (torch.float16, 1, False, False, False),
        )
        for dtype, top_k, up, down, all_uncond in cases:
            with self.subTest(dtype=dtype, top_k=top_k, up_bias=up, down_bias=down, all_uncond=all_uncond):
                torch.manual_seed(21)
                experts = nn.ModuleList(MoeMLP(16, 16) for _ in range(4))
                # The last group is the unconditioned expert.
                for e in experts:
                    if not up:
                        e.up_proj.bias = None
                    if not down:
                        e.down_proj.bias = None
                ref = copy.deepcopy(experts)
                x = torch.randn(19, 16).mul_(0.2).requires_grad_()
                weights = torch.randn(19, top_k, requires_grad=True)
                ref_x = x.detach().clone().requires_grad_()
                ref_w = weights.detach().clone().requires_grad_()
                ids = torch.arange(19 * top_k).reshape(19, top_k) % 2
                if all_uncond:
                    ids.fill_(3)
                options = dict(top_k=top_k, grouped_mm_fn=gemm.triton_grouped_mm_unchecked,
                               requires_padding=False, compute_dtype=dtype)
                with mock.patch.object(mgg, "triton_moe_up", wraps=gemm.triton_moe_up) as up_call:
                    fast = mgg.grouped_moe_mlp_forward(experts, x, ids, weights, **options)
                up_call.assert_called_once()
                eager = _reference_moe(ref, ref_x, ids, ref_w, dtype)
                torch.testing.assert_close(fast, eager, rtol=2e-5, atol=2e-7)
                with torch.no_grad():
                    no_grad = mgg.grouped_moe_mlp_forward(experts, x, ids, weights, **options)
                torch.testing.assert_close(no_grad, fast, rtol=0, atol=0)

                cotangent = torch.randn_like(fast) * 0.125
                grad_args = (x, weights, *experts.parameters())
                actual = torch.autograd.grad(fast, grad_args, cotangent, retain_graph=True)
                again = torch.autograd.grad(fast, grad_args, cotangent)
                expected = torch.autograd.grad(eager, (ref_x, ref_w, *ref.parameters()), cotangent)
                for a, b, c in zip(actual, expected, again):
                    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-7)
                    torch.testing.assert_close(a, c, rtol=0, atol=0)
                for empty in (range(3) if all_uncond else (2, 3)):
                    for p in experts[empty].parameters():
                        g = actual[next(i for i, arg in enumerate(grad_args) if arg is p)]
                        self.assertEqual(torch.count_nonzero(g).item(), 0)
                with torch.no_grad(), mock.patch.dict(os.environ, {"PROMOE_TRITON_FUSED_MOE_EPILOGUE": "0"}):
                    with mock.patch.object(mgg, "triton_moe_up", side_effect=AssertionError("ignored switch")):
                        old = mgg.grouped_moe_mlp_forward(experts, x, ids, weights, **options)
                    self.assertTrue(torch.isfinite(old).all())

    def test_grouped_moe_epilogue_preserves_instance_activation(self):
        experts = nn.ModuleList(MoeMLP(16, 16) for _ in range(2))
        x = torch.ones(4, 16)
        indices = torch.tensor([[0], [1], [1], [0]])
        weights = torch.ones_like(indices, dtype=x.dtype)
        with torch.no_grad(), mock.patch.dict(os.environ, {"PROMOE_TRITON_FUSED_MOE_EPILOGUE": "1"}):
            for expert in experts:
                expert.act_fn.forward = lambda value: value
                for projection in (expert.up_proj, expert.down_proj):
                    projection.weight.copy_(torch.eye(16))
                    projection.bias.zero_()
            for dtype in (torch.bfloat16, torch.float16):
                with self.subTest(dtype=dtype):
                    output = mgg.grouped_moe_mlp_forward(
                        experts, x, indices, weights, top_k=1, grouped_mm_fn=gemm.triton_grouped_mm_unchecked,
                        requires_padding=False, compute_dtype=dtype,
                    )
                    torch.testing.assert_close(output, x, rtol=0, atol=0)

    def test_moe_projection_required_gradient_subsets(self):
        torch.manual_seed(23)
        offs = torch.tensor([0, 3], dtype=torch.int32)
        order = torch.tensor([1, 2, 0])
        for down in (False, True):
            for arg_index in range(4 if down else 3):
                with self.subTest(down=down, grad_arg=arg_index):
                    args = (
                        torch.randn(3, 5, dtype=torch.bfloat16),
                        torch.randn(2, 5, 7, dtype=torch.bfloat16),
                        torch.randn(2, 7),
                        torch.randn(3),
                    )
                    args[arg_index].requires_grad_()
                    if down:
                        y = gemm.triton_moe_down(*args, order, offs)
                    else:
                        y = gemm.triton_moe_up(*args[:3], offs)
                    g = torch.autograd.grad(y.float().sum(), args[arg_index])[0]
                    self.assertTrue(torch.isfinite(g).all())
                    self.assertGreater(g.abs().max().item(), 0)
                    if arg_index in (1, 2):
                        self.assertEqual(torch.count_nonzero(g[0]).item(), 0)

    def test_fused_projections_return_packed_and_original_gradient_dtypes(self):
        rng = torch.Generator().manual_seed(23)
        x = torch.randn(3, 16, generator=rng).bfloat16()
        b = torch.randn(1, 16, 16, generator=rng).bfloat16().requires_grad_()
        original = nn.Parameter(b[0].detach().T.float())
        offs = torch.tensor([3], dtype=torch.int32)
        for op, args, needs in (
            (gemm._TritonMoeUp, (x, b, None, offs), (False, True, False, False, True)),
            (gemm._TritonMoeDown, (x, b, None, torch.ones(3), torch.arange(3), offs, None),
             (False, True, False, False, False, False, False, True)),
        ):
            with self.subTest(projection=op.__name__):
                ctx = SimpleNamespace(needs_input_grad=needs)
                ctx.save_for_backward = lambda *tensors: setattr(ctx, "saved_tensors", tensors)
                out = op.forward(ctx, *args, original)
                cotangent = torch.randn(out.shape, generator=rng).to(out.dtype)
                grads = op.backward(ctx, cotangent)
                self.assertEqual(grads[1].dtype, b.dtype)
                self.assertEqual(grads[-1].dtype, original.dtype)
                torch.testing.assert_close(grads[1][0], grads[-1].T.to(b.dtype), rtol=0, atol=0)
                self.assertFalse(torch.equal(grads[-1], grads[-1].bfloat16().float()))

    def test_adaln_and_residual_against_eager_and_optional_gradients(self):
        torch.manual_seed(22)
        for width, output_dtype in ((25, torch.float32), (64, torch.bfloat16)):
            with self.subTest(width=width, output_dtype=output_dtype):
                x = torch.randn(2, 19, width).requires_grad_()
                ada = torch.randn(2, 3 * width).bfloat16().requires_grad_()
                shift, scale, gate = ada.chunk(3, dim=1)
                residual = torch.randn_like(x).bfloat16().requires_grad_()
                cotangent = torch.randn_like(x)
                eager = F.layer_norm(x, (width,), eps=1e-6) * (1 + scale[:, None]) + shift[:, None]
                expected = eager.to(output_dtype)
                actual = dit.fused_adaln_modulate(x, shift, scale, out_dtype=output_dtype)
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
                actual_grad = torch.autograd.grad(actual, (x, ada), cotangent, retain_graph=True)
                expected_grad = torch.autograd.grad(expected, (x, ada), cotangent, retain_graph=True)
                repeat_grad = torch.autograd.grad(actual, (x, ada), cotangent)
                for a, b, c in zip(actual_grad, expected_grad, repeat_grad):
                    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
                    torch.testing.assert_close(a, c, rtol=0, atol=0)
                expected_skip = x + gate[:, None] * residual
                actual_skip = dit.fused_gated_residual_add(x, gate, residual)
                torch.testing.assert_close(actual_skip, expected_skip, rtol=0, atol=0)
                for a, b in zip(
                    torch.autograd.grad(actual_skip, (x, ada, residual), cotangent, retain_graph=True),
                    torch.autograd.grad(expected_skip, (x, ada, residual), cotangent),
                ):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                with torch.no_grad():
                    torch.testing.assert_close(
                        dit.fused_adaln_modulate(x, shift, scale, out_dtype=output_dtype), actual, rtol=0, atol=0,
                    )
                with (
                    mock.patch.dict(os.environ, {"PROMOE_TRITON_FUSED_OPS": "0"}),
                    mock.patch.object(dit, "_launch_adaln", side_effect=AssertionError("ignored switch")),
                    mock.patch.object(dit, "_launch_gated", side_effect=AssertionError("ignored switch")),
                ):
                    torch.testing.assert_close(
                        dit.fused_adaln_modulate(x, shift, scale, out_dtype=output_dtype), expected, rtol=0, atol=0,
                    )
                    torch.testing.assert_close(dit.fused_gated_residual_add(x, gate, residual), expected_skip, rtol=0, atol=0)
                # Bias-only skips stats and exercises the partial-reduction path.
                bias_only = shift.detach().requires_grad_()
                y = dit.fused_adaln_modulate(x.detach(), bias_only, scale.detach())
                torch.testing.assert_close(
                    torch.autograd.grad(y, bias_only, cotangent)[0],
                    cotangent.sum(dim=1).to(bias_only.dtype), rtol=0, atol=0,
                )


def _offline_kernel(test, kernel, signature, constants, *, opts=None, ones=(), aligned=(), async_copy=False):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import compile as compile_kernel
    from test.test_triton_grouped_gemm import _assert_zero_ptxas_spills, _make_ast_source

    # Explicit constexprs keep runtime argument types in order on Triton 3.2.
    constants = {**constants, **dict.fromkeys(ones, 1)}
    signature = {name: kind for name, kind in signature.items() if name not in constants}
    run = subprocess.run
    opts = opts or {}
    for sm in (80, 90):
        label = f"{kernel.__name__} {constants} {opts}"
        with test.subTest(sm=sm, kernel=label):
            src = _make_ast_source(
                kernel, signature, constants,
                divisibility_indices=tuple(kernel.arg_names.index(name) for name in aligned),
                equal_to_1_indices=(),
            )
            ptxas_log = []

            def capture_assembler_log(command, *args, **kwargs):
                proc = run(command, *args, **kwargs)
                stderr = getattr(kwargs.get("stderr"), "name", None)
                if stderr is not None and f"--gpu-name={'sm_90a' if sm == 90 else 'sm_80'}" in command:
                    ptxas_log.append(Path(stderr).read_text())
                return proc

            # Triton already runs ptxas -v. Check its diagnostics with the
            # actual compile flags, including --fmad=false for fused epilogues.
            with mock.patch.object(subprocess, "run", side_effect=capture_assembler_log):
                comp = compile_kernel(src, target=GPUTarget("cuda", sm, 32), options=opts)
            ptx = comp.asm["ptx"]
            test.assertTrue(comp.asm["cubin"])
            test.assertLessEqual(comp.metadata.shared, (163 if sm == 80 else 227) * 1024)
            test.assertNotRegex(ptx, r"\b(?:atom|red)\.")
            if async_copy:
                test.assertTrue("cp.async" in ptx, f"{label}: expected an asynchronous copy")
            _assert_zero_ptxas_spills(test, ptx, sm, label, output=ptxas_log[-1] if ptxas_log else None,
                                      enable_fp_fusion=opts.get("enable_fp_fusion", True))


class _OfflineCases(unittest.TestCase):
    def test_tuned_gemm_and_fused_epilogues(self):
        def sig(kernel, ptrs, const):
            return {name: ptrs.get(name, "i32") for name in kernel.arg_names if name not in const}

        model_cases = []
        for width in (768, 1024, 1152):
            for row_major in (False, True):
                for save in (False, True):
                    model_cases.extend((
                        (16384, 2 * width, width, "up", True, save, row_major, False, False),
                        (16384, width, 2 * width, "down", True, save, row_major, True, not save),
                    ))
            model_cases.append((16384, width, 2 * width, "down", True, False, False, False, False))

        for dtype, ptype in ((torch.bfloat16, "*bf16"), (torch.float16, "*fp16")):
            for m, n, k, epilogue, bias, save, row_major, shared, residual in (
                *model_cases,
                (4096, 128, 128, "", False, False, True, False, False),
                (4096, 128, 128, "", False, False, False, False, False),
                (4096, 768, 1536, "down", True, False, False, True, False),
                (255, 128, 128, "up", True, False, False, False, False),
                (255, 128, 128, "down", True, False, False, False, False),
                (255, 128, 128, "", False, False, True, False, False),
                (255, 64, 64, "", False, False, True, False, False),
                (255, 64, 64, "down", False, True, False, True, False),
                (255, 61, 78, "up", True, True, False, False, False),
                (255, 61, 78, "down", True, True, False, False, False),
                (255, 64, 32, "up", True, True, False, False, False),
            ):
                bm, bn, bk, nw, ns, _ = gemm._select_2d_3d_config(
                    m, n, k, 13, dtype, fused_epilogue=bool(epilogue), save_aux=save,
                    has_shared=shared, has_residual=residual,
                )
                self.assertEqual(bk, 64 if k >= 64 else 32)
                const = dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_SIZE_M=8,
                             EVEN_K=k % bk == 0, EVEN_N=n % bn == 0, INPUT_PRECISION="ieee")
                kernel = gemm._grouped_gemm_2d_3d_kernel
                ptrs = {"a_ptr": ptype, "b_ptr": ptype, "c_ptr": ptype, "offs_ptr": "*i32"}
                b_dynamic, b_unit = ("stride_bk", "stride_bn") if row_major else ("stride_bn", "stride_bk")
                ones = ("stride_ak", b_unit, "stride_cn")
                aligned = ("a_ptr", "b_ptr", "c_ptr") + tuple(
                    name for name, stride in (
                        ("stride_am", k), (b_dynamic, n if row_major else k),
                        ("stride_be", k * n), ("stride_cm", n),
                    ) if stride % 16 == 0
                )
                if epilogue:
                    kernel = gemm._grouped_moe_gemm_kernel
                    ptrs.update(bias_ptr="*fp32", weights_ptr="*fp32", order_ptr="*i64", aux_ptr="*fp32",
                                shared_ptr=ptype, residual_ptr="*fp32", gate_ptr=ptype)
                    if epilogue == "down":
                        ptrs["c_ptr"] = "*fp32"
                    const.update(
                        N=n, K=k, stride_am=k, stride_ak=1, stride_be=k * n,
                        stride_bk=n if row_major else 1, stride_bn=1 if row_major else k,
                        stride_cm=n, stride_cn=1,
                        EPILOGUE=epilogue, HAS_BIAS=bias, SAVE_AUX=save, HAS_SHARED=shared, HAS_RESIDUAL=residual,
                        tokens_per_image=256 if residual else 1,
                    )
                    aligned = tuple(ptrs)
                    ones = ()
                _offline_kernel(
                    self, kernel, sig(kernel, ptrs, const), const,
                    opts={"num_warps": nw, "num_stages": ns, "enable_fp_fusion": not bool(epilogue)},
                    ones=ones, aligned=aligned,
                    async_copy=const["EVEN_K"] and const["EVEN_N"] and (not epilogue or k > bk),
                )
            for k, n, splits in ((64, 128, 4), (128, 64, 4), (60, 63, 4), (64, 128, 1)):
                bk, bn, bm, nw, ns = gemm._select_dw_config(k, n, dtype)
                self.assertEqual(bm, 64)
                const = dict(BLOCK_K=bk, BLOCK_N=bn, BLOCK_M=bm, GROUP_SIZE_K=8,
                             EVEN_KN=k % bk == 0 and n % bn == 0, INPUT_PRECISION="ieee")
                kernel = gemm._grouped_gemm_dw_kernel
                if splits > 1:
                    const["SPLITS"] = splits
                    kernel = gemm._grouped_gemm_dw_split_kernel
                ptrs = dict(a_ptr=ptype, dy_ptr=ptype, db_ptr="*fp32", offs_ptr="*i32")
                aligned = ("a_ptr", "dy_ptr", "db_ptr") + tuple(
                    name for name, stride in (
                        ("stride_am", k), ("stride_dym", n), ("stride_dbn", k), ("stride_dbe", k * n),
                    ) if stride % 16 == 0
                )
                _offline_kernel(
                    self, kernel, sig(kernel, ptrs, const), const, opts={"num_warps": nw, "num_stages": ns},
                    ones=("stride_ak", "stride_dyn", "stride_dbk"),
                    aligned=aligned,
                    async_copy=const["EVEN_KN"],
                )

    def test_pointwise_kernels(self):
        def build(kernel, ptrs, **const):
            sig = {name: ptrs.get(name, "i32") for name in kernel.arg_names if name not in const}
            return _offline_kernel(self, kernel, sig, const, opts={"enable_fp_fusion": False})

        for down in (False, True):
            for padded in (False, True):
                build(
                    gemm._moe_epilogue_bwd_kernel,
                    dict(grad_ptr="*fp32" if down else "*bf16", aux_ptr="*fp32", order_ptr="*i64",
                         weights_ptr="*fp32", offs_ptr="*i32", padded_ptr="*i32", dy_ptr="*bf16",
                         db_ptr="*fp32", dw_ptr="*fp32"),
                    BLOCK_M=16, BLOCK_N=32 if down and not padded else 64, DOWN=down,
                    WRITE_DY=True, WRITE_BIAS=True, WRITE_WEIGHTS=down,
                    PADDED=padded,
                )
        for width in (64, 1024, 2048, 4096):
            for save in (False, True):
                build(dit._adaln_fwd,
                      dict(X="*fp32", Shift="*bf16", Scale="*bf16", Out="*fp32", Stats="*fp32", Half="*bf16"),
                      EPS=1e-6, BLOCK_D=width, SAVE_STATS=save, WRITE_HALF=True)
            build(dit._adaln_dx, dict(X="*fp32", Scale="*bf16", Stats="*fp32", Grad="*bf16", DX="*fp32"),
                  BLOCK_D=width)
        for direct in (False, True):
            build(dit._adaln_param_grads, dict(X="*fp32", Stats="*fp32", Grad="*bf16", DShift="*fp32", DScale="*fp32"),
                  CHUNK=dit._TOKEN_CHUNK, BLOCK_D=dit._FEATURE_TILE, NEED_SHIFT=True, NEED_SCALE=True, DIRECT=direct)
            for f32, dtype in ((False, "*bf16"), (True, "*fp32")):
                build(dit._gated_bwd, dict(Gate="*bf16", Y=dtype, Grad="*fp32", DGate="*fp32", DY=dtype),
                      CHUNK=dit._TOKEN_CHUNK, BLOCK_D=dit._FEATURE_TILE,
                      FP32_PRODUCT=f32, NEED_GATE=True, NEED_Y=True, DIRECT=direct)
        for f32, dtype in ((False, "*bf16"), (True, "*fp32")):
            build(dit._gated_fwd, dict(X="*fp32", Gate="*bf16", Y=dtype, Out="*fp32"),
                  BLOCK=1024, FP32_PRODUCT=f32)
        for block_n in (32, 64, 128):
            for padded in (False, True):
                for reverse in (False, True):
                    for repeats in ((1,) if reverse else (1, 2, 3)):
                        build(bridge._permute_cast_kernel,
                              dict(X="*bf16" if reverse else "*fp32", Order="*i64", Raw="*i32", Pad="*i32",
                                   Out="*fp32" if reverse else "*bf16"),
                              BLOCK_M=16, BLOCK_N=block_n, BLOCK_E=16, PADDED=padded, REVERSE=reverse,
                              Repeats=repeats)
        for save in (False, True):
            build(bridge._padded_bias_gelu_kernel, dict(H="*bf16", Bias="*fp32", Raw="*i32", Pad="*i32", Pre="*fp32"),
                  BLOCK_M=16, BLOCK_N=32, BLOCK_E=16, HAS_BIAS=True, SAVE_PRE=save)
            build(bridge._unpad_weight_kernel,
                  dict(Y="*bf16", Bias="*fp32", Weights="*fp32", Order="*i64", Raw="*i32", Pad="*i32",
                       Shared="*bf16", Residual="*fp32", Gate="*bf16", Out="*fp32", Aux="*fp32"),
                  BLOCK_M=16, BLOCK_N=32, BLOCK_E=16, HAS_BIAS=True, HAS_SHARED=True, HAS_RESIDUAL=not save,
                  SAVE_AUX=save, T=256)
            build(router_ops._cosine_kernel,
                  dict(X="*fp32", Image="*i64", Centers="*fp32", Scores="*fp32", InvNorm="*fp32", Active="*i1"),
                  BLOCK_D=2048, ALL_COND=not save, SAVE=save)
            build(router_ops._corrector_silu_fwd,
                  dict(Ref="*bf16", Score="*bf16", Sample="*bf16", Token="*bf16", Out="*bf16", Pre="*bf16"),
                  BLOCK=256, ADD_TOKEN=save, SAVE=save, INTERPRET=False)
        build(router_ops._corrector_silu_bwd, dict(Grad="*bf16", Pre="*bf16", DInputs="*bf16", DSample="*bf16"),
              BLOCK_T=16, BLOCK_D=32, NEED_INPUTS=True, NEED_SAMPLE=True, INTERPRET=False)
        build(router_ops._cluster_means_kernel, dict(X="*fp32", Order="*i64", Ends="*i32", Mean="*fp32"),
              BLOCK_M=16, BLOCK_D=32)
        build(router_ops._cluster_means_bwd_kernel, dict(Grad="*fp32", Order="*i64", Ends="*i32", DX="*fp32"),
              BLOCK_M=16, BLOCK_D=32)


class TritonFastPathTests(unittest.TestCase):
    def _run(self, case, *, interpret):
        self.assertTrue(gemm.is_triton_available(), "Triton is required for acceleration validation")
        with tempfile.TemporaryDirectory(prefix="promoe-triton-test-") as tmp:
            env = {
                **os.environ, "TRITON_INTERPRET": str(int(interpret)), "TRITON_CACHE_DIR": tmp,
                "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "unittest", f"test.test_eager_triton_accel.{case}"],
                env=env, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
                timeout=600 if interpret else 1200,
            )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_interpreter(self):
        self._run("_InterpreterCases", interpret=True)

    def test_sm80_sm90_compile_without_spills(self):
        self._run("_OfflineCases", interpret=False)


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(loader.loadTestsFromTestCase(cls) for cls in (TrainingFastPathTests, TritonFastPathTests))
