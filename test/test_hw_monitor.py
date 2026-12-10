"""Unit tests for hw_monitor (MFU calibration, NVML GPU util, DDP reduction, zero side effects)."""

import os
import random
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import hw_monitor as hm
import train
from test import test_models_ProMoE_TC_corr_router as h


class _FakeNvmlReader:
    def __init__(self, samples):
        self._samples = list(samples)
        self._idx = 0
        self.closed = False

    def sample(self):
        if not self._samples:
            return None
        val = self._samples[min(self._idx, len(self._samples) - 1)]
        self._idx += 1
        return val

    def close(self):
        self.closed = True


class _FakeRamCache:
    def __init__(self, num_samples, counts):
        self.num_samples = num_samples
        self._counts = list(counts)
        self.calls = 0

    def cached_count(self):
        idx = min(self.calls, len(self._counts) - 1)
        self.calls += 1
        return self._counts[idx]


def _ddp_hw_monitor_worker(rank, world_size, init_file, out_path):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        # Rank 0 GPU util=80%/40%, Rank 1 GPU util=100%/60% -> exact 2-GPU mean 90%/50%.
        samples = [(80.0, 40.0)] if rank == 0 else [(100.0, 60.0)]
        mon = hm.TrainingHardwareMonitor(
            device=torch.device("cpu"),
            rank=rank,
            world_size=world_size,
            global_batch_size=256,
            step_flops_per_gpu=16.0e12 if rank == 0 else None,
            peak_tflops_per_gpu=312.0 if rank == 0 else None,
            enabled=True,
            nvml_reader=_FakeNvmlReader(samples),
        )
        mon.record_step_complete(0, log_interval=4)
        _ = mon.collect_window_metrics()
        for s in range(1, 5):
            mon.record_data_time(0.002)
            mon.record_step_complete(s, log_interval=4)
        metrics = mon.collect_window_metrics()
        if rank == 0:
            torch.save(metrics, out_path)
        mon.close()
    finally:
        dist.destroy_process_group()


class _CollectiveAndStatefulDummyModel(torch.nn.Module):
    """Mimics DiffMoE / regcombo models calling dist.all_reduce and mutating non-buffer state."""

    def __init__(self):
        super().__init__()
        self.in_channels = 4
        self.input_size = 4
        self.num_classes = 8
        self.proj = torch.nn.Linear(4 * 4 * 4, 4 * 4 * 4)
        self.cap_head = torch.nn.Linear(4 * 4 * 4, 4)
        self.expert_threshold = torch.ones(4)  # non-buffer tensor attribute (like DiffMoE)

    def forward(self, x, t, context=None, use_gradient_checkpointing=False):
        bs = x.shape[0]
        flat = x.reshape(bs, -1)
        # Unconditional collective (like DiffMoE.update_threshold) + guarded collective.
        self.expert_threshold = self.expert_threshold * 0.5 + 0.5
        dist.all_reduce(self.expert_threshold, op=dist.ReduceOp.SUM)
        self.expert_threshold = self.expert_threshold / dist.get_world_size()
        if dist.is_initialized():
            probe = torch.ones(1, device=x.device)
            dist.all_reduce(probe, op=dist.ReduceOp.SUM)
        out = self.proj(flat).reshape(bs, 4, 1, 4, 4)
        pred_c = self.cap_head(flat.detach())
        ones = torch.ones_like(pred_c)
        return out, "Capacity_Pred", [0], [ones], [pred_c], 0.1


def _ddp_rank0_collective_cal_worker(rank, world_size, init_file, out_path):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model = _CollectiveAndStatefulDummyModel()
        # Pre-populate an existing grad to confirm calibration does NOT touch live model grads.
        existing_grad = torch.full_like(model.proj.weight, 3.5)
        model.proj.weight.grad = existing_grad.clone()
        orig_thresh = model.expert_threshold.clone()

        flops = None
        if rank == 0:
            cfg_stub = SimpleNamespace(model_name="DiffMoE_B", num_train_timesteps=1000)
            fwd_fn = train._make_flops_calibration_forward(cfg_stub, global_seed=0, calibration_step=0)
            flops = hm.calibrate_step_flops_per_gpu(
                model,
                local_batch_size=8,
                grad_mix=1,
                param_dtype=torch.float32,
                use_amp=False,
                forward_fn=fwd_fn,
                cal_batch_size=2,
            )
        # Rank 1 enters barrier directly while rank 0 calibrated; must NOT deadlock.
        dist.barrier()
        if rank == 0:
            torch.save(
                {
                    "flops": flops,
                    "grad_preserved": bool(torch.equal(model.proj.weight.grad, existing_grad)),
                    "thresh_preserved": bool(torch.equal(model.expert_threshold, orig_thresh)),
                    "dist_restored": bool(dist.is_initialized() and dist.get_world_size() == world_size),
                },
                out_path,
            )
    finally:
        dist.destroy_process_group()


class PeakTflopsAndSwitchTests(unittest.TestCase):
    def test_gpu_peak_tflops_lookup_and_env_override(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(hm.ENV_GPU_PEAK_TFLOPS, None)
            self.assertEqual(
                hm.lookup_gpu_peak_tflops("NVIDIA A100-SXM4-80GB", torch.bfloat16, use_amp=True),
                312.0,
            )
            self.assertEqual(
                hm.lookup_gpu_peak_tflops("NVIDIA A100-PCIE-40GB", torch.float32, use_amp=False, allow_tf32=True),
                156.0,
            )
            self.assertEqual(
                hm.lookup_gpu_peak_tflops("NVIDIA A100-SXM4-80GB", torch.float32, use_amp=False, allow_tf32=False),
                19.5,
            )
            self.assertEqual(
                hm.lookup_gpu_peak_tflops("NVIDIA H100 80GB HBM3", torch.bfloat16, use_amp=True),
                989.5,
            )
            self.assertEqual(
                hm.lookup_gpu_peak_tflops("NVIDIA H100 PCIe", torch.bfloat16, use_amp=True),
                756.5,
            )
            self.assertEqual(
                hm.lookup_gpu_peak_tflops("NVIDIA H200", torch.bfloat16, use_amp=True),
                989.5,
            )
            self.assertEqual(
                hm.lookup_gpu_peak_tflops("NVIDIA H20", torch.bfloat16, use_amp=True),
                148.0,
            )
            self.assertEqual(
                hm.lookup_gpu_peak_tflops("NVIDIA B200", torch.bfloat16, use_amp=True),
                2250.0,
            )
            self.assertEqual(
                hm.lookup_gpu_peak_tflops("NVIDIA L40S", torch.bfloat16, use_amp=True),
                362.05,
            )
            self.assertEqual(
                hm.lookup_gpu_peak_tflops("NVIDIA GeForce RTX 4090", torch.bfloat16, use_amp=True),
                165.2,
            )
            self.assertIsNone(hm.lookup_gpu_peak_tflops("Unknown Custom GPU", torch.bfloat16, use_amp=True))

        with mock.patch.dict(os.environ, {hm.ENV_GPU_PEAK_TFLOPS: "400.0"}):
            self.assertEqual(hm.lookup_gpu_peak_tflops("Unknown GPU"), 400.0)

        with mock.patch.dict(os.environ, {hm.ENV_GPU_PEAK_TFLOPS: "-1"}):
            with self.assertRaises(ValueError):
                hm.lookup_gpu_peak_tflops("NVIDIA A100")

    def test_enable_switch_validation(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(hm.ENV_HW_MONITOR_ENABLED, None)
            self.assertTrue(hm.is_hw_monitor_enabled())
        with mock.patch.dict(os.environ, {hm.ENV_HW_MONITOR_ENABLED: "0"}):
            self.assertFalse(hm.is_hw_monitor_enabled())
        with mock.patch.dict(os.environ, {hm.ENV_HW_MONITOR_ENABLED: "1"}):
            self.assertTrue(hm.is_hw_monitor_enabled())
        with mock.patch.dict(os.environ, {hm.ENV_HW_MONITOR_ENABLED: "maybe"}):
            with self.assertRaises(ValueError):
                hm.is_hw_monitor_enabled()


class ZeroSideEffectCalibrationTests(unittest.TestCase):
    def test_calibration_scales_linearly_and_has_zero_training_side_effect(self):
        def _build():
            torch.manual_seed(123)
            return h.perturb_correctors(
                h.perturb(
                    h.build_clean_corr(
                        align_lam=5e-4, teacher_input="estimated", align_detach_base=True
                    )
                )
            ).train()

        cfg_stub = SimpleNamespace(
            model_name="ProMoE_TC_B_clean_route_corr_router",
            num_train_timesteps=1000,
        )

        # Reference model without calibration.
        random.seed(99)
        np.random.seed(99)
        torch.manual_seed(99)
        m_ref = _build()
        py_before = random.getstate()
        np_before = np.random.get_state()
        th_before = torch.get_rng_state()

        # Calibrated model starting from identical state.
        random.setstate(py_before)
        np.random.set_state(np_before)
        torch.set_rng_state(th_before)
        m_cal = _build()
        fwd_fn = train._make_flops_calibration_forward(cfg_stub, global_seed=0, calibration_step=0)

        flops_g1 = hm.calibrate_step_flops_per_gpu(
            m_cal,
            local_batch_size=8,
            grad_mix=1,
            param_dtype=torch.float32,
            use_amp=False,
            forward_fn=fwd_fn,
            cal_batch_size=4,
        )
        flops_g2 = hm.calibrate_step_flops_per_gpu(
            m_cal,
            local_batch_size=8,
            grad_mix=2,
            param_dtype=torch.float32,
            use_amp=False,
            forward_fn=fwd_fn,
            cal_batch_size=4,
        )
        self.assertIsNotNone(flops_g1)
        self.assertGreater(flops_g1, 0.0)
        self.assertAlmostEqual(flops_g2, 2.0 * flops_g1, places=4)

        # RNG states, weights, buffers, and gradients must be 100% untouched.
        self.assertEqual(random.getstate(), py_before)
        self.assertTrue(np.array_equal(np.random.get_state()[1], np_before[1]))
        self.assertTrue(torch.equal(torch.get_rng_state(), th_before))
        for (k1, p1), (k2, p2) in zip(m_ref.named_parameters(), m_cal.named_parameters()):
            self.assertEqual(k1, k2)
            self.assertTrue(torch.equal(p1, p2))
            self.assertIsNone(p2.grad)
        for (k1, b1), (k2, b2) in zip(m_ref.named_buffers(), m_cal.named_buffers()):
            self.assertEqual(k1, k2)
            self.assertTrue(torch.equal(b1, b2))

        # Running a real training step on both models yields 100% bit-identical loss and grads.
        def _real_step(model):
            torch.manual_seed(777)
            z = torch.randn(4, 4, 1, 8, 8)
            noise = torch.randn_like(z)
            sigma = torch.linspace(0.2, 0.8, 4).view(4, 1, 1, 1)
            t = sigma.reshape(-1) * 1000.0
            y = torch.tensor([0, 1, 2, 1000])
            noised = (1.0 - sigma.view(4, 1, 1, 1, 1)) * z + sigma.view(4, 1, 1, 1, 1) * noise
            gen = torch.Generator().manual_seed(5)
            out = model(
                noised,
                t,
                y,
                clean_route_z=z,
                clean_route_noise=noise,
                clean_route_sigma=sigma,
                corr_router_sigma=sigma,
                corr_router_generator=gen,
            )
            pred, _ = out.chunk(2, dim=1)
            loss = (pred.unsqueeze(2) - (noise - z)).square().mean()
            loss.backward()
            grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
            return loss.detach(), grads

        l_ref, g_ref = _real_step(m_ref)
        l_cal, g_cal = _real_step(m_cal)
        self.assertTrue(torch.equal(l_ref, l_cal))
        self.assertEqual(set(g_ref.keys()), set(g_cal.keys()))
        for k in g_ref:
            self.assertTrue(torch.equal(g_ref[k], g_cal[k]), msg=k)


class MonitorMetricsAndFormattingTests(unittest.TestCase):
    def test_exact_mfu_timing_ckpt_exclusion_and_ram_cache_latch(self):
        fake_clock = {"t": 100.0}

        def _fake_perf():
            return fake_clock["t"]

        nvml = _FakeNvmlReader([(80.0, 40.0), (90.0, 50.0), (100.0, 60.0), (90.0, 50.0)])
        ram_cache = _FakeRamCache(num_samples=100, counts=[50, 100, 100])

        with mock.patch.object(hm.time, "perf_counter", side_effect=_fake_perf):
            mon = hm.TrainingHardwareMonitor(
                device=torch.device("cpu"),
                rank=0,
                world_size=1,
                global_batch_size=256,
                step_flops_per_gpu=15.6e12,  # 15.6 TFLOPs/step -> at 0.25s/step = 62.4 TFLOPS = 20.0% of 312
                peak_tflops_per_gpu=312.0,
                gpu_name="NVIDIA A100-SXM4-80GB",
                enabled=True,
                nvml_reader=nvml,
            )
            mon.reset_window()
            # Step 0 warmup: excluded from step_ms / mfu_pct.
            mon.record_data_time(0.999)
            mon.record_step_complete(0, log_interval=4)
            m0 = mon.collect_window_metrics(ram_cache=ram_cache)
            self.assertNotIn("mfu_pct", m0)
            self.assertNotIn("step_ms", m0)
            self.assertAlmostEqual(m0["ram_cache_fill_pct"], 50.0)
            self.assertEqual(ram_cache.calls, 1)

            # Steps 1..4: 4 steps * 0.25s = 1.00s compute + 5.00s checkpoint save excluded.
            for s in range(1, 5):
                mon.record_data_time(0.010)
                fake_clock["t"] += 0.25
                mon.record_step_complete(s, log_interval=4)
            fake_clock["t"] += 5.0
            mon.exclude_elapsed(5.0)
            m4 = mon.collect_window_metrics(ram_cache=ram_cache)

            self.assertAlmostEqual(m4["step_ms"], 250.0, places=3)
            self.assertAlmostEqual(m4["data_ms"], 10.0, places=3)
            self.assertAlmostEqual(m4["imgs_per_sec"], 1024.0, places=3)
            self.assertAlmostEqual(m4["achieved_tflops"], 62.4, places=3)
            self.assertAlmostEqual(m4["mfu_pct"], 20.0, places=3)
            self.assertAlmostEqual(m4["gpu_util_pct"], 92.5, places=3)
            self.assertAlmostEqual(m4["gpu_mem_util_pct"], 52.5, places=3)
            self.assertAlmostEqual(m4["ram_cache_fill_pct"], 100.0, places=3)
            self.assertEqual(ram_cache.calls, 2)

            # Next window: ram_cache latched at 100% without rescanning state.bin.
            fake_clock["t"] += 1.0
            for s in range(5, 9):
                mon.record_step_complete(s, log_interval=4)
            m8 = mon.collect_window_metrics(ram_cache=ram_cache)
            self.assertAlmostEqual(m8["ram_cache_fill_pct"], 100.0)
            self.assertEqual(ram_cache.calls, 2)
            mon.close()
            self.assertTrue(nvml.closed)

    def test_format_loss_log_and_tensorboard_contract(self):
        loss_dict = {
            "mse_loss": torch.tensor(0.75),
            "total_loss": torch.tensor(0.75),
        }
        plain = train.format_loss_log(3, 100, loss_dict)
        self.assertEqual(plain, "epoch 3-step 100 mse_loss: 0.7500 total_loss: 0.7500")

        hw_metrics = {
            "mfu_pct": 21.4,
            "gpu_util_pct": 94.5,
            "gpu_mem_util_pct": 48.2,
            "achieved_tflops": 66.8,
            "step_ms": 240.3,
            "data_ms": 1.2,
            "imgs_per_sec": 1065.3,
            "ram_cache_fill_pct": 100.0,
        }
        with_hw = train.format_loss_log(3, 100, loss_dict, hw_metrics=hw_metrics)
        self.assertEqual(
            with_hw,
            "epoch 3-step 100 mse_loss: 0.7500 total_loss: 0.7500 | "
            "mfu: 21.4% gpu_util: 94.5% gpu_mem_util: 48.2% tflops: 66.8 "
            "step_ms: 240.3 data_ms: 1.2 imgs/s: 1065.3 ram_cache: 100.0%",
        )

        scalars = []

        class _FakeWriter:
            def add_scalar(self, tag, val, step):
                scalars.append((tag, val, step))

        hm.write_hw_metrics_to_tensorboard(_FakeWriter(), hw_metrics, 100)
        tags = {t: v for t, v, s in scalars if s == 100}
        self.assertAlmostEqual(tags["Perf/mfu_pct"], 21.4)
        self.assertAlmostEqual(tags["Perf/gpu_util_pct"], 94.5)
        self.assertAlmostEqual(tags["Perf/gpu_mem_util_pct"], 48.2)
        self.assertAlmostEqual(tags["Perf/achieved_tflops_per_gpu"], 66.8)
        self.assertAlmostEqual(tags["Perf/step_ms"], 240.3)
        self.assertAlmostEqual(tags["Perf/data_ms"], 1.2)
        self.assertAlmostEqual(tags["Perf/imgs_per_sec"], 1065.3)
        self.assertAlmostEqual(tags["Perf/ram_cache_fill_pct"], 100.0)

    def test_ddp_multi_rank_nvml_reduction(self):
        with tempfile.TemporaryDirectory() as tmp:
            init_file = os.path.join(tmp, "ddp_init")
            out_path = os.path.join(tmp, "metrics.pt")
            mp.spawn(
                _ddp_hw_monitor_worker,
                args=(2, init_file, out_path),
                nprocs=2,
                join=True,
            )
            metrics = torch.load(out_path, weights_only=False)
            self.assertAlmostEqual(metrics["gpu_util_pct"], 90.0, places=3)
            self.assertAlmostEqual(metrics["gpu_mem_util_pct"], 50.0, places=3)
            self.assertIn("mfu_pct", metrics)
            self.assertGreater(metrics["mfu_pct"], 0.0)

    def test_rank0_calibration_does_not_deadlock_ddp_on_collective_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            init_file = os.path.join(tmp, "ddp_cal_init")
            out_path = os.path.join(tmp, "cal_result.pt")
            mp.spawn(
                _ddp_rank0_collective_cal_worker,
                args=(2, init_file, out_path),
                nprocs=2,
                join=True,
            )
            res = torch.load(out_path, weights_only=False)
            self.assertIsNotNone(res["flops"])
            self.assertGreater(res["flops"], 0.0)
            self.assertTrue(res["grad_preserved"])
            self.assertTrue(res["thresh_preserved"])
            self.assertTrue(res["dist_restored"])

    def test_nvml_resolve_handle_never_guesses_index_when_cuda_visible_devices_set(self):
        class _FailLib:
            def __init__(self, accept_uuid=None):
                self.index_calls = []
                self.uuid_calls = []
                self.accept_uuid = accept_uuid

            def nvmlDeviceGetHandleByUUID(self, raw_uuid, out_ptr):
                decoded = raw_uuid.decode("utf-8")
                self.uuid_calls.append(decoded)
                if self.accept_uuid is not None and decoded == self.accept_uuid:
                    out_ptr._obj.value = 0x1234
                    return 0
                return 1  # fail

            def nvmlDeviceGetHandleByIndex_v2(self, idx, _out):
                self.index_calls.append(idx)
                return 1  # fail

            def nvmlDeviceGetCount_v2(self, out_ptr):
                out_ptr._obj.value = 4
                return 0

        # Numeric or empty CUDA_VISIBLE_DEVICES must NEVER guess NVML index after UUID fails.
        for visible_val in ("4,5", ""):
            fake_lib = _FailLib()
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": visible_val}):
                with (
                    mock.patch.object(torch.cuda, "get_device_properties", side_effect=RuntimeError("no cuda")),
                    mock.patch.object(torch.cuda, "device_count", return_value=1),
                ):
                    handle = hm._NvmlReader._resolve_handle(fake_lib, 0)
            self.assertIsNone(handle, msg=f"visible={visible_val!r}")
            self.assertEqual(fake_lib.index_calls, [], msg=f"visible={visible_val!r}")

        # Explicit GPU UUID in CUDA_VISIBLE_DEVICES resolves cleanly via UUID without touching index.
        fake_lib_uuid = _FailLib(accept_uuid="GPU-1111-2222")
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-0000,GPU-1111-2222"}):
            with mock.patch.object(torch.cuda, "get_device_properties", side_effect=RuntimeError("no cuda")):
                handle_uuid = hm._NvmlReader._resolve_handle(fake_lib_uuid, 1)
        self.assertIsNotNone(handle_uuid)
        self.assertEqual(fake_lib_uuid.uuid_calls, ["GPU-1111-2222"])
        self.assertEqual(fake_lib_uuid.index_calls, [])

        # Also when CUDA_VISIBLE_DEVICES is unset on a multi-GPU host (even with
        # CUDA_DEVICE_ORDER=PCI_BUS_ID), never guess NVML index after UUID fails.
        for extra_env in [{}, {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}]:
            fake_lib2 = _FailLib()
            with mock.patch.dict(os.environ, extra_env, clear=False):
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                if "CUDA_DEVICE_ORDER" not in extra_env:
                    os.environ.pop("CUDA_DEVICE_ORDER", None)
                with (
                    mock.patch.object(torch.cuda, "get_device_properties", side_effect=RuntimeError("no cuda")),
                    mock.patch.object(torch.cuda, "device_count", return_value=4),
                ):
                    handle2 = hm._NvmlReader._resolve_handle(fake_lib2, 0)
            self.assertIsNone(handle2)
            self.assertEqual(fake_lib2.index_calls, [])

    def test_cached_moe_gemm_status_formatting_and_zero_probe(self):
        from models import moe_grouped_gemm as mg

        clean_env = {}
        with mock.patch.dict(os.environ, clean_env, clear=False):
            for k in (
                mg.ENV_MOE_GROUPED_GEMM,
                mg.ENV_MOE_GROUPED_GEMM_BACKEND,
                mg.ENV_MOE_GROUPED_GEMM_ALLOW_SM80,
            ):
                os.environ.pop(k, None)

            mg.clear_capability_cache()
            try:
                with (
                    mock.patch.object(
                        mg,
                        "probe_grouped_mm_support",
                        side_effect=AssertionError("must not probe"),
                    ),
                    mock.patch.object(torch.cuda, "is_initialized", return_value=False),
                    mock.patch.object(
                        torch.cuda,
                        "current_device",
                        side_effect=AssertionError("must not lazy-init CUDA"),
                    ),
                ):
                    with mg.moe_grouped_gemm_override(False):
                        self.assertEqual(mg.get_cached_grouped_gemm_status(torch.device("cuda", 0)), "off")
                    with mg.moe_grouped_gemm_override(True):
                        self.assertEqual(mg.get_cached_grouped_gemm_status(None), "cpu")
                        self.assertEqual(mg.get_cached_grouped_gemm_status(torch.device("cpu")), "cpu")
                        # Unindexed CUDA device never triggers torch.cuda.current_device() before CUDA init.
                        self.assertEqual(mg.get_cached_grouped_gemm_status(torch.device("cuda")), "none")
                        self.assertEqual(mg.get_cached_grouped_gemm_status(torch.device("cuda", 0)), "none")

                        # Populating startup probe cache alone (without any MoE dispatch, e.g., dense DiT)
                        # must STILL report "none" rather than falsely claiming "triton".
                        key = (0, mg.resolve_moe_grouped_gemm_backend(), False)
                        with mg._CAPABILITY_LOCK:
                            mg._CAPABILITY_CACHE[key] = mg.GroupedMmCapability(
                                supported=True, backend="triton", reason="mock"
                            )
                        self.assertEqual(mg.get_cached_grouped_gemm_status(torch.device("cuda", 0)), "none")

                    # Actual runtime MoE dispatch records the real executed backend.
                    fake_cuda_bf16 = SimpleNamespace(
                        is_cuda=True,
                        device=torch.device("cuda", 0),
                        dtype=torch.bfloat16,
                        numel=lambda: 16,
                    )
                    fake_cuda_fp32 = SimpleNamespace(
                        is_cuda=True,
                        device=torch.device("cuda", 0),
                        dtype=torch.float32,
                        numel=lambda: 16,
                    )
                    triton_cap = mg.GroupedMmCapability(
                        supported=True, op=lambda *a, **kw: None, backend="triton", reason="mock"
                    )
                    cutlass_cap = mg.GroupedMmCapability(
                        supported=True, op=lambda *a, **kw: None, backend="cutlass", reason="mock"
                    )
                    failed_cap = mg.GroupedMmCapability(supported=False, reason="probe failed")

                    with (
                        mock.patch.object(mg, "experts_are_homogeneous_moe_mlp", return_value=True),
                        mock.patch.object(mg, "probe_grouped_mm_support", return_value=triton_cap),
                    ):
                        ok, cap = mg.can_use_grouped_gemm(torch.nn.ModuleList(), fake_cuda_bf16)
                        self.assertTrue(ok)
                        self.assertIs(cap, triton_cap)
                    self.assertEqual(mg.get_cached_grouped_gemm_status(torch.device("cuda", 0)), "triton")
                    # Once CUDA is initialized, unindexed torch.device("cuda") resolves via current_device().
                    with (
                        mock.patch.object(torch.cuda, "is_initialized", return_value=True),
                        mock.patch.object(torch.cuda, "current_device", return_value=0),
                    ):
                        self.assertEqual(mg.get_cached_grouped_gemm_status(torch.device("cuda")), "triton")

                    # Calibration override(False) must NOT clobber the recorded live dispatch backend.
                    with mg.moe_grouped_gemm_override(False):
                        ok_ov, _ = mg.can_use_grouped_gemm(torch.nn.ModuleList(), fake_cuda_bf16)
                        self.assertFalse(ok_ov)
                    self.assertEqual(mg.get_cached_grouped_gemm_status(torch.device("cuda", 0)), "triton")

                    # Monitor reports cached CUDA runtime backend in collect_window_metrics; CPU omits it.
                    mon_cpu = hm.TrainingHardwareMonitor(
                        device=torch.device("cpu"),
                        rank=0,
                        world_size=1,
                        global_batch_size=256,
                        enabled=True,
                        nvml_reader=_FakeNvmlReader([(80.0, 40.0)]),
                    )
                    self.assertNotIn("moe_gemm", mon_cpu.collect_window_metrics())

                    mon = hm.TrainingHardwareMonitor(
                        device=torch.device("cuda", 0),
                        rank=0,
                        world_size=1,
                        global_batch_size=256,
                        enabled=True,
                        nvml_reader=_FakeNvmlReader([(95.0, 50.0)]),
                    )
                    metrics = mon.collect_window_metrics()
                    self.assertEqual(metrics["moe_gemm"], "triton")
                    self.assertIn("gemm: triton", hm.format_hw_metrics(metrics))

                    scalars = []

                    class _FakeWriter:
                        def add_scalar(self, tag, val, step):
                            scalars.append((tag, val, step))

                    hm.write_hw_metrics_to_tensorboard(_FakeWriter(), metrics, 50)
                    self.assertGreater(len(scalars), 0)
                    self.assertTrue(all(isinstance(v, float) for _, v, _ in scalars))

                    # Verify cutlass, fallback (heterogeneous & failed probe), and fp32 transitions.
                    with (
                        mock.patch.object(mg, "experts_are_homogeneous_moe_mlp", return_value=True),
                        mock.patch.object(mg, "probe_grouped_mm_support", return_value=cutlass_cap),
                    ):
                        ok_c, _ = mg.can_use_grouped_gemm(torch.nn.ModuleList(), fake_cuda_bf16)
                        self.assertTrue(ok_c)
                    self.assertEqual(mg.get_cached_grouped_gemm_status(torch.device("cuda", 0)), "cutlass")

                    with (
                        mock.patch.object(mg, "experts_are_homogeneous_moe_mlp", return_value=False),
                    ):
                        ok_h, _ = mg.can_use_grouped_gemm(torch.nn.ModuleList(), fake_cuda_bf16)
                        self.assertFalse(ok_h)
                    self.assertEqual(mg.get_cached_grouped_gemm_status(torch.device("cuda", 0)), "fallback")

                    with (
                        mock.patch.object(mg, "experts_are_homogeneous_moe_mlp", return_value=True),
                        mock.patch.object(mg, "probe_grouped_mm_support", return_value=failed_cap),
                    ):
                        ok_f, _ = mg.can_use_grouped_gemm(torch.nn.ModuleList(), fake_cuda_bf16)
                        self.assertFalse(ok_f)
                    self.assertEqual(mg.get_cached_grouped_gemm_status(torch.device("cuda", 0)), "fallback")

                    ok_fp32, _ = mg.can_use_grouped_gemm(torch.nn.ModuleList(), fake_cuda_fp32)
                    self.assertFalse(ok_fp32)
                    self.assertEqual(mg.get_cached_grouped_gemm_status(torch.device("cuda", 0)), "fp32")
            finally:
                mg.clear_capability_cache()


if __name__ == "__main__":
    unittest.main()
