"""Unit & DDP tests for StepForwardTimer per-forward, backward, and total step timing."""

import copy
import socket
import unittest
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from hw_monitor import (
    STEP_TIMING_FWD_KEYS,
    StepForwardTimer,
    detect_teacher_kind,
    format_step_timing_log,
    write_step_timing_to_tensorboard,
)
from test import test_models_ProMoE_TC_corr_router as h
from test.test_clean_route_mechanisms import build as build_mech_arm


class _FakeCudaEvent:
    """Deterministic fake CUDA Event driven by a virtual millisecond clock."""

    def __init__(self, clock):
        self._clock = clock
        self.t_ms = None

    def record(self):
        self.t_ms = float(self._clock[0])

    def elapsed_time(self, other):
        assert self.t_ms is not None and other.t_ms is not None
        return other.t_ms - self.t_ms


class _FakeWriter:
    def __init__(self):
        self.scalars = []

    def add_scalar(self, tag, value, step):
        self.scalars.append((tag, float(value), int(step)))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_worker(rank: int, world_size: int, port: int, results):
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        # Rank 0 runs fused clean teacher (3 passes); Rank 1 drops all references
        # under zero mode so it takes the standalone teacher branch (2 passes).
        # Fixed-schema all_reduce must stay in lockstep without deadlock.
        drop_prob = 0.25 if rank == 0 else 0.999999
        model = h.perturb_correctors(h.perturb(h.build_clean_corr(
            teacher_input="clean",
            align_lam=5e-4,
            align_detach_base=True,
            corr_overrides=dict(no_reference_prob=drop_prob),
        )))
        clock = [0.0]
        sync_calls = [0]

        def make_ev():
            return _FakeCudaEvent(clock)

        def sync():
            sync_calls[0] += 1

        timer = StepForwardTimer(
            device=torch.device("cpu"),
            rank=rank,
            world_size=world_size,
            teacher_kind=detect_teacher_kind(model),
            enabled=True,
            event_factory=make_ev,
            sync_fn=sync,
        )
        orig_run = model._run

        def advancing_run(*args, **kwargs):
            out = orig_run(*args, **kwargs)
            clock[0] += 10.0 if rank == 0 else 20.0
            return out

        model._run = advancing_run

        x, t, z, noise, sigma = h.batch()
        inputs = h.model_inputs("clean_corr", h.LABELS, z, noise, sigma)
        timer.begin_step(active=True)
        timer.record_data_time(0.002 if rank == 0 else 0.004)
        timer.begin_microbatch_compute()
        torch.manual_seed(h.DROPOUT_SEED)
        with timer.instrument_model(model):
            out = model(x, t, **inputs)
            loss = out.float().square().mean()
        with timer.measure_backward():
            loss.backward()
            clock[0] += 30.0 if rank == 0 else 50.0
        with timer.measure_optimizer():
            clock[0] += 4.0 if rank == 0 else 6.0
        metrics = timer.finish_step(grad_mix=1)
        results.put((rank, metrics, sync_calls[0], model._run is advancing_run))
    finally:
        dist.destroy_process_group()


class StepForwardTimerTests(unittest.TestCase):
    def test_detect_teacher_kind_covers_all_teacher_and_non_teacher_models(self):
        self.assertEqual(detect_teacher_kind(h.build_clean_corr(teacher_input="estimated")), "estimated")
        self.assertEqual(detect_teacher_kind(h.build_clean_corr(teacher_input="clean")), "clean")
        self.assertEqual(detect_teacher_kind(h.build_clean_route()), "clean")
        self.assertEqual(detect_teacher_kind(build_mech_arm(1)), "dual")
        self.assertEqual(detect_teacher_kind(build_mech_arm(2)), "clean")
        self.assertEqual(detect_teacher_kind(build_mech_arm(3)), "clean")
        self.assertIsNone(detect_teacher_kind(h.build_corr()))
        self.assertIsNone(detect_teacher_kind(h.build_conference()))

    def test_estimated_and_clean_teacher_classification_log_tb_and_zero_side_effect(self):
        for teacher_input, expected_passes, expected_slots in (
            ("estimated", 4, ("ref_prev", "ref_est", "teacher", "student")),
            ("clean", 3, ("ref_prev", "ref_teacher", "student")),
        ):
            with self.subTest(teacher_input=teacher_input):
                model = h.perturb_correctors(h.perturb(h.build_clean_corr(
                    teacher_input=teacher_input,
                    align_lam=5e-4,
                    align_detach_base=True,
                    corr_overrides=dict(reference_dropout_mode="null_class", no_reference_prob=0.25),
                )))
                baseline = copy.deepcopy(model)
                x, t, z, noise, sigma = h.batch()

                # Un-instrumented reference step.
                baseline.zero_grad(set_to_none=True)
                torch.manual_seed(h.DROPOUT_SEED)
                base_out = baseline(x, t, **h.model_inputs("clean_corr", h.LABELS, z, noise, sigma))
                base_out.float().square().mean().backward()
                base_grads = {n: p.grad.detach().clone() for n, p in baseline.named_parameters() if p.grad is not None}

                # Instrumented log step.
                timer = StepForwardTimer(
                    device=torch.device("cpu"),
                    teacher_kind=detect_teacher_kind(model),
                    enabled=True,
                )
                model.zero_grad(set_to_none=True)
                self.assertNotIn("_run", model.__dict__)
                timer.begin_step(active=True)
                timer.record_data_time(0.0015)
                timer.begin_microbatch_compute()
                torch.manual_seed(h.DROPOUT_SEED)
                with timer.instrument_model(model):
                    out = model(x, t, **h.model_inputs("clean_corr", h.LABELS, z, noise, sigma))
                self.assertNotIn("_run", model.__dict__)
                with timer.measure_backward():
                    out.float().square().mean().backward()
                with timer.measure_optimizer():
                    pass
                metrics = timer.finish_step(grad_mix=1)

                # Zero numerical side effect (bit-exact output and gradients).
                torch.testing.assert_close(out, base_out, rtol=0, atol=0)
                for name, g in base_grads.items():
                    torch.testing.assert_close(dict(model.named_parameters())[name].grad, g, rtol=0, atol=0, msg=name)

                self.assertIsNotNone(metrics)
                self.assertFalse(timer.active)
                self.assertEqual(metrics["teacher_kind"], teacher_input)
                self.assertEqual(metrics["fwd_passes_per_microbatch"], float(expected_passes))
                for key in STEP_TIMING_FWD_KEYS:
                    if key in expected_slots:
                        self.assertEqual(metrics[f"count_{key}"], 1.0, key)
                        self.assertGreater(metrics[f"fwd_{key}_ms"], 0.0, key)
                    else:
                        self.assertEqual(metrics[f"count_{key}"], 0.0, key)
                        self.assertEqual(metrics[f"fwd_{key}_ms"], 0.0, key)
                self.assertAlmostEqual(
                    metrics["fwd_total_ms"],
                    sum(metrics[f"fwd_{k}_ms"] for k in expected_slots),
                    places=6,
                )
                self.assertGreater(metrics["bwd_ms"], 0.0)
                self.assertGreaterEqual(
                    metrics["step_total_ms"],
                    metrics["data_ms"] + metrics["fwd_total_ms"] + metrics["bwd_ms"] + metrics["opt_ms"] - 1e-6,
                )

                line = format_step_timing_log(1000, metrics)
                self.assertIn(f"[StepTiming] step=1000 teacher={teacher_input} fwd_passes={expected_passes}", line)
                for idx, slot in enumerate(expected_slots, start=1):
                    self.assertIn(f"fwd{idx}_{slot}_ms=", line)
                for token in ("fwd_total_ms=", "bwd_ms=", "opt_ms=", "data_ms=", "step_total_ms="):
                    self.assertIn(token, line)

                writer = _FakeWriter()
                write_step_timing_to_tensorboard(writer, metrics, 1000)
                tags = {tag for tag, _, _ in writer.scalars}
                for slot in expected_slots:
                    expected_tag = "Perf/step_timing_student_fwd_ms" if slot == "student" else f"Perf/step_timing_{slot}_ms"
                    self.assertIn(expected_tag, tags)
                for required_tag in (
                    "Perf/step_timing_fwd_passes",
                    "Perf/step_timing_fwd_total_ms",
                    "Perf/step_timing_bwd_ms",
                    "Perf/step_timing_opt_ms",
                    "Perf/step_timing_data_ms",
                    "Perf/step_timing_step_total_ms",
                ):
                    self.assertIn(required_tag, tags)

    def test_all_special_teacher_modes_classify_exact_pass_slots(self):
        cases = [
            (
                "clean_same_noise",
                h.build_clean_corr(teacher_input="clean", corr_overrides=dict(previous_state_mode="same_noise")),
                "clean_corr",
                ("ref_teacher", "student"),
            ),
            (
                "clean_current",
                h.build_clean_corr(teacher_input="clean", corr_overrides=dict(reference_mode="current")),
                "clean_corr",
                ("ref_teacher", "student"),
            ),
            (
                "clean_current_refined",
                h.build_clean_corr(teacher_input="clean", corr_overrides=dict(reference_mode="current_refined")),
                "clean_corr",
                ("ref_est", "ref_teacher", "student"),
            ),
            (
                "clean_current_history",
                h.build_clean_corr(teacher_input="clean", corr_overrides=dict(reference_mode="current_history")),
                "clean_corr",
                ("ref_prev", "ref_est", "ref_teacher", "student"),
            ),
            (
                "estimated_current_history",
                h.build_clean_corr(teacher_input="estimated", corr_overrides=dict(reference_mode="current_history")),
                "clean_corr",
                ("ref_prev", "ref_est", "ref_refine", "teacher", "student"),
            ),
            (
                "clean_zero_all_dropped",
                h.build_clean_corr(teacher_input="clean", corr_overrides=dict(no_reference_prob=0.999999)),
                "clean_corr",
                ("teacher", "student"),
            ),
            (
                "standalone_clean_route",
                h.build_clean_route(),
                "clean_route",
                ("teacher", "student"),
            ),
            (
                "dual_teacher",
                build_mech_arm(1),
                "clean_corr",
                ("ref_prev", "ref_est", "teacher", "student"),
            ),
        ]
        x, t, z, noise, sigma = h.batch()
        for name, model, kind, expected_slots in cases:
            with self.subTest(case=name):
                timer = StepForwardTimer(
                    device=torch.device("cpu"),
                    teacher_kind=detect_teacher_kind(model),
                    enabled=True,
                )
                timer.begin_step(active=True)
                timer.begin_microbatch_compute()
                torch.manual_seed(h.DROPOUT_SEED)
                with timer.instrument_model(model):
                    out = model(x, t, **h.model_inputs(kind, h.LABELS, z, noise, sigma))
                with timer.measure_backward():
                    out.float().square().mean().backward()
                metrics = timer.finish_step(grad_mix=1)
                observed = tuple(k for k in STEP_TIMING_FWD_KEYS if metrics[f"count_{k}"] > 0)
                self.assertEqual(observed, expected_slots, msg=name)
                self.assertEqual(metrics["fwd_passes_per_microbatch"], float(len(expected_slots)))

    def test_cuda_event_mode_syncs_once_on_log_step_zero_on_non_log_and_grad_mix_no_double_count(self):
        model = h.build_clean_corr(teacher_input="estimated", align_lam=5e-4)
        clock = [0.0]
        sync_calls = [0]
        events_created = [0]

        def make_ev():
            events_created[0] += 1
            return _FakeCudaEvent(clock)

        def sync():
            sync_calls[0] += 1

        timer = StepForwardTimer(
            device=torch.device("cpu"),
            teacher_kind="estimated",
            enabled=True,
            event_factory=make_ev,
            sync_fn=sync,
        )
        x, t, z, noise, sigma = h.batch()

        # Non-log step: zero events, zero syncs, returns None.
        timer.begin_step(active=False)
        timer.record_data_time(0.010)
        timer.begin_microbatch_compute()
        with timer.instrument_model(model):
            out = model(x, t, **h.model_inputs("clean_corr", h.LABELS, z, noise, sigma))
        with timer.measure_backward():
            out.float().square().mean().backward()
        with timer.measure_optimizer():
            pass
        self.assertIsNone(timer.finish_step(grad_mix=1))
        self.assertEqual(events_created[0], 0)
        self.assertEqual(sync_calls[0], 0)

        # Log step with grad_mix=2: exact per-pass sum, zero double-counting of inter-microbatch data wait.
        orig_run = model._run
        pass_durations = iter([11.0, 14.0, 10.0, 15.0, 12.0, 15.0, 9.0, 16.0])

        def stepped_run(*args, **kwargs):
            res = orig_run(*args, **kwargs)
            clock[0] += next(pass_durations)
            return res

        model._run = stepped_run
        timer.begin_step(active=True)
        for mb in range(2):
            # Simulate data wait (5ms on mb 0, 7ms on mb 1) advancing wall clock OUTSIDE compute span.
            data_ms = 5.0 if mb == 0 else 7.0
            clock[0] += data_ms
            timer.record_data_time(data_ms / 1000.0)
            timer.begin_microbatch_compute()
            clock[0] += 1.0  # H2D + noise prep overhead inside compute span
            torch.manual_seed(h.DROPOUT_SEED)
            with timer.instrument_model(model):
                out = model(x, t, **h.model_inputs("clean_corr", h.LABELS, z, noise, sigma, generator_seed=mb + 1))
            with timer.measure_backward():
                out.float().square().mean().backward()
                clock[0] += 30.0 if mb == 0 else 32.0
            if mb == 0:
                timer.end_microbatch_compute()
        with timer.measure_optimizer():
            clock[0] += 3.5
        metrics = timer.finish_step(grad_mix=2)

        self.assertEqual(sync_calls[0], 1)
        self.assertEqual(metrics["grad_mix"], 2)
        self.assertEqual(metrics["fwd_passes_per_microbatch"], 4.0)
        self.assertAlmostEqual(metrics["fwd_ref_prev_ms"], 23.0, places=6)   # 11 + 12
        self.assertAlmostEqual(metrics["fwd_ref_est_ms"], 29.0, places=6)    # 14 + 15
        self.assertAlmostEqual(metrics["fwd_teacher_ms"], 19.0, places=6)    # 10 + 9
        self.assertAlmostEqual(metrics["fwd_student_ms"], 31.0, places=6)    # 15 + 16
        self.assertAlmostEqual(metrics["fwd_total_ms"], 102.0, places=6)
        self.assertAlmostEqual(metrics["bwd_ms"], 62.0, places=6)            # 30 + 32
        self.assertAlmostEqual(metrics["opt_ms"], 3.5, places=6)
        self.assertAlmostEqual(metrics["data_ms"], 12.0, places=6)           # 5 + 7 (no double count!)
        # compute_ms = (1 + 50 + 30) + (1 + 52 + 32 + 3.5) = 81 + 88.5 = 169.5; step_total_ms = 12 + 169.5 = 181.5
        self.assertAlmostEqual(metrics["step_total_ms"], 181.5, places=6)

        line = format_step_timing_log(200, metrics)
        self.assertIn("grad_mix=2", line)
        self.assertIn("fwd_passes=4", line)
        self.assertIn("step_total_ms=181.50", line)

    def test_native_cuda_event_records_on_timer_device_stream(self):
        target_device = torch.device("cuda", 1)
        fake_stream = object()
        stream_queries = []
        recorded_streams = []
        synced_devices = []
        clock = [0.0]

        class _MockCudaEvent:
            def __init__(self, enable_timing=False):
                self.enable_timing = enable_timing
                self.t = None

            def record(self, stream=None):
                recorded_streams.append(stream)
                self.t = clock[0]

            def elapsed_time(self, other):
                return other.t - self.t

        def fake_current_stream(device=None):
            stream_queries.append(device)
            return fake_stream

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "Event", _MockCudaEvent),
            mock.patch.object(torch.cuda, "current_stream", side_effect=fake_current_stream),
            mock.patch.object(
                torch.cuda, "synchronize", side_effect=lambda dev=None: synced_devices.append(dev)
            ),
        ):
            timer = StepForwardTimer(
                device=target_device,
                teacher_kind="clean",
                enabled=True,
            )
            timer.begin_step(active=True)
            timer.begin_microbatch_compute()
            with timer.measure_backward():
                clock[0] += 12.5
            with timer.measure_optimizer():
                clock[0] += 2.5
            metrics = timer.finish_step(grad_mix=1)

        self.assertEqual(len(recorded_streams), 6)
        self.assertTrue(all(s is fake_stream for s in recorded_streams))
        self.assertEqual(stream_queries, [target_device] * 6)
        self.assertEqual(synced_devices, [target_device])
        self.assertAlmostEqual(metrics["bwd_ms"], 12.5, places=6)
        self.assertAlmostEqual(metrics["opt_ms"], 2.5, places=6)
        self.assertAlmostEqual(metrics["step_total_ms"], 15.0, places=6)

    def test_exception_inside_forward_restores_model_run_without_dict_pollution(self):
        model = h.build_clean_corr(teacher_input="clean", align_lam=5e-4)
        self.assertNotIn("_run", model.__dict__)
        timer = StepForwardTimer(device=torch.device("cpu"), teacher_kind="clean", enabled=True)
        timer.begin_step(active=True)
        with mock.patch.object(model.blocks[0], "forward", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                with timer.instrument_model(model):
                    x, t, z, noise, sigma = h.batch()
                    model(x, t, **h.model_inputs("clean_corr", h.LABELS, z, noise, sigma))
        self.assertNotIn("_run", model.__dict__)

    def test_ddp_fixed_schema_all_reduce_handles_asymmetric_rank_branches(self):
        port = _free_port()
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        mp.spawn(_ddp_worker, args=(2, port, q), nprocs=2, join=True)
        rows = dict((r[0], r[1:]) for r in (q.get(), q.get()))
        self.assertEqual(set(rows), {0, 1})
        m0, sync0, restored0 = rows[0]
        m1, sync1, restored1 = rows[1]
        self.assertTrue(restored0 and restored1)
        self.assertEqual(sync0, 1)
        self.assertEqual(sync1, 1)
        # Both ranks see identical DDP-averaged timings.
        # Rank 0: 3 passes * 10ms = 30ms fwd, 30ms bwd, 4ms opt, 2ms data -> total 66ms
        # Rank 1: 2 passes * 20ms = 40ms fwd, 50ms bwd, 6ms opt, 4ms data -> total 100ms
        for m in (m0, m1):
            self.assertAlmostEqual(m["fwd_passes_per_microbatch"], 2.5, places=6)
            self.assertAlmostEqual(m["fwd_ref_prev_ms"], 5.0, places=6)
            self.assertAlmostEqual(m["fwd_ref_teacher_ms"], 5.0, places=6)
            self.assertAlmostEqual(m["fwd_teacher_ms"], 10.0, places=6)
            self.assertAlmostEqual(m["fwd_student_ms"], 15.0, places=6)
            self.assertAlmostEqual(m["fwd_total_ms"], 35.0, places=6)
            self.assertAlmostEqual(m["bwd_ms"], 40.0, places=6)
            self.assertAlmostEqual(m["opt_ms"], 5.0, places=6)
            self.assertAlmostEqual(m["data_ms"], 3.0, places=6)
            self.assertAlmostEqual(m["step_total_ms"], 83.0, places=6)
        line = format_step_timing_log(100, m0)
        self.assertIn("fwd_passes=2.50", line)
        self.assertIn("step_total_ms=83.00", line)


if __name__ == "__main__":
    unittest.main()
