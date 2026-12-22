"""CPU tests of the sampler's conditional-only expert load recorder."""

from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

import sample
import sample_expert_load
from evaluation.png_batches import validated_png_files
from distributed_runtime import resolve_distributed_launch
from test.test_distributed_runtime import worker_env
from models import models_DiT, models_ProMoE_TC as tc
from models import models_ProMoE_TC_dualreg, models_ProMoE_TC_expert_contra
from models import models_ProMoE_TC_expert_cos, models_ProMoE_TC_regcombo
from models import models_ProMoE_TC_hetero_expert, models_ProMoE_TC_hetero_expert_repa_dyna
from models import moe_grouped_gemm as gemm
from models.modules import has_module_hooks
from sample_expert_load import SampleExpertLoad
from test import test_models_ProMoE_TC_corr_router as h


ROOT = Path(__file__).resolve().parents[1]
STATS = "expert_load_stats.npz"
SUMMARY = "expert_load_summary.json"


def settings(directory=None, **overrides):
    cfg = dict(model_name="ProMoE_TC_B", sample_folder_dir=directory, sample_steps=3,
               sample_batch_size=2, sample_shift=1.5, shift=1.25, num_train_timesteps=1000,
               use_gradient_checkpointing=False)
    return SimpleNamespace(**{**cfg, **overrides})


@torch.no_grad()
def denoise(model, cfg, load, scale=1.5, seed=18):
    noise = torch.randn(2, 4, 1, 8, 8, generator=torch.Generator().manual_seed(seed))
    y = torch.tensor([3, 7])
    return sample.denoise_latents(model, noise, y, torch.full_like(y, 1000), cfg, scale, "cpu",
                                  getattr(model, "is_corr_router_model", False), expert_load=load)


@contextmanager
def router_trace(model):
    """Observe router return values without touching any module's hook lists."""
    calls = []
    with ExitStack() as stack:
        for block in model.modules():
            if not isinstance(block, tc.SparseMoeBlock):
                continue
            rows = []
            calls.append(rows)

            def trace(x, labels, *args, router=block.compute_router, rows=rows, block=block):
                out = router(x, labels, *args)
                active = tc._SAMPLE_LOAD_SLOTS.get() is not None
                if active:
                    assert not any(has_module_hooks(m) for m in model.modules())
                    assert block.forward.__func__ is type(block)._can_merge_block_residual
                ids = out[1].flatten()
                hist = torch.bincount(ids, minlength=block.num_experts)[:block.num_routed_experts]
                rows.append((active, labels.clone(), hist))
                return out

            stack.enter_context(mock.patch.object(block, "compute_router", trace))
        yield calls


class SamplingLoadTests(unittest.TestCase):
    def test_only_final_conditional_topk_and_bitwise_latents_rng(self):
        models = [
            h.build_conference(), h.build_corr(), h.build_clean_corr(),
            h.build_corr(reference_mode="current"),
            h.build_clean_corr(dict(reference_mode="current_history")),
            h.build_clean_corr(dict(reference_mode="current_refined")),
            tc.DiT(**h.MODEL_KWARGS, MoE_config=h.moe_config(top_k=3)),
        ]
        for i, model in enumerate(models):
            h.perturb_correctors(h.perturb(model)).eval()
            mode = getattr(model, "reference_mode", "previous")
            uses_ref = getattr(model, "is_corr_router_model", False)
            cfg = settings(corr_reference_velocity="cfg" if uses_ref else "conditional")
            for scale in (1.0, 1.5):
                with self.subTest(model=i, mode=mode, scale=scale):
                    cfg.record_sample_expert_load = False
                    disabled = SampleExpertLoad.create(model, cfg, 1)
                    self.assertIsNone(disabled)
                    torch.manual_seed(33)
                    reference = denoise(model, cfg, disabled, scale)
                    rng = torch.get_rng_state()
                    torch.manual_seed(33)
                    cfg.record_sample_expert_load = True
                    load = SampleExpertLoad.create(model, cfg, 1)
                    with router_trace(model) as calls, gemm.grouped_moe_nograd_weight_cache():
                        out = denoise(model, cfg, load, scale)
                    self.assertTrue(torch.equal(out.contiguous().view(torch.uint8),
                                                reference.contiguous().view(torch.uint8)))
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    self.assertIsNone(tc._SAMPLE_LOAD_SLOTS.get())
                    self.assertFalse(any(has_module_hooks(m) for m in model.modules()))
                    # Previous mode predicts cond first. Current modes predict it last.
                    passes = 1 + int(scale > 1) + int(mode != "previous") + int(mode == "current_refined")
                    formal = 0 if mode == "previous" else passes - 1
                    expected = []
                    for rows in calls:
                        self.assertEqual(len(rows), passes * cfg.sample_steps)
                        self.assertEqual([r[0] for r in rows], [j == formal for j in range(passes)] * cfg.sample_steps)
                        for _, labels, _ in rows[formal::passes]:
                            self.assertTrue(torch.equal(labels, torch.tensor([3, 7])))
                        expected.append(torch.stack([r[2] for r in rows[formal::passes]]))
                    self.assertTrue(torch.equal(load.local_counts(), torch.stack(expected, dim=1)))
                    self.assertTrue((load.local_counts().sum(-1) == 2 * h.SEQ_LEN * load.top_k).all())

    def test_no_host_reads_or_communication_in_capture(self):
        model = h.build_conference().eval()
        cfg = settings()
        load = SampleExpertLoad.create(model, cfg, 1)
        # Precompute the scheduler's initial lookup and the existing label split,
        # so any scalar read inside the measured loop is an error.
        scheduler = sample._make_sample_scheduler(cfg, "cpu")
        scheduler.set_begin_index(0)
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(sample, "_make_sample_scheduler", return_value=scheduler))
            stack.enter_context(mock.patch.object(tc, "build_label_partition", tc.build_all_cond_label_partition))
            for attr in ("item", "cpu", "numpy", "tolist"):
                stack.enter_context(mock.patch.object(torch.Tensor, attr, side_effect=AssertionError(attr)))
            stack.enter_context(mock.patch.object(dist, "all_reduce", side_effect=AssertionError("all_reduce")))
            denoise(model, cfg, load, scale=1.0)
            load.mark_batch(0)
        self.assertEqual(int(load.local_counts().sum()), 2 * 2 * h.SEQ_LEN * cfg.sample_steps)

    def test_grouped_offsets_and_fallback_mix_across_batches(self):
        for k in (1, 3):
            block = tc.SparseMoeBlock(hidden_size=8, **h.moe_config(top_k=k)).eval()
            load = SampleExpertLoad.create(block, settings(), 3)
            expected = torch.zeros_like(load.offs_buf)
            cap = gemm.GroupedMmCapability(supported=True, op=object())

            def grouped(experts, inputs, ids, weights, *, routing_layout, **kwargs):
                sorted_ids, order = torch.sort(ids.flatten())
                raw_offs = gemm._compute_unpadded_group_offs(sorted_ids, len(experts))
                routing_layout.append((order, raw_offs))
                return torch.zeros_like(inputs)

            for batch in range(3):
                for step in range(3):
                    x = torch.randn(h.BATCH, 6, 8)
                    indices = block.compute_router(x, h.LABELS)[1].flatten()
                    expected[step, 0] += torch.bincount(indices, minlength=5)[:4]
                    with load.conditional_step(step), torch.no_grad():
                        if batch == 2:
                            block(x, h.LABELS)
                        else:
                            with (
                                mock.patch.object(tc, "can_use_grouped_gemm", return_value=(True, cap)),
                                mock.patch.object(tc, "grouped_moe_mlp_forward", grouped),
                                mock.patch.object(torch, "bincount", side_effect=AssertionError("histogram")),
                                mock.patch.object(torch, "diff", side_effect=AssertionError("per-step diff")),
                                mock.patch.object(tc.F, "pad", side_effect=AssertionError("per-step pad")),
                            ):
                                block(x, h.LABELS)
                if batch < 2:
                    self.assertTrue(torch.equal(load.offs_buf, expected.cumsum(-1)))
                    self.assertFalse(load.counts_buf.any())
            self.assertTrue(torch.equal(load.local_counts(), expected))

    def test_alternate_dispatchers_eval_only_and_exception_cleanup(self):
        for module in (models_ProMoE_TC_dualreg, models_ProMoE_TC_regcombo, models_ProMoE_TC_expert_cos,
                       models_ProMoE_TC_expert_contra, models_ProMoE_TC_hetero_expert,
                       models_ProMoE_TC_hetero_expert_repa_dyna):
            with self.subTest(module=module.__name__):
                block = module.SparseMoeBlock(hidden_size=8, **h.moe_config(top_k=3, routing_contrastive_lam=0))
                self.assertIsNone(SampleExpertLoad.create(block, settings(), 1))
                load = SampleExpertLoad.create(block.eval(), settings(), 1)
                x = torch.randn(h.BATCH, 6, 8)
                indices = block.compute_router(x, h.LABELS)[1]
                with load.conditional_step(0):
                    block(x, h.LABELS)
                with self.assertRaisesRegex(RuntimeError, "test"):
                    with load.conditional_step(1):
                        raise RuntimeError("test")
                block(x, h.LABELS)
                with load.conditional_step(2):
                    block.train()(x, h.LABELS)
                expected = torch.bincount(indices.flatten(), minlength=5)[:4]
                self.assertTrue(torch.equal(load.counts_buf[0, 0], expected))
                self.assertFalse(load.counts_buf[1:].any())


def finish(load, cfg, scale=1.5):
    load.finish(cfg, 500000, scale, sample._make_sample_scheduler(cfg, "cpu"))


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        outputs = ROOT / "outputs"
        outputs.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=outputs, prefix="test-sample-load-")
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.cfg = settings(self.directory)

    def test_png_atomic_publish_and_failed_rename(self):
        data = np.zeros((4, 4, 3), dtype=np.uint8)
        target = self.directory / "img000000_class5.png"
        (self.directory / ".tmp_orphan.part").touch()
        with sample._sample_writes(1) as submit:
            submit(sample._save_image, data, target)
            submit(sample._save_image, data, self.directory / "img000001_class6.png")
        self.assertEqual(validated_png_files(self.directory, 1), [(target.name, 5)])
        self.assertTrue(target.read_bytes().startswith(b"\x89PNG"))
        with mock.patch("sample.os.replace", side_effect=OSError("full disk")):
            with self.assertRaisesRegex(OSError, "full disk"):
                with sample._sample_writes(1) as submit:
                    submit(sample._save_image, data, target)
        self.assertEqual([p.name for p in self.directory.glob("*.part")], [".tmp_orphan.part"])

    def test_topology_invariant_noise_labels_and_global_image_indices(self):
        indices = set()
        with torch.random.fork_rng(devices=[]), mock.patch.object(torch.cuda, "manual_seed_all") as cuda_seed:
            for node in range(2):
                for local_rank in range(4):
                    rank = 4 * node + local_rank
                    with mock.patch.dict("os.environ", worker_env(rank), clear=True):
                        rt = resolve_distributed_launch()
                    args = (3, 2, (4, 1, 2, 2), 1000, "cpu")
                    torch.default_generator.manual_seed(42 + rank)
                    reference = list(sample._sampling_input_batches(*args))
                    torch.default_generator.manual_seed(sample._sampling_seed(42, rt.global_rank))
                    for ref, current in zip(reference, sample._sampling_input_batches(*args)):
                        self.assertTrue(all(torch.equal(a, b) for a, b in zip(ref, current)))
                    for i in range(49):
                        batch = sample._sample_batch_index(i, rt.world_size, rt.global_rank)
                        self.assertEqual(batch, i * 8 + rank)
                        indices.update(range(128 * batch, 128 * (batch + 1)))
            cuda_seed.assert_not_called()
        self.assertEqual(indices, set(range(50176)))

    def test_resume_atomic_merge_skips_and_metadata(self):
        model = h.build_conference().eval()
        cfg = self.cfg
        path = self.directory / STATS
        summary = self.directory / SUMMARY

        def run(index, scale=1.5):
            load = SampleExpertLoad.create(model, cfg, 2)
            if index is not None:
                denoise(model, cfg, load, scale, seed=101 + index)
                load.mark_batch(index)
            finish(load, cfg, scale)
            return load.local_counts().numpy()

        run(None)
        self.assertFalse(list(self.directory.iterdir()))
        a = run(0)
        self.assertFalse(json.loads(summary.read_text())["is_complete"])
        b = run(1)
        self.assertEqual({p.name for p in self.directory.iterdir()}, {STATS, SUMMARY})
        with np.load(path) as data:
            np.testing.assert_array_equal(data["counts"], a + b)
            np.testing.assert_array_equal(data["block_counts"], (a + b).sum(0))
            np.testing.assert_array_equal(data["sampled_batch_mask"], [True, True])
            np.testing.assert_allclose(data["shares"], (a + b) / (4 * h.SEQ_LEN))
            np.testing.assert_allclose(data["block_shares"], (a + b).sum(0) / (4 * h.SEQ_LEN * 3))
            scheduler = sample._make_sample_scheduler(cfg, "cpu")
            np.testing.assert_array_equal(data["timesteps"], scheduler.timesteps.numpy())
            np.testing.assert_array_equal(data["sigmas"], scheduler.sigmas[:-1].numpy())
            for name in ("shares", "block_shares", "timesteps", "sigmas"):
                self.assertEqual(data[name].dtype, np.float32)
            self.assertEqual(data["sampled_batch_mask"].dtype, bool)
            self.assertEqual(data["counts"].dtype, np.int64)
            self.assertEqual(data["block_counts"].dtype, np.int64)
            meta = json.loads(summary.read_text())
            np.testing.assert_array_equal(meta["block_shares"], data["block_shares"])
            np.testing.assert_array_equal(meta["block_max_share"], data["block_shares"].max(-1))
            np.testing.assert_array_equal(meta["active_experts_per_block"], (data["block_counts"] > 0).sum(-1))
            self.assertEqual(meta["mean_max_share"], float(data["block_shares"].max(-1).mean()))
            self.assertTrue(meta["is_complete"])
            self.assertEqual((meta["recorded_batches"], meta["recorded_images"], meta["total_samples"]), (2, 4, 4))
        with mock.patch("sample_expert_load.os.replace", side_effect=AssertionError("overwrote stats")):
            run(None)
        # An overlap cannot be subtracted from already aggregated counts.
        run(0)
        with np.load(path) as data:
            np.testing.assert_array_equal(data["counts"], a)
            np.testing.assert_array_equal(data["sampled_batch_mask"], [True, False])
        c = run(1, scale=1.0)
        with np.load(path) as data:
            np.testing.assert_array_equal(data["counts"], c)
            np.testing.assert_array_equal(data["sampled_batch_mask"], [False, True])
        self.assertFalse(json.loads(summary.read_text())["is_complete"])

    def test_non_moe_skipped_and_training_entrypoint_independent(self):
        model = models_DiT.DiT(**h.MODEL_KWARGS).eval()
        load = SampleExpertLoad.create(model, self.cfg, 1)
        self.assertIsNone(load)
        denoise(model, self.cfg, load)
        self.assertFalse(list(self.directory.iterdir()))
        self.assertNotIn("sample_expert_load", (ROOT / "train.py").read_text())

    def test_save_path_rejects_output_symlinks_but_allows_ancestor_repo_symlink(self):
        model = h.perturb(h.build_conference()).eval()
        # Symlink inside outputs/ must be rejected.
        bad_link = self.directory / "symlink_folder"
        target_dir = self.directory / "real_folder"
        target_dir.mkdir()
        bad_link.symlink_to(target_dir)
        cfg_bad = settings(bad_link)
        load = SampleExpertLoad.create(model, cfg_bad, 1)
        denoise(model, cfg_bad, load, 1.0, seed=1)
        load.mark_batch(0)
        with self.assertRaises(ValueError):
            finish(load, cfg_bad, scale=1.0)

        # Reaching outputs/ through an ancestor symlink above the repo root must succeed.
        with tempfile.TemporaryDirectory() as outer:
            repo_link = Path(outer) / "repo_alias"
            repo_link.symlink_to(ROOT)
            via_alias = repo_link / target_dir.relative_to(ROOT)
            cfg_alias = settings(via_alias)
            load2 = SampleExpertLoad.create(model, cfg_alias, 1)
            denoise(model, cfg_alias, load2, 1.0, seed=1)
            load2.mark_batch(0)
            finish(load2, cfg_alias, scale=1.0)
            self.assertTrue((target_dir / STATS).is_file())
            self.assertTrue((target_dir / SUMMARY).is_file())

        # Symlinked stats or summary files inside a real folder must be rejected.
        for bad_name in (STATS, SUMMARY):
            other_dir = self.directory / f"other_real_folder_{bad_name}"
            other_dir.mkdir()
            (other_dir / bad_name).symlink_to(target_dir / bad_name)
            cfg_file_link = settings(other_dir)
            load3 = SampleExpertLoad.create(model, cfg_file_link, 1)
            denoise(model, cfg_file_link, load3, 1.0, seed=1)
            load3.mark_batch(0)
            with self.assertRaises(ValueError):
                finish(load3, cfg_file_link, scale=1.0)

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "needs Gloo")
    def test_two_ranks_including_skipped_rank_zero(self):
        mp.spawn(_ddp_worker, args=(self.directory,), nprocs=2, join=True)
        with np.load(self.directory / STATS) as data:
            self.assertTrue(data["sampled_batch_mask"].all())
            self.assertTrue(json.loads((self.directory / SUMMARY).read_text())["is_complete"])


def _ddp_worker(rank, directory):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=(directory / "init").as_uri())
    try:
        cfg = settings(directory)
        with mock.patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
            try:
                with sample._sample_writes(1) as submit:
                    if rank == 1:
                        submit(sample._save_image, np.zeros((4, 4, 3), dtype=np.uint8),
                               directory / "absent" / "img000000_class0.png")
            except RuntimeError as error:
                assert "rank 1" in str(error) and "FileNotFoundError" in str(error)
            else:
                raise AssertionError("write error did not reach every rank")
            reduce.assert_not_called()
        model = DistributedDataParallel(h.perturb(h.build_conference()), broadcast_buffers=False).eval()
        expected = torch.zeros(cfg.sample_steps, 2, 4, dtype=torch.int64)
        for batch_ids in ((0, 1), (3,), (2,), ()):
            load = SampleExpertLoad.create(model.module, cfg, 4)
            with mock.patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
                for index in batch_ids:
                    if index % 2 == rank:
                        with router_trace(model.module) as calls:
                            denoise(model, cfg, load, 1.0, seed=100 + index)
                        for j, rows in enumerate(calls):
                            expected[:, j] += torch.stack([r[2] for r in rows])
                        load.mark_batch(index)
                reduce.assert_not_called()
                with mock.patch.object(sample_expert_load, "_save", wraps=sample_expert_load._save) as save:
                    finish(load, cfg, scale=1.0)
                    if rank:
                        save.assert_not_called()
                    elif batch_ids:
                        save.assert_called_once()
                reduce.assert_called_once()
        dist.reduce(expected, dst=0)
        if rank == 0:
            with np.load(directory / STATS) as data:
                np.testing.assert_array_equal(data["counts"], expected.numpy())
    finally:
        dist.destroy_process_group()
