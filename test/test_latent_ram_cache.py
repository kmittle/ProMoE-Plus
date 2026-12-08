"""Unit tests for SharedLatentRamCache and LatentFolder bit-exact parity."""

import errno
import json
import multiprocessing as mp
import os
import tempfile
import unittest
import zipfile
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler

import config as repo_config
import latent_ram_cache as lrc
import train
from test import test_models_ProMoE_TC_corr_router as h


def _create_synthetic_latent_dataset(root_dir, num_classes=4, per_class=8, shape=(8, 8, 8), dtype=np.float32):
    rng = np.random.default_rng(20261208)
    truth = {}
    paths = []
    for cls in range(num_classes):
        cls_dir = os.path.join(root_dir, f"{cls:04d}")
        os.makedirs(cls_dir, exist_ok=True)
        for idx in range(per_class):
            file_path = os.path.realpath(os.path.join(cls_dir, f"sample_{idx:04d}.latent.npz"))
            normal = rng.standard_normal(shape).astype(dtype)
            # Ensure non-zero distinct normal vs flipped values so flip bugs cannot hide.
            normal[0, 0, 0] = dtype(cls + 1.0 + 0.01 * idx)
            flipped = rng.standard_normal(shape).astype(dtype)
            flipped[0, 0, 0] = dtype(-(cls + 1.0 + 0.01 * idx))
            np.savez_compressed(file_path, latent=normal, latent_flip=flipped)
            truth[file_path] = (normal, flipped)
            paths.append(file_path)
    return sorted(paths), truth


def _make_isolated_latent_folder(latent_dir, cache_txt_path, cfg):
    """Instantiate LatentFolder without touching repo preprocess/latent_paths_cache.txt."""

    def _patched_init(self, ldir, cfg=None):
        self.latent_dir = ldir
        self.CACHE_FILE = cache_txt_path
        self._latent_file_stats = None
        self.latent_paths = self._load_or_generate_latent_paths()
        file_stats = self._latent_file_stats
        self._latent_file_stats = None
        self.class_to_idx = self._get_class_to_idx()
        self.ram_cache = None
        enabled, cache_root = lrc.resolve_latent_ram_cache_settings(cfg)
        if enabled and self.latent_paths:
            self.ram_cache = lrc.SharedLatentRamCache.open_or_create(
                self.latent_dir, self.latent_paths, cache_root, file_stats=file_stats
            )

    with mock.patch.object(train.LatentFolder, "__init__", _patched_init):
        return train.LatentFolder(latent_dir, cfg=cfg)


def _spawn_concurrent_worker(worker_id, latent_dir, cache_txt_path, cache_root, result_path):
    os.environ.pop(lrc.ENV_RAM_CACHE_ENABLED, None)
    os.environ.pop(lrc.ENV_RAM_CACHE_DIR, None)
    cfg = SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root)
    ds = _make_isolated_latent_folder(latent_dir, cache_txt_path, cfg)
    assert ds.ram_cache is not None
    rng = np.random.default_rng(1000 + worker_id)
    n = len(ds)
    # Two overlapping passes over all indices with both flip orientations.
    checksums = []
    for _pass in range(2):
        order = rng.permutation(n)
        for raw_idx in order:
            idx = int(raw_idx)
            for aug_seed in (0, 1):
                path, label, tensor = ds[(idx, aug_seed)]
                checksums.append((path, int(label), aug_seed, tensor.numpy().tobytes()))
    ds.ram_cache.close()
    torch.save(checksums, result_path)


class ConfigSwitchTests(unittest.TestCase):
    def test_default_is_enabled_and_env_overrides_config(self):
        self.assertIs(repo_config.cfg.latent_ram_cache, True)
        self.assertIsNone(repo_config.cfg.latent_ram_cache_dir)
        self.assertIn(f"_{os.getuid()}", lrc.DEFAULT_RAM_CACHE_ROOT)

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(lrc.ENV_RAM_CACHE_ENABLED, None)
            os.environ.pop(lrc.ENV_RAM_CACHE_DIR, None)
            self.assertEqual(
                lrc.resolve_latent_ram_cache_settings(None),
                (True, lrc.DEFAULT_RAM_CACHE_ROOT),
            )
            self.assertEqual(
                lrc.resolve_latent_ram_cache_settings(SimpleNamespace(latent_ram_cache=False)),
                (False, lrc.DEFAULT_RAM_CACHE_ROOT),
            )
            self.assertEqual(
                lrc.resolve_latent_ram_cache_settings(
                    SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir="/tmp/custom_cache")
                ),
                (True, "/tmp/custom_cache"),
            )

        with mock.patch.dict(
            os.environ,
            {lrc.ENV_RAM_CACHE_ENABLED: "0", lrc.ENV_RAM_CACHE_DIR: "/tmp/env_cache"},
        ):
            self.assertEqual(
                lrc.resolve_latent_ram_cache_settings(
                    SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir="/tmp/custom_cache")
                ),
                (False, "/tmp/env_cache"),
            )

        with mock.patch.dict(os.environ, {lrc.ENV_RAM_CACHE_ENABLED: "1"}):
            self.assertEqual(
                lrc.resolve_latent_ram_cache_settings(SimpleNamespace(latent_ram_cache=False))[0],
                True,
            )

        with mock.patch.dict(os.environ, {lrc.ENV_RAM_CACHE_ENABLED: "yes"}):
            with self.assertRaises(ValueError):
                lrc.resolve_latent_ram_cache_settings(None)

        with self.assertRaises(ValueError):
            lrc.resolve_latent_ram_cache_settings(SimpleNamespace(latent_ram_cache="true"))


class BitExactEquivalenceTests(unittest.TestCase):
    def _collect_epochs(self, dataset, num_epochs=3, batch_size=8, num_workers=2):
        sampler = DistributedSampler(dataset, num_replicas=1, rank=0, seed=0)
        batch_sampler = BatchSampler(sampler, batch_size=batch_size, drop_last=False)
        resumable = train.ResumableBatchSampler(batch_sampler, seed=0, rank=0)
        gen = torch.Generator().manual_seed(0x5EEDDA7A)
        loader = DataLoader(
            dataset,
            batch_sampler=resumable,
            num_workers=num_workers,
            prefetch_factor=2 if num_workers > 0 else None,
            persistent_workers=(num_workers > 0),
            generator=gen,
        )
        epochs = []
        for ep in range(num_epochs):
            resumable.set_epoch(ep)
            resumable.set_start_batch(0)
            batches = []
            for paths, labels, latents in loader:
                batches.append((list(paths), labels.clone(), latents.clone()))
            epochs.append(batches)
        return epochs

    def test_multi_epoch_bit_exact_parity_fp32_and_fp16_and_zero_disk_reads_after_epoch0(self):
        for dtype in (np.float32, np.float16):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as tmp:
                latent_dir = os.path.join(tmp, "latents")
                cache_root = os.path.join(tmp, "ram_cache")
                cache_txt = os.path.join(tmp, "latent_paths_cache.txt")
                paths, _truth = _create_synthetic_latent_dataset(
                    latent_dir, num_classes=4, per_class=6, shape=(8, 8, 8), dtype=dtype
                )

                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop(lrc.ENV_RAM_CACHE_ENABLED, None)
                    os.environ.pop(lrc.ENV_RAM_CACHE_DIR, None)

                    ds_off = _make_isolated_latent_folder(
                        latent_dir, cache_txt, SimpleNamespace(latent_ram_cache=False)
                    )
                    ds_on = _make_isolated_latent_folder(
                        latent_dir,
                        cache_txt,
                        SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root),
                    )
                    self.assertIsNone(ds_off.ram_cache)
                    self.assertIsNotNone(ds_on.ram_cache)
                    self.assertEqual(ds_on.ram_cache.cached_count(), 0)

                    # Sampler contracts must be 100% identical (resume-safe).
                    self.assertEqual(
                        train._build_sampler_contract(ds_off, "distributed", 0, 8),
                        train._build_sampler_contract(ds_on, "distributed", 0, 8),
                    )

                    ref_epochs = self._collect_epochs(ds_off, num_epochs=3, batch_size=8, num_workers=2)
                    got_epochs = self._collect_epochs(ds_on, num_epochs=3, batch_size=8, num_workers=2)

                    self.assertEqual(ds_on.ram_cache.cached_count(), len(paths))
                    self.assertEqual(len(ref_epochs), len(got_epochs))
                    for ep_idx, (ref_ep, got_ep) in enumerate(zip(ref_epochs, got_epochs)):
                        self.assertEqual(len(ref_ep), len(got_ep))
                        for b_idx, ((rp, rl, rz), (gp, gl, gz)) in enumerate(zip(ref_ep, got_ep)):
                            self.assertEqual(rp, gp, f"ep={ep_idx} b={b_idx}")
                            self.assertTrue(torch.equal(rl, gl), f"ep={ep_idx} b={b_idx}")
                            self.assertEqual(rz.dtype, gz.dtype)
                            self.assertTrue(torch.equal(rz, gz), f"ep={ep_idx} b={b_idx}")

                    # Remove all .npz files on disk and verify subsequent epochs read 100% from RAM cache.
                    for p in paths:
                        os.unlink(p)
                    hot_epochs = self._collect_epochs(ds_on, num_epochs=2, batch_size=8, num_workers=2)
                    for ep_idx in range(2):
                        for (rp, rl, rz), (hp, hl, hz) in zip(ref_epochs[ep_idx], hot_epochs[ep_idx]):
                            self.assertEqual(rp, hp)
                            self.assertTrue(torch.equal(rl, hl))
                            self.assertTrue(torch.equal(rz, hz))
                    ds_on.ram_cache.close()

    def test_training_step_forward_backward_and_weights_bit_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            latent_dir = os.path.join(tmp, "latents")
            cache_root = os.path.join(tmp, "ram_cache")
            cache_txt = os.path.join(tmp, "latent_paths_cache.txt")
            _create_synthetic_latent_dataset(
                latent_dir, num_classes=4, per_class=4, shape=(8, 8, 8), dtype=np.float32
            )

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(lrc.ENV_RAM_CACHE_ENABLED, None)
                os.environ.pop(lrc.ENV_RAM_CACHE_DIR, None)
                ds_off = _make_isolated_latent_folder(
                    latent_dir, cache_txt, SimpleNamespace(latent_ram_cache=False)
                )
                ds_on = _make_isolated_latent_folder(
                    latent_dir,
                    cache_txt,
                    SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root),
                )

                def _run_two_epochs_train_steps(dataset):
                    model = h.perturb_correctors(
                        h.perturb(h.build_clean_corr(align_lam=5e-4, teacher_input="estimated", align_detach_base=True))
                    ).train()
                    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
                    sampler = DistributedSampler(dataset, num_replicas=1, rank=0, seed=0)
                    resumable = train.ResumableBatchSampler(
                        BatchSampler(sampler, batch_size=4, drop_last=False), seed=0, rank=0
                    )
                    loader = DataLoader(dataset, batch_sampler=resumable, num_workers=0)
                    torch.manual_seed(42)
                    losses = []
                    for ep in range(2):
                        resumable.set_epoch(ep)
                        resumable.set_start_batch(0)
                        for step_i, (_paths, y, raw_z) in enumerate(loader):
                            assert not bool(torch.all(raw_z == 0))
                            z = DiagonalGaussianDistribution(raw_z).sample().mul_(0.18215).unsqueeze(2)
                            noise = torch.randn_like(z)
                            sigma = torch.linspace(0.2, 0.8, z.shape[0]).view(-1, 1, 1, 1, 1)
                            t = sigma.reshape(-1) * 1000.0
                            noised = (1.0 - sigma) * z + sigma * noise
                            gen = torch.Generator().manual_seed(100 + ep * 10 + step_i)
                            out = model(
                                noised, t, y,
                                clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                                corr_router_sigma=sigma, corr_router_generator=gen,
                            )
                            pred, _ = out.chunk(2, dim=1)
                            loss = (pred.unsqueeze(2) - (noise - z)).square().mean()
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            opt.step()
                            losses.append(loss.detach().clone())
                    weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    return losses, weights

                losses_off, weights_off = _run_two_epochs_train_steps(ds_off)
                losses_on, weights_on = _run_two_epochs_train_steps(ds_on)
                self.assertEqual(ds_on.ram_cache.cached_count(), len(ds_on))
                for lo, ln in zip(losses_off, losses_on):
                    self.assertTrue(torch.equal(lo, ln))
                for key in weights_off:
                    self.assertTrue(torch.equal(weights_off[key], weights_on[key]), msg=key)
                ds_on.ram_cache.close()


class ConcurrencyReuseAndFallbackTests(unittest.TestCase):
    def test_multiprocess_spawn_concurrent_cold_fill_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            latent_dir = os.path.join(tmp, "latents")
            cache_root = os.path.join(tmp, "ram_cache")
            cache_txt = os.path.join(tmp, "latent_paths_cache.txt")
            paths, truth = _create_synthetic_latent_dataset(
                latent_dir, num_classes=4, per_class=8, shape=(8, 8, 8), dtype=np.float32
            )

            ctx = mp.get_context("spawn")
            procs = []
            result_files = []
            for wid in range(6):
                rpath = os.path.join(tmp, f"worker_{wid}.pt")
                result_files.append(rpath)
                p = ctx.Process(
                    target=_spawn_concurrent_worker,
                    args=(wid, latent_dir, cache_txt, cache_root, rpath),
                )
                p.start()
                procs.append(p)
            for p in procs:
                p.join(timeout=60)
                self.assertEqual(p.exitcode, 0)

            for rpath in result_files:
                records = torch.load(rpath, weights_only=False)
                self.assertEqual(len(records), len(paths) * 4)
                for path, _label, aug_seed, raw_bytes in records:
                    expected = truth[path][1 if (aug_seed & 1) else 0].tobytes()
                    self.assertEqual(raw_bytes, expected)

            # A subsequent run reuses the already-warm cache immediately.
            ds_reuse = _make_isolated_latent_folder(
                latent_dir,
                cache_txt,
                SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root),
            )
            self.assertIsNotNone(ds_reuse.ram_cache)
            self.assertTrue(ds_reuse.ram_cache.reused_existing)
            self.assertEqual(ds_reuse.ram_cache.initial_cached, len(paths))
            ds_reuse.ram_cache.close()

    def test_fingerprint_isolates_different_datasets(self):
        with tempfile.TemporaryDirectory() as tmp:
            dir_a = os.path.join(tmp, "ds_a")
            dir_b = os.path.join(tmp, "ds_b")
            cache_root = os.path.join(tmp, "ram_cache")
            _create_synthetic_latent_dataset(dir_a, num_classes=2, per_class=3)
            _create_synthetic_latent_dataset(dir_b, num_classes=2, per_class=3)

            ds_a = _make_isolated_latent_folder(
                dir_a, os.path.join(tmp, "a.txt"), SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root)
            )
            ds_b = _make_isolated_latent_folder(
                dir_b, os.path.join(tmp, "b.txt"), SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root)
            )
            self.assertNotEqual(ds_a.ram_cache.cache_dir, ds_b.ram_cache.cache_dir)
            ds_a.ram_cache.close()
            ds_b.ram_cache.close()

    def test_graceful_fallback_on_insufficient_free_space_and_enospc(self):
        with tempfile.TemporaryDirectory() as tmp:
            latent_dir = os.path.join(tmp, "latents")
            cache_root = os.path.join(tmp, "ram_cache")
            cache_txt = os.path.join(tmp, "latent_paths_cache.txt")
            paths, truth = _create_synthetic_latent_dataset(latent_dir, num_classes=2, per_class=3)

            # 1. Simulate tiny /dev/shm (1 MiB free) -> clean fallback to direct .npz reads.
            tiny_statvfs = SimpleNamespace(f_bavail=256, f_frsize=4096)
            with mock.patch.object(os, "statvfs", return_value=tiny_statvfs):
                ds = _make_isolated_latent_folder(
                    latent_dir,
                    cache_txt,
                    SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root),
                )
            self.assertIsNone(ds.ram_cache)
            path, _label, tensor = ds[(0, 0)]
            self.assertTrue(np.array_equal(tensor.numpy(), truth[path][0]))

            # 2. Simulate sudden ENOSPC during pwrite -> no SIGBUS/crash, exact tensor returned, state stays 0.
            ds_enospc = _make_isolated_latent_folder(
                latent_dir,
                cache_txt,
                SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root),
            )
            self.assertIsNotNone(ds_enospc.ram_cache)
            with mock.patch.object(
                lrc, "_pwrite_all", side_effect=OSError(errno.ENOSPC, "No space left on device")
            ):
                path, _label, tensor = ds_enospc[(0, 1)]
            self.assertTrue(np.array_equal(tensor.numpy(), truth[path][1]))
            self.assertEqual(ds_enospc.ram_cache.cached_count(), 0)
            self.assertTrue(ds_enospc.ram_cache._writes_disabled)
            # Subsequent reads still succeed via direct .npz fallback.
            path2, _label2, tensor2 = ds_enospc[(1, 0)]
            self.assertTrue(np.array_equal(tensor2.numpy(), truth[path2][0]))
            ds_enospc.ram_cache.close()

    def test_missing_or_corrupt_npz_still_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            latent_dir = os.path.join(tmp, "latents")
            cache_root = os.path.join(tmp, "ram_cache")
            cache_txt = os.path.join(tmp, "latent_paths_cache.txt")
            paths, _truth = _create_synthetic_latent_dataset(latent_dir, num_classes=2, per_class=2)
            ds = _make_isolated_latent_folder(
                latent_dir,
                cache_txt,
                SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root),
            )
            self.assertIsNotNone(ds.ram_cache)
            os.unlink(paths[1])
            with self.assertRaises(FileNotFoundError):
                _ = ds[(1, 0)]
            self.assertEqual(ds.ram_cache.cached_count(), 0)
            ds.ram_cache.close()

    def test_unpatched_latent_folder_init_respects_switch(self):
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            latent_dir = os.path.join(tmp, "latents")
            cache_root = os.path.join(tmp, "ram_cache")
            paths, truth = _create_synthetic_latent_dataset(latent_dir, num_classes=2, per_class=2)
            try:
                os.chdir(tmp)
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop(lrc.ENV_RAM_CACHE_ENABLED, None)
                    os.environ.pop(lrc.ENV_RAM_CACHE_DIR, None)
                    ds_on = train.LatentFolder(
                        latent_dir,
                        cfg=SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root),
                    )
                    self.assertIsNotNone(ds_on.ram_cache)
                    p, _lbl, z = ds_on[(0, 0)]
                    self.assertTrue(np.array_equal(z.numpy(), truth[p][0]))
                    self.assertEqual(ds_on.ram_cache.cached_count(), 1)
                    ds_on.ram_cache.close()

                    ds_off = train.LatentFolder(
                        latent_dir,
                        cfg=SimpleNamespace(latent_ram_cache=False, latent_ram_cache_dir=cache_root),
                    )
                    self.assertIsNone(ds_off.ram_cache)
                    p2, _lbl2, z2 = ds_off[(0, 0)]
                    self.assertEqual(p, p2)
                    self.assertTrue(torch.equal(z, z2))
            finally:
                os.chdir(orig_cwd)

    def test_latent_folder_bypass_init_via_new_still_reads_directly(self):
        with tempfile.TemporaryDirectory() as tmp:
            latent_dir = os.path.join(tmp, "latents")
            paths, truth = _create_synthetic_latent_dataset(latent_dir, num_classes=2, per_class=2)
            ds = train.LatentFolder.__new__(train.LatentFolder)
            ds.latent_paths = paths
            ds.class_to_idx = {"0000": 0, "0001": 1}
            p, lbl, z = ds[(0, 1)]
            self.assertEqual(p, paths[0])
            self.assertEqual(lbl, 0)
            self.assertTrue(np.array_equal(z.numpy(), truth[p][1]))

    def test_symlinked_latent_dir_reuses_same_cache_between_scan_and_cache_file(self):
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            real_dir = os.path.join(tmp, "real_latents")
            link_dir = os.path.join(tmp, "link_latents")
            cache_root = os.path.join(tmp, "ram_cache")
            paths, truth = _create_synthetic_latent_dataset(real_dir, num_classes=2, per_class=3)
            os.symlink(real_dir, link_dir)
            try:
                os.chdir(tmp)
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop(lrc.ENV_RAM_CACHE_ENABLED, None)
                    os.environ.pop(lrc.ENV_RAM_CACHE_DIR, None)
                    cfg = SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root)
                    # Run 1: generates latent_paths_cache.txt using raw symlink-prefixed os.scandir paths.
                    ds1 = train.LatentFolder(link_dir, cfg=cfg)
                    self.assertIsNotNone(ds1.ram_cache)
                    self.assertFalse(ds1.ram_cache.reused_existing)
                    for idx in range(len(ds1)):
                        _ = ds1[(idx, 0)]
                    first_cache_dir = ds1.ram_cache.cache_dir
                    self.assertEqual(ds1.ram_cache.cached_count(), len(paths))
                    ds1.ram_cache.close()

                    # Run 2: loads resolved paths from latent_paths_cache.txt and must reuse the exact same cache.
                    ds2 = train.LatentFolder(link_dir, cfg=cfg)
                    self.assertIsNotNone(ds2.ram_cache)
                    self.assertTrue(ds2.ram_cache.reused_existing)
                    self.assertEqual(ds2.ram_cache.cache_dir, first_cache_dir)
                    self.assertEqual(ds2.ram_cache.initial_cached, len(paths))
                    cache_subdirs = [e for e in os.listdir(cache_root) if e.startswith("latents_")]
                    self.assertEqual(len(cache_subdirs), 1)
                    p, _lbl, z = ds2[(0, 1)]
                    self.assertTrue(np.array_equal(z.numpy(), truth[os.path.realpath(p)][1]))
                    ds2.ram_cache.close()
            finally:
                os.chdir(orig_cwd)

    def test_fully_prewarmed_cache_reuses_even_with_zero_free_space(self):
        with tempfile.TemporaryDirectory() as tmp:
            latent_dir = os.path.join(tmp, "latents")
            cache_root = os.path.join(tmp, "ram_cache")
            cache_txt = os.path.join(tmp, "latent_paths_cache.txt")
            paths, truth = _create_synthetic_latent_dataset(latent_dir, num_classes=2, per_class=2)
            cfg = SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root)
            ds1 = _make_isolated_latent_folder(latent_dir, cache_txt, cfg)
            self.assertIsNotNone(ds1.ram_cache)
            # Verify state file is physically pre-allocated (C3: zero sparse holes).
            self.assertGreaterEqual(os.stat(ds1.ram_cache.state_path).st_blocks * 512, len(paths))
            for idx in range(len(ds1)):
                _ = ds1[(idx, 0)]
            self.assertEqual(ds1.ram_cache.cached_count(), len(paths))
            ds1.ram_cache.close()

            zero_statvfs = SimpleNamespace(f_bavail=0, f_frsize=4096)
            with mock.patch.object(os, "statvfs", return_value=zero_statvfs):
                ds2 = _make_isolated_latent_folder(latent_dir, cache_txt, cfg)
            self.assertIsNotNone(ds2.ram_cache)
            self.assertTrue(ds2.ram_cache.reused_existing)
            self.assertEqual(ds2.ram_cache.initial_cached, len(paths))
            p, _lbl, z = ds2[(0, 1)]
            self.assertTrue(np.array_equal(z.numpy(), truth[p][1]))
            ds2.ram_cache.close()

    def test_corrupt_meta_unwritable_cache_and_ensure_open_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            latent_dir = os.path.join(tmp, "latents")
            cache_root = os.path.join(tmp, "ram_cache")
            cache_txt = os.path.join(tmp, "latent_paths_cache.txt")
            paths, truth = _create_synthetic_latent_dataset(latent_dir, num_classes=2, per_class=2)
            cfg = SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root)

            # 1. Non-dict, zero-dim shape, same-width wrong dtype (<i4 vs <f4), and object dtype (|O)
            #    in meta.json must ALL be rejected and cleanly rebuilt with a brand-new generation.
            ds = _make_isolated_latent_folder(latent_dir, cache_txt, cfg)
            self.assertIsNotNone(ds.ram_cache)
            meta_path = ds.ram_cache.meta_path
            with open(meta_path, "r", encoding="utf-8") as f:
                valid_meta = json.load(f)
            orig_gen = ds.ram_cache.generation
            ds.ram_cache.close()

            bad_metas = [
                "[]",
                json.dumps({**valid_meta, "sample_shape": [0, 8, 8]}),
                json.dumps({**valid_meta, "dtype_str": "<i4"}),
                json.dumps({**valid_meta, "dtype_str": "|O"}),
            ]
            seen_gens = {orig_gen}
            for bad_meta in bad_metas:
                with open(meta_path, "w", encoding="utf-8") as f:
                    f.write(bad_meta)
                ds_rebuilt = _make_isolated_latent_folder(latent_dir, cache_txt, cfg)
                self.assertIsNotNone(ds_rebuilt.ram_cache)
                self.assertFalse(ds_rebuilt.ram_cache.reused_existing)
                self.assertNotIn(ds_rebuilt.ram_cache.generation, seen_gens)
                seen_gens.add(ds_rebuilt.ram_cache.generation)
                # Ensure rebuilt cache actually returns float32 values matching source.
                p, _lbl, z = ds_rebuilt[(0, 0)]
                self.assertEqual(z.dtype, torch.float32)
                self.assertTrue(np.array_equal(z.numpy(), truth[p][0]))
                ds_rebuilt.ram_cache.close()

            # 2. OSError during lock/setup in open_or_create degrades cleanly to None.
            with mock.patch.object(os, "open", side_effect=PermissionError(errno.EACCES, "denied")):
                ds_denied = _make_isolated_latent_folder(latent_dir, cache_txt, cfg)
            self.assertIsNone(ds_denied.ram_cache)

            # 3. Partial failure in _ensure_open (both OSError and ValueError) closes fds/mmaps
            #    without leaks, and get() falls back cleanly to direct .npz reads.
            for exc in (OSError(errno.ENOMEM, "mmap failed"), ValueError("cannot mmap an empty file")):
                ds_leak = _make_isolated_latent_folder(latent_dir, cache_txt, cfg)
                self.assertIsNotNone(ds_leak.ram_cache)
                before_fds = set(os.listdir("/proc/self/fd"))
                real_mmap = lrc.mmap.mmap
                calls = {"n": 0}

                def _fail_second_mmap(*args, _exc=exc, **kwargs):
                    calls["n"] += 1
                    if calls["n"] == 2:
                        raise _exc
                    return real_mmap(*args, **kwargs)

                with mock.patch.object(lrc.mmap, "mmap", side_effect=_fail_second_mmap):
                    p, _lbl, z = ds_leak[(0, 0)]
                after_fds = set(os.listdir("/proc/self/fd"))
                self.assertEqual(before_fds, after_fds)
                self.assertTrue(ds_leak.ram_cache._cache_disabled)
                self.assertTrue(np.array_equal(z.numpy(), truth[p][0]))
                ds_leak.ram_cache.close()

    def test_reencoded_same_name_dataset_isolates_cache_even_with_preserved_mtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            latent_dir = os.path.join(tmp, "latents")
            cache_root = os.path.join(tmp, "ram_cache")
            cache_txt = os.path.join(tmp, "latent_paths_cache.txt")
            paths, truth1 = _create_synthetic_latent_dataset(
                latent_dir, num_classes=4, per_class=10, shape=(8, 8, 8), dtype=np.float32
            )
            cfg = SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root)

            # Run 1 warms the cache.
            ds1 = _make_isolated_latent_folder(latent_dir, cache_txt, cfg)
            self.assertIsNotNone(ds1.ram_cache)
            dir1 = ds1.ram_cache.cache_dir
            for idx in range(len(ds1)):
                _ = ds1[(idx, 0)]
            self.assertEqual(ds1.ram_cache.cached_count(), len(paths))
            ds1.ram_cache.close()

            # Case A: Re-encode sample 0 in place while preserving exact mtime -> content hash isolates.
            p0 = paths[0]
            st0 = os.stat(p0)
            new_norm = truth1[p0][0] + 100.0
            new_flip = truth1[p0][1] - 100.0
            np.savez_compressed(p0, latent=new_norm, latent_flip=new_flip)
            os.utime(p0, ns=(st0.st_atime_ns, st0.st_mtime_ns))

            ds2 = _make_isolated_latent_folder(latent_dir, cache_txt, cfg)
            self.assertIsNotNone(ds2.ram_cache)
            self.assertNotEqual(ds2.ram_cache.cache_dir, dir1)
            self.assertFalse(ds2.ram_cache.reused_existing)
            _, _, z2 = ds2[(0, 0)]
            self.assertTrue(np.array_equal(z2.numpy(), new_norm))
            dir2 = ds2.ram_cache.cache_dir
            ds2.ram_cache.close()

            # Case B: Modify a single unprobed index (>32 samples) -> per-file stat hash isolates.
            probed = set(lrc._probe_indices(len(paths)))
            unprobed_idx = next(i for i in range(len(paths)) if i not in probed)
            pu = paths[unprobed_idx]
            new_u_norm = truth1[pu][0] + 250.0
            new_u_flip = truth1[pu][1] - 250.0
            np.savez_compressed(pu, latent=new_u_norm, latent_flip=new_u_flip)
            # Advance mtime deterministically so stat changes even within one filesystem tick.
            stu = os.stat(pu)
            os.utime(pu, ns=(stu.st_atime_ns, stu.st_mtime_ns + 1_000_000_000))

            ds3 = _make_isolated_latent_folder(latent_dir, cache_txt, cfg)
            self.assertIsNotNone(ds3.ram_cache)
            self.assertNotEqual(ds3.ram_cache.cache_dir, dir2)
            self.assertFalse(ds3.ram_cache.reused_existing)
            _, _, zu = ds3[(unprobed_idx, 0)]
            self.assertTrue(np.array_equal(zu.numpy(), new_u_norm))
            ds3.ram_cache.close()

    def test_concurrent_generation_rebuild_cannot_mix_old_data_and_new_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            latent_dir = os.path.join(tmp, "latents")
            cache_root = os.path.join(tmp, "ram_cache")
            cache_txt = os.path.join(tmp, "latent_paths_cache.txt")
            paths, truth = _create_synthetic_latent_dataset(latent_dir, num_classes=2, per_class=2)
            cfg = SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root)

            # Handle A attaches to gen1 (without opening mmaps yet, like an unfetched worker).
            ds_a = _make_isolated_latent_folder(latent_dir, cache_txt, cfg)
            self.assertIsNotNone(ds_a.ram_cache)
            gen1 = ds_a.ram_cache.generation

            # Corrupt meta.json and let Handle B rebuild gen2 atomically.
            with open(ds_a.ram_cache.meta_path, "w", encoding="utf-8") as f:
                f.write("corrupt")
            ds_b = _make_isolated_latent_folder(latent_dir, cache_txt, cfg)
            self.assertIsNotNone(ds_b.ram_cache)
            self.assertNotEqual(ds_b.ram_cache.generation, gen1)

            # Handle A cannot attach to gen2's files; it disables cache and returns exact .npz data,
            # while gen2's state remains clean (0 ready, never poisoned by gen1).
            p_a, _lbl_a, z_a = ds_a[(0, 0)]
            self.assertTrue(ds_a.ram_cache._cache_disabled)
            self.assertTrue(np.array_equal(z_a.numpy(), truth[p_a][0]))
            self.assertEqual(ds_b.ram_cache.cached_count(), 0)

            p_b, _lbl_b, z_b = ds_b[(0, 0)]
            self.assertTrue(np.array_equal(z_b.numpy(), truth[p_b][0]))
            self.assertEqual(ds_b.ram_cache.cached_count(), 1)
            ds_a.ram_cache.close()
            ds_b.ram_cache.close()

    def test_corrupt_unselected_direction_does_not_block_valid_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            latent_dir = os.path.join(tmp, "latents")
            cache_root = os.path.join(tmp, "ram_cache")
            cache_txt = os.path.join(tmp, "latent_paths_cache.txt")
            paths, truth = _create_synthetic_latent_dataset(latent_dir, num_classes=2, per_class=2)

            # Rewrite sample 1 so 'latent' is valid but 'latent_flip.npy' is corrupt bytes.
            valid_norm = truth[paths[1]][0]
            tmp_good = os.path.join(tmp, "good.npz")
            np.savez_compressed(tmp_good, latent=valid_norm)
            with zipfile.ZipFile(tmp_good, "r") as zin, zipfile.ZipFile(paths[1], "w") as zout:
                zout.writestr("latent.npy", zin.read("latent.npy"))
                zout.writestr("latent_flip.npy", b"corrupt_not_a_npy_payload")

            ds_off = _make_isolated_latent_folder(
                latent_dir, cache_txt, SimpleNamespace(latent_ram_cache=False)
            )
            ds_on = _make_isolated_latent_folder(
                latent_dir,
                cache_txt,
                SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root),
            )
            self.assertIsNotNone(ds_on.ram_cache)

            # Selecting valid direction (use_flip=False) succeeds identically ON vs OFF and leaves slot uncached.
            p_off, lbl_off, z_off = ds_off[(1, 0)]
            p_on, lbl_on, z_on = ds_on[(1, 0)]
            self.assertEqual(p_off, p_on)
            self.assertEqual(lbl_off, lbl_on)
            self.assertTrue(torch.equal(z_off, z_on))
            self.assertEqual(ds_on.ram_cache.cached_count(), 0)

            # Selecting corrupt direction (use_flip=True) fails loudly in BOTH OFF and ON.
            with self.assertRaises(Exception):
                _ = ds_off[(1, 1)]
            with self.assertRaises(Exception):
                _ = ds_on[(1, 1)]
            ds_on.ram_cache.close()

    def test_sibling_sparse_cache_commitment_prevents_overcommit(self):
        with tempfile.TemporaryDirectory() as tmp:
            dir_a = os.path.join(tmp, "ds_a")
            dir_b = os.path.join(tmp, "ds_b")
            cache_root = os.path.join(tmp, "ram_cache")
            _create_synthetic_latent_dataset(dir_a, num_classes=2, per_class=4, shape=(8, 8, 8))
            _create_synthetic_latent_dataset(dir_b, num_classes=2, per_class=4, shape=(8, 8, 8))

            cfg = SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root)
            ds_a = _make_isolated_latent_folder(dir_a, os.path.join(tmp, "a.txt"), cfg)
            self.assertIsNotNone(ds_a.ram_cache)
            data_size_a = ds_a.ram_cache.total_data_nbytes
            # Simulate filesystem free space just enough for reserve + ds_b ALONE,
            # but NOT enough once ds_a's sparse commitment is accounted for.
            need_one = ds_a.ram_cache.total_data_nbytes + ds_a.ram_cache.total_state_nbytes
            reserve = max(16 * (1024 ** 2), int(need_one * 0.10))
            tight_free = need_one + reserve + (data_size_a // 2)
            tight_statvfs = SimpleNamespace(f_bavail=tight_free // 4096, f_frsize=4096)
            with mock.patch.object(os, "statvfs", return_value=tight_statvfs):
                ds_b = _make_isolated_latent_folder(dir_b, os.path.join(tmp, "b.txt"), cfg)
            self.assertIsNone(ds_b.ram_cache)
            ds_a.ram_cache.close()

    def test_cold_write_pauses_when_free_space_drops_below_ipc_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            latent_dir = os.path.join(tmp, "latents")
            cache_root = os.path.join(tmp, "ram_cache")
            cache_txt = os.path.join(tmp, "latent_paths_cache.txt")
            paths, truth = _create_synthetic_latent_dataset(latent_dir, num_classes=2, per_class=2)
            cfg = SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=cache_root)
            ds = _make_isolated_latent_folder(latent_dir, cache_txt, cfg)
            self.assertIsNotNone(ds.ram_cache)
            # Warm sample 0 while space is abundant.
            p0, _l0, z0 = ds[(0, 0)]
            self.assertTrue(np.array_equal(z0.numpy(), truth[p0][0]))
            self.assertEqual(ds.ram_cache.cached_count(), 1)

            # Force next cold write to trigger space-floor check under tight free space.
            ds.ram_cache._writes_since_space_check = lrc._COLD_WRITE_SPACE_CHECK_STRIDE
            tiny_statvfs = SimpleNamespace(f_bavail=10, f_frsize=4096)
            with mock.patch.object(os, "statvfs", return_value=tiny_statvfs):
                p1, _l1, z1 = ds[(1, 1)]
            self.assertTrue(ds.ram_cache._writes_disabled)
            self.assertTrue(np.array_equal(z1.numpy(), truth[p1][1]))
            # Sample 1 stays uncached while already-cached sample 0 remains readable from RAM.
            self.assertEqual(ds.ram_cache.cached_count(), 1)
            os.unlink(paths[0])
            p0_hot, _l0_hot, z0_hot = ds[(0, 1)]
            self.assertTrue(np.array_equal(z0_hot.numpy(), truth[p0_hot][1]))
            ds.ram_cache.close()

    def test_is_tmpfs_path_prefers_latest_overlay_mount(self):
        fake_mounts = (
            "ext4 /mnt/cache ext4 rw 0 0\n"
            "tmpfs /mnt/cache tmpfs rw 0 0\n"
        )
        with mock.patch("builtins.open", mock.mock_open(read_data=fake_mounts)):
            self.assertTrue(lrc._is_tmpfs_path("/mnt/cache/subdir"))


if __name__ == "__main__":
    unittest.main()
