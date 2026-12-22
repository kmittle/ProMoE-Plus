"""CPU-only tests for eight logical ranks, two node layouts, NAS and resume."""
from copy import deepcopy
import os
from pathlib import Path
import pickle
from types import SimpleNamespace
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler

import distributed_runtime as runtime
import sample
import train
from test.test_distributed_runtime import worker_env
from test.test_latent_ram_cache import _create_synthetic_latent_dataset, _make_isolated_latent_folder
from utils import find_free_port


def _rank_main(rank, size, ports, root):
    # Keep CUDA masked from interpreter startup through checkpoint RNG capture.
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert "TORCHELASTIC_USE_AGENT_STORE" not in os.environ
    os.environ.update(worker_env(rank, size // 2))
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(ports[0]), GLOO_SOCKET_IFNAME="lo")
    rt = runtime.resolve_distributed_launch(expected_world_size=size)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    runtime.init_distributed_process_group(rt, "gloo", 60)
    try:
        assert rt.node_rank == rank // (size // 2) and rt.local_rank == rank % (size // 2)
        value = torch.tensor(rank)
        dist.all_reduce(value)
        assert value.item() == size * (size - 1) // 2
        root = Path(root)
        os.chdir(root)
        dist.barrier()
        dataset = train.LatentFolder(str(root / "latents"), SimpleNamespace(latent_ram_cache=False))
        images = train.CustomImageFolder(str(root / "images"), SimpleNamespace(image_size=256))
        assert images.image_paths == sorted(images.image_paths)
        assert dataset.latent_paths == sorted(dataset.latent_paths)
        contract = train._build_sampler_contract(dataset, "distributed", 42, 2)
        runtime.require_agreement("paths", (contract, images.image_paths))
        _checkpoint_roundtrip(rt, root, dataset, contract, ports)
        _shared_files(rt, root)
    finally:
        dist.destroy_process_group()


def _checkpoint_roundtrip(rt, root, dataset, contract, ports):
    size, rank = rt.world_size, rt.global_rank
    # Save with the real v2 producer. Re-enter with a single-host spawn group,
    # then restore that group's checkpoint in the original two-node geometry.
    parent = runtime.DistributedRuntime("spawn", 0, 1, 0, size, 0, size, "127.0.0.1", ports[1], False)
    module = torch.nn.Linear(2, 1)
    ema = deepcopy(module)
    optim = torch.optim.AdamW(module.parameters())
    module(torch.ones(2, 2)).sum().backward()
    optim.step()
    torch.manual_seed(100 + rank)
    rng = torch.get_rng_state()
    for step in (0, 1):
        state = dict(next_step=step + 1, sampler_epoch=0, sampler_batch_offset=step + 1,
                     data_batches_seen=step + 1, grad_mix=1, batches_per_epoch=4, run_id="a"*32)
        # Emulate the unnormalized identity written by a direct Python entrypoint.
        saved = deepcopy(contract)
        if step == 0:
            saved["dataset"] = train._dataset_sampler_identity(
                dataset, dataset_type_override="__main__.LatentFolder")
        train.save_checkpoint(SimpleNamespace(module=module), ema, optim, step, state, str(root),
                              global_seed=42, sampler_contract=saved)
        dist.barrier()
        dist.destroy_process_group()
        os.environ["MASTER_PORT"] = ports[step + 1]
        next_rt = runtime.runtime_for_spawn_worker(parent, rank) if step == 0 else rt
        runtime.init_distributed_process_group(next_rt, "gloo", 60)
        resumed = train.load_latest_checkpoint(
            module, ema, optim, str(root), step, rank=rank, world_size=size,
            batches_per_epoch=4, global_seed=42, sampler_contract=contract, dataset=dataset,
        )
        assert resumed["next_step"] == step + 1
        assert "cuda" not in resumed["rng_state"]
        assert torch.equal(resumed["rng_state"]["torch"], rng)
        if step == 1:
            # A valid payload stored under a different step must not be adopted.
            if rank == 0:
                (root / "ckpt_step_5.pth").write_bytes((root / "ckpt_step_1.pth").read_bytes())
            dist.barrier()
            with patch("train.logging.error"), patch("traceback.print_exc"):
                try:
                    train.load_latest_checkpoint(module, ema, optim, str(root), 5, rank=rank, world_size=size,
                                                 batches_per_epoch=4, global_seed=42,
                                                 sampler_contract=contract, dataset=dataset)
                except RuntimeError as exc:
                    assert "resume_checkpoint_step" in str(exc)
                else:
                    raise AssertionError("incorrect step accepted")
        train._verify_training_state("a"*32, resumed, 42, size, contract)
        try:
            train._verify_training_state("a"*32, dict(resumed, next_step=rank), 42, size, contract)
        except RuntimeError as exc:
            assert "differs across ranks" in str(exc)
        else:
            raise AssertionError("rank divergence accepted")


def _shared_files(rt, root):
    def fake_vae(vae_id, local_root=None, vae_path=None):
        if vae_path:
            return Path(vae_path).name
        assert rt.global_rank == 0
        (root / "publisher").touch(exist_ok=False)
        target = Path(local_root) / vae_id
        target.mkdir()
        (target / "config.json").write_text("{}")
        (target / "model.bin").write_bytes(b"weights")

    assert runtime.prepare_vae_cache("vae", None, rt, fake_vae, local_root=root) == "vae"
    def fail(*args, **kwargs):
        raise OSError("synthetic VAE error")
    try:
        runtime.prepare_vae_cache("missing", None, rt, fail, local_root=root)
    except RuntimeError as exc:
        assert "synthetic VAE error" in str(exc)
    else:
        raise AssertionError("publication error not synchronized")

    cfg = SimpleNamespace(output_dir=str(root), step_list_for_sample=[3])
    target = root / "checkpoints/ckpt_step_3.pth"
    if rt.global_rank == 0:
        target.parent.mkdir()
        writer = threading.Timer(0.3, target.write_bytes, args=(b"ready",))
        writer.start()
    _, paths, steps = sample._sampling_checkpoints(cfg, rt, timeout=5)
    assert paths == [str(target)] and steps == [3]
    if rt.global_rank == 0:
        writer.join()
    real_wait = runtime.wait_readable
    def missing_on_one_node(path, timeout):
        if rt.node_rank:
            raise FileNotFoundError("synthetic NAS delay")
        real_wait(path, timeout)
    with patch.object(sample, "wait_readable", missing_on_one_node):
        try:
            sample._sampling_checkpoints(cfg, rt, timeout=0)
        except RuntimeError as exc:
            assert "synthetic NAS delay" in str(exc)
        else:
            raise AssertionError("missing checkpoint accepted")


class GlooCompatibilityTests(unittest.TestCase):
    def setUp(self):
        isolated = patch.dict(os.environ, CUDA_VISIBLE_DEVICES="")
        isolated.start()
        self.addCleanup(isolated.stop)
        for key in ("TORCHELASTIC_USE_AGENT_STORE", "PROMOE_LATENT_RAM_CACHE", "PROMOE_LATENT_RAM_CACHE_DIR"):
            os.environ.pop(key, None)

    def test_two_launchers_one_group_and_cross_topology_resume(self):
        for size in (4, 8):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _create_synthetic_latent_dataset(root / "latents", num_classes=2, per_class=3)
                for cls in ("c", "a"):
                    folder = root / "images" / cls
                    folder.mkdir(parents=True)
                    for name in ("b.jpg", "a.jpg"):
                        (folder / name).touch()
                ports = set()
                while len(ports) < 3:
                    ports.add(str(find_free_port()))
                mp.spawn(_rank_main, args=(size, list(ports), tmp), nprocs=size)
                self.assertFalse(list((root / "preprocess").glob("*.part")))

    def test_aliases_require_exact_order_labels_and_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, _ = _create_synthetic_latent_dataset(tmp, num_classes=2, per_class=4)
            ds = _make_isolated_latent_folder(tmp, str(Path(tmp)/"list"), SimpleNamespace(latent_ram_cache=False))
            current = train._build_sampler_contract(ds, "distributed", 42, 2)
            self.assertEqual(current["dataset"]["type"], "__mp_main__.LatentFolder")
            for prefix in ("__mp_main__", "__main__", "train"):
                legacy = train._dataset_sampler_identity(ds, dataset_type_override=prefix+".LatentFolder")
                saved = dict(current, dataset=legacy)
                train._validate_sampler_contract(saved, current, dataset=ds)
                with self.assertRaises(ValueError):
                    train._validate_sampler_contract(dict(saved, global_seed=1), current, dataset=ds)
                for attr, changed in (("latent_paths", paths[::-1]), ("class_to_idx", {"0000":1, "0001":0})):
                    with patch.object(ds, attr, changed), self.assertRaises(ValueError):
                        new = train._build_sampler_contract(ds, "distributed", 42, 2)
                        train._validate_sampler_contract(saved, new, dataset=ds)

    def test_symlinked_latent_root_matches_scan_cache_and_real_root_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "storage" / "latents"
            alias = root / "mounted"
            paths, _ = _create_synthetic_latent_dataset(real, num_classes=2, per_class=3)
            alias.symlink_to(real.parent, target_is_directory=True)
            via_link = str(alias / "latents")
            index = str(root / "paths.txt")
            cfg = SimpleNamespace(latent_ram_cache=False)
            cold = _make_isolated_latent_folder(via_link, index, cfg)
            with patch.object(train.LatentFolder, "_get_latent_paths", side_effect=AssertionError("rescan")):
                hot = _make_isolated_latent_folder(via_link, index, cfg)
                direct = _make_isolated_latent_folder(str(real), index, cfg)
            self.assertEqual(cold.latent_paths, hot.latent_paths)
            self.assertTrue(all(path.startswith(via_link + os.sep) for path in hot.latent_paths))
            self.assertEqual(direct.latent_paths, paths)
            identity = train._dataset_sampler_identity(cold)
            for dataset in (hot, direct):
                self.assertEqual(train._dataset_sampler_identity(dataset), identity)
                self.assertEqual(train._build_sampler_contract(dataset, "distributed", 0, 32),
                                 train._build_sampler_contract(cold, "distributed", 0, 32))

    def test_legacy_v2_hot_cache_resolves_samples_but_not_symlink_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            real = root / "real" / "latents"
            paths, _ = _create_synthetic_latent_dataset(real, num_classes=2, per_class=3)
            (root / "mounted").symlink_to(real.parent, target_is_directory=True)
            alias = str(root / "mounted" / "latents")
            index = root / "index.txt"
            index.write_text("\n".join(paths))
            ds = _make_isolated_latent_folder(alias, str(index), SimpleNamespace(latent_ram_cache=False))
            self.assertEqual(os.path.relpath(paths[0], alias), "../../real/latents/0000/sample_0000.latent.npz")
            current = train._build_sampler_contract(ds, "distributed", 42, 2)
            for prefix in ("__mp_main__", "__main__", "train"):
                saved_type = prefix + ".LatentFolder"
                # Reconstruct the old cache reader's output independently of resolve_paths.
                with self.subTest(prefix=prefix), patch.object(ds, "latent_paths", paths):
                    old_identity = train._dataset_sampler_identity(ds, dataset_type_override=saved_type)
                self.assertNotEqual(old_identity["ordered_samples_sha256"],
                                    current["dataset"]["ordered_samples_sha256"])
                saved = dict(current, dataset=old_identity)
                train._validate_sampler_contract(saved, current, dataset=ds)
                for attr, value in (("latent_paths", ds.latent_paths[::-1]),
                                    ("class_to_idx", {"0000": 1, "0001": 0})):
                    with self.subTest(prefix=prefix, attr=attr), patch.object(ds, attr, value):
                        changed = train._build_sampler_contract(ds, "distributed", 42, 2)
                        with self.assertRaisesRegex(ValueError, "sampler contract differs"):
                            train._validate_sampler_contract(saved, changed, dataset=ds)
                for key in ("global_seed", "per_rank_batch_size"):
                    with self.subTest(prefix=prefix, key=key), self.assertRaises(ValueError):
                        train._validate_sampler_contract(dict(saved, **{key: 9}), current, dataset=ds)
                for invalid in (dict(old_identity, type="other.LatentFolder"),
                                dict(old_identity, ordered_samples_sha256="0" * 64)):
                    with self.assertRaises(ValueError):
                        train._validate_sampler_contract(dict(current, dataset=invalid), current, dataset=ds)

    def test_zero_worker_image_augmentation_leaves_training_rng_untouched(self):
        cfg = SimpleNamespace(image_size=32, img_num_workers=0)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "0"
            folder.mkdir()
            Image.new("RGB", (48, 40)).save(folder / "source.png")
            ds = train.SeededImageFolder(tmp, transform=train._training_image_transform(cfg))
            opts = train._training_dataloader_kwargs(cfg, SimpleNamespace(launcher="torchrun"))
            opts["pin_memory"] = False
            sampler = train.ResumableBatchSampler([[0]], seed=17)
            loader = DataLoader(ds, batch_sampler=sampler, generator=torch.Generator(), **opts)
            # Model CUDA state with a second CPU generator, without touching any device.
            cuda_rng = torch.Generator().manual_seed(31)
            before_cuda, before_cpu = cuda_rng.get_state(), torch.get_rng_state()
            with patch.object(torch.cuda, "manual_seed_all", side_effect=cuda_rng.manual_seed) as seed_all:
                images, _ = next(iter(loader))
            self.assertEqual(tuple(images.shape), (1, 3, 32, 32))
            seed_all.assert_not_called()
            self.assertTrue(torch.equal(before_cuda, cuda_rng.get_state()))
            self.assertTrue(torch.equal(before_cpu, torch.get_rng_state()))

    def test_spawn_image_transform_binds_nondefault_resolution(self):
        cfg = SimpleNamespace(image_size=512, img_num_workers=1, prefetch_factor=2)
        transform = pickle.loads(pickle.dumps(train._training_image_transform(cfg)))
        image = Image.new("RGB", (640, 560))
        self.assertEqual(transform.transforms[0](image).size, (512, 512))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "0"
            folder.mkdir()
            image.save(folder / "source.png")
            ds = train.SeededImageFolder(tmp, transform=transform)
            opts = train._training_dataloader_kwargs(cfg, SimpleNamespace(launcher="torchrun"))
            opts["pin_memory"] = False
            self.assertEqual(opts["multiprocessing_context"], "spawn")
            images, labels = next(iter(DataLoader(ds, **opts)))
            self.assertEqual(tuple(images.shape), (1, 3, 512, 512))
            self.assertEqual(labels.tolist(), [0])

    def test_open_mmap_spawn_loader_across_epochs_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_synthetic_latent_dataset(root / "latents", num_classes=2, per_class=6)
            cfg = SimpleNamespace(latent_ram_cache=True, latent_ram_cache_dir=str(root / "ram"),
                                  img_num_workers=2, prefetch_factor=2)
            os.environ.update(PROMOE_LATENT_RAM_CACHE="1", PROMOE_LATENT_RAM_CACHE_DIR=cfg.latent_ram_cache_dir)
            ds = _make_isolated_latent_folder(str(root / "latents"), str(root / "list"), cfg)
            ds[(0, 0)]
            self.assertIsNotNone(ds.ram_cache._data_mm)
            bs = train.ResumableBatchSampler(BatchSampler(DistributedSampler(ds, 1, 0, seed=42),
                                                        batch_size=2, drop_last=False), seed=42)
            opts = train._training_dataloader_kwargs(cfg, SimpleNamespace(launcher="torchrun"))
            opts["pin_memory"] = False
            loader = DataLoader(ds, batch_sampler=bs, **opts)
            try:
                for epoch in (0, 1):
                    bs.set_epoch(epoch)
                    bs.set_start_batch(0)
                    expected = list(DataLoader(ds, batch_sampler=bs, num_workers=0))
                    bs.set_start_batch(epoch * 2)
                    actual = list(loader)
                    self.assertEqual(len(actual), len(expected)-epoch*2)
                    for (p, y, x), (q, z, w) in zip(expected[epoch*2:], actual):
                        self.assertEqual(p, q)
                        self.assertTrue(torch.equal(y, z) and torch.equal(x, w))
            finally:
                del loader
                ds.ram_cache.close()
