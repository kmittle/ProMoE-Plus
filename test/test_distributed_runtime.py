"""CPU tests for launch isolation and pre-collective initialization."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import distributed_runtime as runtime
import sample
import train
import utils
from scripts._run_times.two_node_control import launcher_env


def worker_env(rank, count=4, *, visible_devices=""):
    return dict(LOCAL_RANK=str(rank % count), RANK=str(rank), WORLD_SIZE=str(count * 2),
                GROUP_RANK=str(rank // count), NODE_RANK=str(rank // count),
                LOCAL_WORLD_SIZE=str(count), MASTER_ADDR="host0", MASTER_PORT="29623",
                CUDA_VISIBLE_DEVICES=visible_devices, PROMOE_LAUNCHER="torchrun", PROMOE_NNODES="2")


class LaunchTests(unittest.TestCase):
    def test_spawn_ignores_host_job_and_rebuilds_per_gpu(self):
        for count in (4, 8):
            env = dict(worker_env(3), PROMOE_LAUNCHER="spawn", WORLD_SIZE="4",
                       TORCHELASTIC_USE_AGENT_STORE="True")
            with patch.dict(os.environ, env, clear=True):
                parent = runtime.resolve_distributed_launch(list(range(count)))
                self.assertFalse(parent.is_worker)
                self.assertNotIn("TORCHELASTIC_USE_AGENT_STORE", os.environ)
                self.assertEqual((parent.master_addr, parent.num_nodes), ("localhost", 1))
                self.assertEqual(parent.world_size, count)
                for gpu in range(count):
                    cfg = SimpleNamespace(runtime=parent)
                    child = runtime.worker_runtime(cfg, gpu)
                    self.assertTrue(child.is_worker)
                    self.assertEqual((child.global_rank, child.local_rank, cfg.rank), (gpu,) * 3)

    def test_both_launcher_styles_and_seeds(self):
        for rank in range(8):
            env = worker_env(rank, visible_devices="1,3,5,7")
            if rank % 2:
                env.pop("PROMOE_LAUNCHER")
            with patch.dict(os.environ, env, clear=True):
                result = runtime.resolve_distributed_launch(range(8), expected_world_size=8)
                self.assertEqual((result.node_rank, result.local_rank), divmod(rank, 4))
                self.assertEqual(result.global_rank, rank)
                self.assertEqual(result.world_size, 8)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "1,3,5,7")
                self.assertEqual(train._training_seed(42, result.world_size, rank), 336 + rank)
                self.assertEqual(sample._sampling_seed(42, rank), 42 + rank)

    def test_invalid_launch_is_not_a_spawn_fallback(self):
        for key, value in (("NODE_RANK", "1"), ("LOCAL_RANK", "1"), ("RANK", "8"),
                           ("WORLD_SIZE", "7"), ("MASTER_PORT", ""), ("PROMOE_NNODES", "1"),
                           ("LOCAL_WORLD_SIZE", "0"), ("PROMOE_LAUNCHER", "unknown")):
            with self.subTest(key=key), patch.dict(os.environ, dict(worker_env(0), **{key: value}), clear=True):
                with self.assertRaises(ValueError):
                    runtime.resolve_distributed_launch()
        for env in (worker_env(0), {"LOCAL_RANK": "0"}):
            with patch.dict(os.environ, env, clear=True), self.assertRaises(ValueError):
                runtime.resolve_distributed_launch(expected_world_size=4)
        self.assertEqual(train._per_rank_batch_size(256, 8), 32)
        with self.assertRaises(ValueError):
            train._per_rank_batch_size(257, 8)

    def test_launcher_preserves_local_cvd_and_uses_threads_per_host(self):
        with patch("os.cpu_count", return_value=12):
            env = launcher_env({}, 1, "4,5,6,7")
            self.assertEqual(env["OMP_NUM_THREADS"], "3")
            self.assertEqual(launcher_env({"MKL_NUM_THREADS": "2"}, 0, "0,1,2,3")["OMP_NUM_THREADS"], "2")
            with patch.dict(os.environ, {}, clear=True), patch.object(torch, "set_num_threads") as setter:
                utils.configure_training_threads(4)
                setter.assert_called_once_with(3)

    def test_comm_hook_opt_in(self):
        model = Mock(spec=torch.nn.parallel.DistributedDataParallel)
        model.parameters.return_value = iter([SimpleNamespace(is_cuda=True)])
        with patch.dict(os.environ, {}, clear=True), patch.object(torch.distributed, "is_initialized", return_value=True), \
                patch.object(torch.distributed, "get_world_size", return_value=8):
            for name in ("", "none"):
                os.environ["PROMOE_DDP_COMM_HOOK"] = name
                utils.register_ddp_comm_hook_if_requested(model)
            model.register_comm_hook.assert_not_called()
            os.environ["PROMOE_DDP_COMM_HOOK"] = "bf16"
            utils.register_ddp_comm_hook_if_requested(model)
            self.assertEqual(model.register_comm_hook.call_args.args[1].__name__, "bf16_compress_hook")
            os.environ["PROMOE_DDP_COMM_HOOK"] = "bad"
            with self.assertRaises(ValueError):
                utils.register_ddp_comm_hook_if_requested(model)

    def test_dataloader_options(self):
        for mode in ("spawn", "torchrun"):
            cfg = SimpleNamespace(img_num_workers=0, prefetch_factor=2)
            rt = SimpleNamespace(launcher=mode)
            opts = train._training_dataloader_kwargs(cfg, rt)
            for name in ("persistent_workers", "prefetch_factor", "multiprocessing_context"):
                self.assertNotIn(name, opts)
            cfg.img_num_workers = 2
            opts = train._training_dataloader_kwargs(cfg, rt)
            self.assertTrue(opts["persistent_workers"])
            self.assertEqual(opts.get("multiprocessing_context"), "spawn" if mode == "torchrun" else None)

    def test_read_only_vae_and_incomplete_cache(self):
        rt = SimpleNamespace(global_rank=0, local_rank=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "org--model"
            path.mkdir()
            (path / "config.json").write_text("{}")
            load = Mock(return_value="weights")
            with self.assertRaises(FileNotFoundError):
                runtime.prepare_vae_cache("org/model", path, rt, load)
            load.assert_not_called()
            (path / "diffusion_pytorch_model.safetensors").write_bytes(b"ok")
            for explicit in (path, None):
                self.assertEqual(runtime.prepare_vae_cache("org/model", explicit, rt, load,
                                                          local_root=directory), "weights")
                load.assert_called_with("org/model", vae_path=str(path))
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_separate_outputs_rejected_before_logging(self):
        import copy
        from config import cfg
        with patch.object(sample, "cfg", copy.deepcopy(cfg)), patch.object(sample, "setup_logging") as log, \
                patch.object(sample, "init_distributed_process_group") as init:
            with self.assertRaisesRegex(ValueError, "separate experiment"):
                sample.main(output_dir="outputs", model_name="X", custom_cfg_name="test",
                            corr_reference_separate_output=True,
                            sample_checkpoint_dir="outputs/X/test/checkpoints")
            log.assert_not_called()
            init.assert_not_called()
