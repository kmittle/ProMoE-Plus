"""CPU unit tests for sampling expert-load backfill and the 4-GPU December queue script."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyses import run_backfill_sample_expert_load as backfill
from sample import denoise_latents, model_dict, sampling_folder_name, _sampling_input_batches
from sample_expert_load import SampleExpertLoad


QUEUE_SCRIPT = REPO_ROOT / "scripts" / "run_backfill_dec_expert_load_4gpu.sh"


def _tiny_corr_router_yaml(output_dir: str) -> dict:
    return {
        "model_name": "ProMoE_TC_B_clean_route_corr_router",
        "output_dir": output_dir,
        "image_size": 64,
        "global_seed": 0,
        "corr_reference_velocity": "cfg",
        "DiT_B_config": {
            "input_size": 8,
            "patch_size": 2,
            "depth": 2,
            "hidden_size": 64,
            "num_heads": 4,
            "mlp_ratio": 2,
            "qk_norm": False,
            "clean_route_config": {
                "contrastive_source": "student",
                "teacher_sigma_ratio": 0.0,
                "align_lam": 0.0005,
                "align_start_step": 0,
                "align_warmup_steps": 0,
                "align_temperature": 0.07,
                "teacher_input": "clean",
                "align_detach_base": True,
                "align_detach_correction": False,
            },
            "corr_router_config": {
                "hidden_dim": 32,
                "skip_intervals": [1, 4],
                "no_reference_prob": 1.0,
                "reference_dropout_mode": "null_class",
                "previous_state_mode": "model_velocity",
                "reference_velocity_use_corrector": False,
                "use_reference_embedding": True,
                "use_score_input": True,
            },
            "MoE_config": {
                "num_routed_experts": 4,
                "moe_intermediate_size": 64,
                "shared_expert_intermediate_size": 64,
                "load_balance_loss_coef": 0,
                "norm_topk_prob": False,
                "seq_aux": False,
                "use_shared_expert": True,
                "interleave": True,
                "init_MoeMLP": False,
                "top_k": 1,
                "router_weight_mode": "identity",
                "routing_contrastive_lam": 1,
                "use_top_k_for_routing_contrastive": True,
                "routing_contrastive_temperature": 0.07,
            },
        },
        "step_list_for_sample": [300000, 500000],
        "guide_scale_list": [1.0, 1.5],
        "num_fid_samples": 50000,
        "sample_batch_size": 2,
        "sample_steps": 3,
        "sample_shift": 1.0,
        "save_img_num": 50000,
        "save_inception_features": False,
    }


class DecemberManifestTests(unittest.TestCase):
    def test_all_32_december_manifest_configs_load_and_validate(self):
        syntax = subprocess.run(["bash", "-n", str(QUEUE_SCRIPT)], capture_output=True, text=True)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        dry = subprocess.run(
            ["bash", str(QUEUE_SCRIPT), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        rows = re.findall(
            r"^\s+\d+\.\s+\[(\d{4}_\d{2}_\d{2})\]\s+(\S+)\s+cfg=(\S+)\s+buckets=(\S+)",
            dry.stdout,
            re.MULTILINE,
        )
        self.assertEqual(len(rows), 32, f"Expected 32 December models, got {len(rows)}:\n{dry.stdout}")

        seen_buckets = set()
        for date_str, label, cfg_rel, bucket_spec in rows:
            self.assertTrue(date_str.startswith("2026_12_"), f"Unexpected date {date_str} for {label}")
            candidates = None if bucket_spec == "<YAML" else bucket_spec.split(",")
            run_cfg = backfill.load_experiment_config(
                str(REPO_ROOT / cfg_rel),
                custom_cfg_name_candidates=candidates,
            )
            self.assertIn(run_cfg.model_name, model_dict)
            key = (run_cfg.model_name, run_cfg.custom_cfg_name)
            self.assertNotIn(key, seen_buckets, f"Duplicate output bucket in manifest: {key}")
            seen_buckets.add(key)
            if run_cfg.model_name == "ProMoE_TC_L":
                self.assertEqual(getattr(run_cfg, "corr_reference_velocity", "conditional"), "conditional")
                self.assertFalse(sampling_folder_name(run_cfg, 1.0).endswith("_corr_ref_cfg"))
            else:
                self.assertEqual(run_cfg.corr_reference_velocity, "cfg")
                if getattr(run_cfg, "corr_reference_separate_output", False):
                    self.assertFalse(sampling_folder_name(run_cfg, 1.0).endswith("_corr_ref_cfg"))
                else:
                    self.assertTrue(sampling_folder_name(run_cfg, 1.0).endswith("_corr_ref_cfg"))


class BackfillEngineTests(unittest.TestCase):
    def setUp(self):
        outputs_root = REPO_ROOT / "outputs"
        outputs_root.mkdir(exist_ok=True)
        self.tmp_outputs = Path(tempfile.mkdtemp(prefix="_test_backfill_", dir=outputs_root))
        self.tmp_cfg_dir = Path(tempfile.mkdtemp(prefix="promoe_backfill_cfg_"))

    def tearDown(self):
        shutil.rmtree(self.tmp_outputs, ignore_errors=True)
        shutil.rmtree(self.tmp_cfg_dir, ignore_errors=True)

    def test_backfill_parity_preserves_images_and_protects_larger_archives(self):
        cfg_data = _tiny_corr_router_yaml(str(self.tmp_outputs))
        cfg_path = self.tmp_cfg_dir / "004_ProMoE_B_test_backfill.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

        loaded_cfg = backfill.load_experiment_config(str(cfg_path))
        model_class, config_name = model_dict[loaded_cfg.model_name]
        torch.manual_seed(1234)
        model = model_class(**getattr(loaded_cfg, config_name)).eval()

        ckpt_dir = Path(loaded_cfg.output_dir) / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"ema_model_state_dict": model.state_dict()}, ckpt_dir / "ckpt_step_300000.pth")

        # Dry-run with --device cuda:0 must NOT initialize CUDA on CPU-only hosts.
        dry_report = backfill.run_backfill(
            str(cfg_path), num_samples=4, device_str="cuda:0", dry_run=True
        )
        self.assertEqual(len(dry_report["dry_run_pending"]), 2)

        # Pre-create existing images & OpenAI eval log for CFG 1.0 only; verify untouched.
        cfg1_folder = (
            Path(loaded_cfg.output_dir)
            / "sample"
            / "step300000"
            / sampling_folder_name(loaded_cfg, 1.0)
        )
        images_dir = cfg1_folder / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        sentinel_png = images_dir / "img000000_class0.png"
        sentinel_eval = cfg1_folder / "images_eval_openai.txt"
        sentinel_png.write_bytes(b"PNG_SENTINEL")
        sentinel_eval.write_text("FID: 12.34\n", encoding="utf-8")

        report = backfill.run_backfill(
            str(cfg_path),
            num_samples=4,
            device_str="cpu",
        )
        self.assertEqual(report["missing_steps"], [500000])
        self.assertEqual(len(report["completed"]), 2)
        self.assertEqual(report["skipped"], [])

        # Existing PNG/eval untouched; CFG 1.5 folder did NOT create an empty images/ dir.
        self.assertEqual(sentinel_png.read_bytes(), b"PNG_SENTINEL")
        self.assertEqual(sentinel_eval.read_text(encoding="utf-8"), "FID: 12.34\n")
        cfg15_folder = (
            Path(loaded_cfg.output_dir)
            / "sample"
            / "step300000"
            / sampling_folder_name(loaded_cfg, 1.5)
        )
        self.assertFalse((cfg15_folder / "images").exists())

        # Bitwise parity check against direct sample.denoise_latents on CFG 1.5 WITH
        # multi-CFG RNG advancement (guide_idx=1 -> prefix_batches=2).
        expected_load = SampleExpertLoad.create(model, loaded_cfg, total_batches=2)
        torch.manual_seed(loaded_cfg.global_seed)
        y_null = torch.full((2,), loaded_cfg.num_classes, dtype=torch.long)
        with torch.no_grad():
            for idx, (noise, y) in enumerate(
                _sampling_input_batches(
                    2, 2, (4, 1, 8, 8), loaded_cfg.num_classes, torch.device("cpu"), prefix_batches=2
                )
            ):
                denoise_latents(
                    model, noise, y, y_null, loaded_cfg, 1.5, torch.device("cpu"),
                    uses_corr_reference=True, expert_load=expected_load,
                )
                expected_load.mark_batch(idx)
        expected_counts = expected_load.local_counts().numpy()
        with np.load(cfg15_folder / "expert_load_stats.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["counts"], expected_counts)
            self.assertTrue(saved["sampled_batch_mask"].all())
            self.assertEqual(saved["counts"].shape, (3, 1, 4))
            meta = json.loads(str(saved["metadata"]))
            self.assertEqual(meta["total_samples"], 4)
        summary = json.loads((cfg15_folder / "expert_load_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["recorded_images"], 4)
        self.assertTrue(summary["is_complete"])

        # Re-run at same or smaller target must skip without reloading checkpoint,
        # EVEN IF expert_load_summary.json is missing (interrupted between renames).
        (cfg15_folder / "expert_load_summary.json").unlink()
        with mock.patch.object(backfill, "_load_project_checkpoint", side_effect=AssertionError("should skip")):
            skip_same = backfill.run_backfill(str(cfg_path), num_samples=4, device_str="cpu")
            skip_smaller = backfill.run_backfill(str(cfg_path), num_samples=2, device_str="cpu")
        self.assertEqual(len(skip_same["skipped"]), 2)
        self.assertEqual(len(skip_smaller["skipped"]), 2)
        self.assertEqual(skip_same["completed"], [])

        # Larger target upgrades cleanly to 6 images.
        upgraded = backfill.run_backfill(str(cfg_path), num_samples=6, device_str="cpu")
        self.assertEqual(len(upgraded["completed"]), 2)
        summary_up = json.loads((cfg15_folder / "expert_load_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary_up["recorded_images"], 6)

        # Partial archive from a larger (e.g. 50K) sample.py run must NOT be clobbered by smaller backfill.
        with np.load(cfg1_folder / "expert_load_stats.npz", allow_pickle=False) as saved:
            meta_large = json.loads(str(saved["metadata"]))
            meta_large["total_batches"] = 20
            meta_large["total_samples"] = 40
            partial_mask = np.zeros(20, dtype=bool)
            partial_mask[0] = True
            large_arrays = {k: saved[k] for k in saved.files}
            large_arrays["sampled_batch_mask"] = partial_mask
            large_arrays["metadata"] = json.dumps(meta_large)
            np.savez(cfg1_folder / "expert_load_stats.npz", **large_arrays)
        (cfg1_folder / "expert_load_summary.json").unlink(missing_ok=True)

        protected = backfill.run_backfill(
            str(cfg_path), guide_scales_override=[1.0], num_samples=4, device_str="cpu"
        )
        self.assertEqual(protected["completed"], [])
        self.assertEqual(protected["skipped"][0][2], "skip_in_progress_larger")

        # Concurrent publish during denoising: simulate a 50K archive landing right before publish.
        (cfg1_folder / "expert_load_stats.npz").unlink()
        real_denoise = backfill.denoise_latents
        injected = [False]

        def denoise_with_concurrent_50k(*args, **kwargs):
            out = real_denoise(*args, **kwargs)
            if not injected[0]:
                injected[0] = True
                full_large = dict(large_arrays)
                full_large["sampled_batch_mask"] = np.ones(20, dtype=bool)
                np.savez(cfg1_folder / "expert_load_stats.npz", **full_large)
            return out

        with mock.patch.object(backfill, "denoise_latents", side_effect=denoise_with_concurrent_50k):
            race_report = backfill.run_backfill(
                str(cfg_path), guide_scales_override=[1.0], num_samples=4, device_str="cpu"
            )
        self.assertEqual(race_report["completed"], [])
        self.assertEqual(race_report["skipped"][0][2], "skip_complete")
        with np.load(cfg1_folder / "expert_load_stats.npz", allow_pickle=False) as saved:
            self.assertEqual(json.loads(str(saved["metadata"]))["total_samples"], 40)

        # Uncoordinated 50K sample.py publish landing AFTER inspect_existing_stats
        # right before os.link must trigger FileExistsError and preserve the 50K archive.
        (cfg1_folder / "expert_load_stats.npz").unlink()
        real_link = backfill.os.link
        link_raced = [False]

        def link_after_uncoordinated_50k(src, dst):
            if not link_raced[0] and Path(dst).name == "expert_load_stats.npz":
                link_raced[0] = True
                full_large = dict(large_arrays)
                full_large["sampled_batch_mask"] = np.ones(20, dtype=bool)
                np.savez(dst, **full_large)
            return real_link(src, dst)

        with mock.patch.object(backfill.os, "link", side_effect=link_after_uncoordinated_50k):
            link_race_report = backfill.run_backfill(
                str(cfg_path), guide_scales_override=[1.0], num_samples=4, device_str="cpu"
            )
        self.assertTrue(link_raced[0])
        self.assertEqual(link_race_report["completed"], [])
        self.assertEqual(link_race_report["skipped"][0][2], "skip_complete")
        with np.load(cfg1_folder / "expert_load_stats.npz", allow_pickle=False) as saved:
            self.assertEqual(json.loads(str(saved["metadata"]))["total_samples"], 40)

        # Transient OSError reading an existing NPZ (at read_bytes level, before zipfile
        # could convert tail OSError into BadZipFile) must fail closed (never overwrite).
        with mock.patch.object(Path, "read_bytes", side_effect=OSError("transient NAS EIO")):
            with self.assertRaises(OSError):
                backfill.inspect_existing_stats(cfg1_folder, loaded_cfg, 300000, 1.0, 4)

        # Corrupt .npy and non-dict metadata JSON must return "run" AND end-to-end
        # backfill must replace them cleanly without crashing inside finish().
        np.save(cfg1_folder / "expert_load_stats.npz", np.zeros(3))
        os.replace(cfg1_folder / "expert_load_stats.npz.npy", cfg1_folder / "expert_load_stats.npz")
        action, _ = backfill.inspect_existing_stats(cfg1_folder, loaded_cfg, 300000, 1.0, 4)
        self.assertEqual(action, "run")
        replaced_npy = backfill.run_backfill(
            str(cfg_path), guide_scales_override=[1.0], num_samples=4, device_str="cpu"
        )
        self.assertEqual(len(replaced_npy["completed"]), 1)

        np.savez(cfg1_folder / "expert_load_stats.npz", metadata=json.dumps([1, 2, 3]))
        action, _ = backfill.inspect_existing_stats(cfg1_folder, loaded_cfg, 300000, 1.0, 4)
        self.assertEqual(action, "run")

        # Custom --guide-scales overlapping YAML scales must receive disjoint RNG indices.
        self.assertEqual(
            backfill._assign_guide_scale_rng_indices([1.5, 2.0], [1.0, 1.5]),
            [1, 2],
        )
        self.assertEqual(
            backfill._assign_guide_scale_rng_indices([2.0, 1.5, 1.0], [1.0, 1.5]),
            [2, 1, 0],
        )

        # Dangling symlink must be rejected early even under force=True before loading checkpoint.
        (cfg1_folder / "expert_load_stats.npz").unlink()
        (cfg1_folder / "expert_load_stats.npz").symlink_to(self.tmp_cfg_dir / "nonexistent.npz")
        with (
            mock.patch.object(backfill, "_load_project_checkpoint", side_effect=AssertionError("should fail early")),
            self.assertRaises(ValueError),
        ):
            backfill.run_backfill(
                str(cfg_path), guide_scales_override=[1.0], num_samples=4, device_str="cpu", force=True
            )
        (cfg1_folder / "expert_load_stats.npz").unlink()

    def test_bucket_candidate_resolution_prefers_requested_nonempty_checkpoints(self):
        model_name = "ProMoE_TC_L"
        base_ckpt = self.tmp_outputs / model_name / "004_ProMoE_L_baseline" / "checkpoints"
        v2_ckpt = self.tmp_outputs / model_name / "004_ProMoE_L_baseline_v2" / "checkpoints"
        base_ckpt.mkdir(parents=True)
        v2_ckpt.mkdir(parents=True)
        # v2 has only a non-target 50K ckpt and an empty 0-byte 300K placeholder; base has real 300K.
        (v2_ckpt / "ckpt_step_50000.pth").write_bytes(b"non_target")
        (v2_ckpt / "ckpt_step_300000.pth").write_bytes(b"")
        (base_ckpt / "ckpt_step_300000.pth").write_bytes(b"real_base_300k")

        picked = backfill.resolve_bucket_stem(
            str(self.tmp_outputs),
            model_name,
            ["004_ProMoE_L_baseline_v2", "004_ProMoE_L_baseline"],
            requested_steps=[300000, 500000],
        )
        self.assertEqual(picked, "004_ProMoE_L_baseline")

        # Once v2 has a non-empty requested 300K ckpt, v2 wins.
        (v2_ckpt / "ckpt_step_300000.pth").write_bytes(b"real_v2_300k")
        picked_v2 = backfill.resolve_bucket_stem(
            str(self.tmp_outputs),
            model_name,
            ["004_ProMoE_L_baseline_v2", "004_ProMoE_L_baseline"],
            requested_steps=[300000, 500000],
        )
        self.assertEqual(picked_v2, "004_ProMoE_L_baseline_v2")


class FourGpuQueueScriptTests(unittest.TestCase):
    def setUp(self):
        outputs_root = REPO_ROOT / "outputs"
        outputs_root.mkdir(exist_ok=True)
        self.tmp_run_dir = Path(tempfile.mkdtemp(prefix="_test_queue_run_", dir=outputs_root))
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="promoe_queue_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp_run_dir, ignore_errors=True)
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_4gpu_queue_drains_all_jobs_once_with_single_gpu_and_isolates_failure(self):
        stub = self.tmp_dir / "stub_backfill.py"
        events_log = self.tmp_dir / "events.jsonl"
        stub.write_text(
            "import argparse, fcntl, json, os, sys, time\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--config', required=True)\n"
            "p.add_argument('--custom-cfg-name', default='')\n"
            "p.add_argument('--num-samples', type=int, required=True)\n"
            "p.add_argument('--device', default='cuda:0')\n"
            "args, _ = p.parse_known_args()\n"
            "time.sleep(0.05)\n"
            "rec = {'config': args.config, 'bucket': args.custom_cfg_name, "
            "'gpu': os.environ.get('CUDA_VISIBLE_DEVICES', ''), 'num_samples': args.num_samples}\n"
            f"with open({str(events_log)!r}, 'a', encoding='utf-8') as f:\n"
            "    fcntl.flock(f.fileno(), fcntl.LOCK_EX)\n"
            "    f.write(json.dumps(rec) + '\\n')\n"
            "    f.flush()\n"
            "if os.environ.get('FAIL_CONFIG', '') and args.config.endswith(os.environ['FAIL_CONFIG']):\n"
            "    sys.exit(7)\n",
            encoding="utf-8",
        )

        manifest = self.tmp_dir / "manifest.txt"
        lines = []
        for idx in range(8):
            cfg_file = self.tmp_dir / f"job_{idx}.yaml"
            cfg_file.write_text("model_name: ProMoE_TC_L\n", encoding="utf-8")
            bucket = f"bucket_{idx}_v2,bucket_{idx}" if idx == 0 else ""
            lines.append(f"2026_12_13|job_{idx}|{cfg_file}|{bucket}")
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Reject RUN_DIR outside outputs/ WITHOUT creating it.
        outside_run_dir = self.tmp_dir / "outside_should_not_exist"
        bad_env = dict(
            os.environ,
            PROMOE_GPU_IDS_OVERRIDE="0,1,2,3",
            PROMOE_BACKFILL_MANIFEST_FILE=str(manifest),
            PROMOE_BACKFILL_PYTHON_OVERRIDE=sys.executable,
            PROMOE_BACKFILL_ENTRYPOINT_OVERRIDE=str(stub),
            PROMOE_BACKFILL_RUN_DIR=str(outside_run_dir),
        )
        res_outside = subprocess.run(
            ["bash", str(QUEUE_SCRIPT)], cwd=str(REPO_ROOT), env=bad_env, capture_output=True, text=True
        )
        self.assertNotEqual(res_outside.returncode, 0)
        self.assertFalse(outside_run_dir.exists())

        # Reject symlinked component inside outputs/ (even with glob chars like [t]est)
        # WITHOUT creating jobs/ inside target.
        real_target = self.tmp_run_dir / "real_target"
        real_target.mkdir()
        symlink_dir = self.tmp_run_dir / "[t]est"
        symlink_dir.symlink_to(real_target)
        sym_env = dict(bad_env, PROMOE_BACKFILL_RUN_DIR=str(symlink_dir / "nested"))
        res_sym = subprocess.run(
            ["bash", str(QUEUE_SCRIPT)], cwd=str(REPO_ROOT), env=sym_env, capture_output=True, text=True
        )
        self.assertNotEqual(res_sym.returncode, 0)
        self.assertFalse((real_target / "nested").exists())

        # Reject slash-only RUN_DIR ("outputs//") and pre-flight GPU failure WITHOUT creating dirs.
        slash_env = dict(bad_env, PROMOE_BACKFILL_RUN_DIR="outputs//")
        res_slash = subprocess.run(
            ["bash", str(QUEUE_SCRIPT)], cwd=str(REPO_ROOT), env=slash_env, capture_output=True, text=True
        )
        self.assertNotEqual(res_slash.returncode, 0)
        self.assertFalse((REPO_ROOT / "outputs" / "jobs").exists())

        bad_gpu_run = self.tmp_run_dir / "should_not_create_on_bad_gpu"
        bad_gpu_env = dict(bad_env, PROMOE_GPU_IDS_OVERRIDE="abc", PROMOE_BACKFILL_RUN_DIR=str(bad_gpu_run))
        res_bad_gpu = subprocess.run(
            ["bash", str(QUEUE_SCRIPT)], cwd=str(REPO_ROOT), env=bad_gpu_env, capture_output=True, text=True
        )
        self.assertNotEqual(res_bad_gpu.returncode, 0)
        self.assertFalse(bad_gpu_run.exists())

        base_env = dict(
            bad_env,
            PROMOE_BACKFILL_NUM_SAMPLES="256",
            PROMOE_BACKFILL_RUN_DIR=str(self.tmp_run_dir / "run_with_fail"),
            FAIL_CONFIG="job_4.yaml",
        )
        res_fail = subprocess.run(
            ["bash", str(QUEUE_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=base_env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_fail.returncode, 1, res_fail.stdout + res_fail.stderr)
        records = [json.loads(line) for line in events_log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), 8)
        self.assertEqual(len({r["config"] for r in records}), 8)
        for rec in records:
            self.assertIn(rec["gpu"], {"0", "1", "2", "3"})
            self.assertEqual(rec["num_samples"], 256)
        bucket_by_cfg = {Path(r["config"]).name: r["bucket"] for r in records}
        self.assertEqual(bucket_by_cfg["job_0.yaml"], "bucket_0_v2,bucket_0")

        summary_lines = (self.tmp_run_dir / "run_with_fail" / "summary.tsv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(summary_lines), 9)  # header + 8 jobs
        statuses = [line.split("\t")[4] for line in summary_lines[1:]]
        self.assertEqual(statuses.count("OK"), 7)
        self.assertEqual(statuses.count("FAIL(rc=7)"), 1)

        # Clean pass exits 0 with OK=8.
        events_log.unlink()
        ok_env = dict(
            base_env,
            FAIL_CONFIG="",
            PROMOE_BACKFILL_RUN_DIR=str(self.tmp_run_dir / "run_ok"),
        )
        res_ok = subprocess.run(
            ["bash", str(QUEUE_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=ok_env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_ok.returncode, 0, res_ok.stdout + res_ok.stderr)
        self.assertIn("OK=8 FAIL=0 RECORDED=8/8", res_ok.stdout)


if __name__ == "__main__":
    unittest.main()
