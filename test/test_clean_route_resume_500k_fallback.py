"""CPU checks for the December 29 clean-route continuation and isolated fallback."""

import ast
import copy
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
MODEL = "ProMoE_TC_B_clean_route"
NAME = "004_ProMoE_B_clean_route_student_ratio0"
ORIGINAL = Path(f"configs/{NAME}.yaml")
CONFIG = Path(f"configs/resume_500k/{NAME}.yaml")
SCRIPT = Path("scripts/clean_route/run_B_clean_route_student_ratio0_resume_500k_train_sample_eval.sh")
WRAPPER = Path("scripts/_run_times/2026_12_29/B_clean_route_student_ratio0_resume_500k.sh")
LATENTS = "/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz"
METRICS = "FID: 99.0\nInception Score: 23.0\n"  # valid but worse than both historical gates


class ConfigTests(unittest.TestCase):
    def test_same_model_and_only_five_deployment_changes(self):
        old = yaml.safe_load((ROOT / ORIGINAL).read_text())
        new = yaml.safe_load((ROOT / CONFIG).read_text())
        self.assertEqual(CONFIG.name, ORIGINAL.name)
        self.assertEqual(new["model_name"], MODEL)
        self.assertEqual(new, dict(old, latent_data_path=LATENTS, resume_checkpoint=True,
                                   num_steps=500001, save_ckpt_interval=10000,
                                   step_list_for_sample=[300000, 500000]))
        self.assertNotIn("resume_checkpoint_step", new)
        wrapper = (ROOT / WRAPPER).read_text()
        self.assertIn("promoe_claim_gpus 4", wrapper)
        self.assertIn('exec bash "${REPO_ROOT}/' + str(SCRIPT) + '"', wrapper)
        self.assertIn(f'CONFIG="{CONFIG}"', (ROOT / SCRIPT).read_text())
        for path in (WRAPPER, SCRIPT):
            self.assertTrue(os.access(ROOT / path, os.X_OK))
            subprocess.run(["bash", "-n", str(ROOT / path)], check=True)

    def test_full_b_cpu_forward_and_backward(self):
        import torch
        from config import cfg
        from models.auxiliary_loss import backward_with_auxiliary_loss
        from train import CLEAN_ROUTE_MODELS, CORR_REFERENCE_MODELS, _compute_flow_mse_loss, model_dict
        from utils import deep_update

        def merged(path):
            config = copy.deepcopy(cfg)
            deep_update(config, yaml.safe_load((ROOT / path).read_text()))
            return config

        old, new = merged(ORIGINAL), merged(CONFIG)
        self.assertIn(new.model_name, CLEAN_ROUTE_MODELS)
        self.assertNotIn(new.model_name, CORR_REFERENCE_MODELS)
        cls, key = model_dict[new.model_name]
        self.assertEqual((cls, key), model_dict[old.model_name])
        self.assertEqual(old[key], new[key])
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            original = cls(**old[key]).cpu()
            torch.default_generator.manual_seed(0)
            model = cls(**new[key]).cpu().train()
            initial = original.state_dict()
            self.assertEqual(initial.keys(), model.state_dict().keys())
            for name, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, initial[name]), name)
            del initial, original
            self.assertEqual((len(model.blocks), len(model.moe_blocks())), (12, 6))
            self.assertEqual(model.teacher_sigma_ratio, 0.0)
            for block in model.moe_blocks():
                self.assertEqual((block.contrastive_source, block.align_lam, block.align_temperature),
                                 ("student", 0.0005, 0.07))
                self.assertFalse(hasattr(block, "corrector"))
            z, noise = torch.randn(2, 3, 4, 1, 32, 32)
            sigma = torch.tensor([0.2, 0.5, 0.8])
            x = torch.lerp(z, noise, sigma[:, None, None, None, None])
            torch.default_generator.manual_seed(1)
            pred = model(x, 1000 * sigma, torch.tensor([2, 1000, 7]), clean_route_z=z,
                         clean_route_noise=noise, clean_route_sigma=sigma, training_step=300001)
            self.assertEqual(pred.shape, (3, 8, 32, 32))
            loss = _compute_flow_mse_loss(pred[:, :4].unsqueeze(2), noise - z)
            self.assertTrue(torch.isfinite(loss))
            backward_with_auxiliary_loss(loss, torch.amp.GradScaler("cpu", enabled=False), 1)
            for name, p in model.named_parameters():
                if p.requires_grad:
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
            for block in model.moe_blocks():
                self.assertGreater(block.last_kl.item(), 0)
                self.assertGreater(block.cluster_centers.grad.abs().max().item(), 0)


# Only these lightweight entrypoints exist in the temporary repository.
PHASE_STUB = r'''
import argparse, json, os
from pathlib import Path
from types import SimpleNamespace
import yaml

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path)
parser.add_argument("--step_list_for_sample", type=int)
args = parser.parse_args()
cfg = yaml.safe_load(args.config.read_text())
output = Path("outputs") / cfg["model_name"] / args.config.stem
ckpts = output / "checkpoints"
kind = Path(__file__).stem
step = args.step_list_for_sample if kind == "sample" else cfg["num_steps"] - 1
with open("events.jsonl", "a") as f:
    f.write(json.dumps(dict(kind=kind, step=step, name=args.config.stem, cfg=cfg,
                            gpu=os.environ["CUDA_VISIBLE_DEVICES"])) + "\n")
if kind == "train":
    if "resume_checkpoint_step" in cfg:
        pinned = ckpts / f"ckpt_step_{cfg['resume_checkpoint_step']}.pth"
        assert not pinned.is_symlink() and pinned.is_file() and pinned.stat().st_size
    else:
        assert not output.exists() or not list(output.iterdir())
    if os.getenv("FAIL_TRAIN"):
        raise SystemExit(19)
    if not os.getenv("NO_SAVE"):
        ckpts.mkdir(parents=True, exist_ok=True)
        (ckpts / f"ckpt_step_{step}.pth").write_bytes(b"saved")
else:
    source = Path(cfg.get("sample_checkpoint_dir", ckpts))
    assert source.resolve() == ckpts.resolve()
    assert (source / f"ckpt_step_{step}.pth").stat().st_size
    assert "resume_checkpoint_step" not in cfg
    for scale in cfg["guide_scale_list"]:
        folder = sampling_folder_name(SimpleNamespace(**cfg), scale)
        (output / "sample" / f"step{step}" / folder / "images").mkdir(parents=True, exist_ok=True)
'''

EVAL_STUB = r'''
import json, os, sys
from pathlib import Path
images = Path(sys.argv[1])
assert images.is_dir() and sys.argv[2:] == ["--count", "50000"]
with open("../events.jsonl", "a") as f:
    f.write(json.dumps(dict(kind="eval", images=str(images), gpu=os.environ["CUDA_VISIBLE_DEVICES"])) + "\n")
fid = "nan" if os.getenv("BAD_METRICS") and "_cfg1.5_" in str(images) else "99.0"
Path(str(images) + "_eval_openai.txt").write_text(f"FID: {fid}\nInception Score: 23.0\n")
'''


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="clean-route-500k-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "outputs" / MODEL / NAME
        self.alternate = self.output.with_name(NAME + "_v2")
        self.latents = self.root / "test latents"
        self.latents.mkdir()
        self.events = self.root / "events.jsonl"
        for path in (CONFIG, SCRIPT, WRAPPER, Path("scripts/_eval_metric_helpers.sh")):
            dest = self.root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, dest)
        (self.root / "scripts/_python_env.sh").write_text(
            f"PROMOE_TRAIN_PYTHON={shlex.quote(sys.executable)}\n"
            f"PROMOE_EVAL_PYTHON={shlex.quote(sys.executable)}\n"
            "git() { return 1; }\n"
        )
        (self.root / "scripts/_run_times/claim_gpus.sh").write_text(
            'promoe_claim_gpus() { [[ "$1" == 4 ]] && PROMOE_CLAIMED_GPUS=4,5,6,7; }\n'
        )
        # Reuse the real sampler's directory naming without importing or launching it.
        code = ast.parse((ROOT / "sample.py").read_text())
        naming = next(node for node in code.body if isinstance(node, ast.FunctionDef)
                      and node.name == "sampling_folder_name")
        (self.root / "train.py").write_text(PHASE_STUB)
        (self.root / "sample.py").write_text(ast.unparse(naming) + "\n" + PHASE_STUB)
        (self.root / "evaluation").mkdir()
        (self.root / "evaluation/run_eval.py").write_text(EVAL_STUB)

    def launch(self, *, error=None, **overrides):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PROMOE_", "BASH_FUNC_"))}
        env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PROMOE_LATENT_PATH=str(self.latents),
                   TMPDIR=str(self.root), **overrides)
        self.events.write_text("")
        result = subprocess.run(["bash", str(WRAPPER)], cwd=self.root, env=env,
                                text=True, capture_output=True, timeout=30)
        if error is None:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn(error, result.stdout + result.stderr)
        return result.stdout, [json.loads(line) for line in self.events.read_text().splitlines()]

    def checkpoint(self, step, *, root=None, content=b"ckpt"):
        path = (root or self.output) / "checkpoints" / f"ckpt_step_{step}.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def metrics(self, step, *, root=None, scales=(1.0, 1.5)):
        for scale in scales:
            f = ((root or self.output) / "sample" / f"step{step}" /
                 f"img256_cfg{scale}_seed0_FID50K_bs128_ema" / "images_eval_openai.txt")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(METRICS)

    def assert_flow(self, rows, phases, *, root=None, gpu="4,5,6,7"):
        bucket = root or self.output
        self.assertEqual([e["kind"] for e in rows], [k for _ in phases for k in ("train", "sample", "eval", "eval")])
        for i, (step, pin) in enumerate(phases):
            train, sample, *evaluations = rows[4 * i:4 * (i + 1)]
            self.assertEqual(train["cfg"]["num_steps"], step + 1)
            if pin is None:
                self.assertNotIn("resume_checkpoint_step", train["cfg"])
            else:
                self.assertEqual(train["cfg"]["resume_checkpoint_step"], pin)
            for event in (train, sample):
                self.assertEqual((event["step"], event["name"], event["gpu"]), (step, bucket.name, gpu))
                self.assertEqual(event["cfg"]["gpu_ids"], list(map(int, gpu.split(","))))
                self.assertEqual(event["cfg"]["latent_data_path"], str(self.latents))
                self.assertIs(event["cfg"]["resume_checkpoint"], True)
            for scale, event in zip((1.0, 1.5), evaluations):
                self.assertEqual(event["gpu"], gpu.split(",")[0])
                self.assertTrue(Path(event["images"]).is_relative_to(bucket))
                self.assertIn(f"_cfg{scale}_", event["images"])

    def test_latest_numeric_pin_ignores_mtime_empty_files_and_links(self):
        original = self.checkpoint(300000)
        latest = self.checkpoint(480000)
        os.utime(latest, (1, 1))
        self.checkpoint(485000, content=b"")
        self.checkpoint("broken")
        latest.with_name("ckpt_step_490000.pth").symlink_to(original)
        self.metrics(300000)
        _, rows = self.launch(PROMOE_GPU_IDS_OVERRIDE="7,2,1,5")
        self.assert_flow(rows, [(500000, 480000)], gpu="7,2,1,5")

    def test_300k_with_valid_metrics_resumes_exactly_300k(self):
        self.checkpoint(300000)
        self.metrics(300000)
        _, rows = self.launch()
        self.assert_flow(rows, [(500000, 300000)])

    def test_missing_bucket_fresh_then_resume_without_fid_gate(self):
        log, rows = self.launch()
        self.assertIn("FALLBACK", log)
        self.assert_flow(rows, [(300000, None), (500000, 300000)])

    def test_empty_bucket_explicit_fresh_then_skip_when_complete(self):
        self.output.mkdir(parents=True)
        _, rows = self.launch(PROMOE_RESUME="0")
        self.assert_flow(rows, [(300000, None), (500000, 300000)])
        self.latents.rmdir()
        self.assertFalse(self.launch()[1])
        self.assertFalse(self.launch(PROMOE_RESUME="0", error="empty original")[1])

    def test_orphan_switches_to_v2_and_preserves_old_artifacts(self):
        old = self.checkpoint(300000, content=b"")
        self.metrics(300000)
        before = list(self.output.rglob("*"))
        log, rows = self.launch()
        self.assertIn("FALLBACK", log)
        self.assert_flow(rows, [(300000, None), (500000, 300000)], root=self.alternate)
        self.assertEqual(list(self.output.rglob("*")), before)
        self.assertEqual(old.stat().st_size, 0)
        self.assertFalse(self.launch()[1])

    def test_v2_interrupted_training_reuses_its_own_latest(self):
        self.output.mkdir(parents=True)
        (self.output / "training.log").write_text("old run")
        self.checkpoint(350000, root=self.alternate)
        self.metrics(300000, root=self.alternate)
        _, rows = self.launch()
        self.assert_flow(rows, [(500000, 350000)], root=self.alternate)

    def test_intermediate_checkpoint_rescan_between_phases(self):
        self.checkpoint(120000)
        _, rows = self.launch()
        self.assert_flow(rows, [(300000, 120000), (500000, 300000)])

    def test_zero_padded_pin_preserves_filename_and_decimal_order(self):
        self.checkpoint(70000)
        self.checkpoint("0080000")
        _, rows = self.launch()
        self.assert_flow(rows, [(300000, "0080000"), (500000, 300000)])

    def test_failed_resume_never_restarts_from_scratch(self):
        self.checkpoint(300000)
        self.metrics(300000)
        _, rows = self.launch(FAIL_TRAIN="1", error="exit 19")
        self.assertEqual([e["kind"] for e in rows], ["train"])
        self.assertEqual(rows[0]["cfg"]["resume_checkpoint_step"], 300000)
        self.assertFalse(self.alternate.exists())

    def test_later_checkpoint_needs_earlier_metrics_or_exact_checkpoint(self):
        self.checkpoint(410000)
        self.assertFalse(self.launch(error="incomplete step 300000")[1])
        self.checkpoint(300000)
        self.metrics(300000, scales=(1.0,))
        _, rows = self.launch()
        self.assertEqual([e["kind"] for e in rows[:2]], ["sample", "eval"])
        self.assertIn("_cfg1.5_", rows[1]["images"])
        self.assert_flow(rows[2:], [(500000, 410000)])

    def test_bad_metrics_prevent_resume_and_repair_without_retraining(self):
        _, rows = self.launch(BAD_METRICS="1", error="valid FID/IS")
        self.assertEqual([e["kind"] for e in rows], ["train", "sample", "eval", "eval"])
        _, rows = self.launch()
        self.assertEqual([e["kind"] for e in rows[:2]], ["sample", "eval"])
        self.assert_flow(rows[2:], [(500000, 300000)])

    def test_out_of_bounds_and_unsafe_buckets_are_rejected(self):
        self.output.parent.mkdir(parents=True)
        self.output.symlink_to(self.latents, target_is_directory=True)
        self.assertFalse(self.launch(error="symlink")[1])
        self.output.unlink()
        self.checkpoint(500001)
        self.assertFalse(self.launch(error="beyond 500K")[1])

    def test_symlink_checkpoint_directory_is_not_a_resume_source(self):
        self.output.mkdir(parents=True)
        (self.output / "checkpoints").symlink_to(self.latents, target_is_directory=True)
        self.assertFalse(self.launch(error="symlink")[1])

    def test_unsafe_or_nonempty_v2_does_not_fall_back_again(self):
        self.output.mkdir(parents=True)
        (self.output / "sample").mkdir()
        self.assertFalse(self.launch(PROMOE_RESUME="0", error="empty original")[1])
        self.alternate.symlink_to(self.latents, target_is_directory=True)
        self.assertFalse(self.launch(error="symlink")[1])
        self.alternate.unlink()
        self.alternate.mkdir()
        (self.alternate / "training.log").touch()
        self.assertFalse(self.launch(error="Nonempty _v2")[1])
        self.checkpoint(500010, root=self.alternate)
        self.assertFalse(self.launch(error="beyond 500K")[1])

    def test_missing_latents_only_block_training(self):
        self.latents.rmdir()
        self.assertFalse(self.launch(error="Latent directory not found")[1])
        self.checkpoint(500000)
        self.metrics(300000)
        _, rows = self.launch()
        self.assertEqual([e["kind"] for e in rows], ["sample", "eval", "eval"])
        self.assertEqual(rows[0]["step"], 500000)

    def test_no_checkpoint_written_blocks_sampling(self):
        _, rows = self.launch(NO_SAVE="1", error="incomplete step 300000")
        self.assertEqual([e["kind"] for e in rows], ["train"])

    def test_invalid_inputs_fail_before_training(self):
        self.assertFalse(self.launch(PROMOE_RESUME="2", error="PROMOE_RESUME")[1])
        for gpu in ("1,1,2,3", "1,01,2,3", "0,1,2", "a,b,c,d"):
            with self.subTest(gpu=gpu):
                error = "integer" if "a" in gpu else "distinct"
                self.assertFalse(self.launch(PROMOE_GPU_IDS_OVERRIDE=gpu, error=error)[1])


if __name__ == "__main__":
    unittest.main()
