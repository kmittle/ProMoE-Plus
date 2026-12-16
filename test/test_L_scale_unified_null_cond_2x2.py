"""CPU contracts for the 2026-12-16 L-scale matrix and same-run resumes."""
import copy
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import torch
import yaml

from config import cfg
from models.models_ProMoE_TC_corr_router import UNCOND_LABEL
import sample
from test import test_models_ProMoE_TC_corr_router as h
from test.test_clean_route_mechanisms import record_runs
import train
from utils import deep_update


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("scripts/_run_times/2026_12_16")
MODEL = "ProMoE_TC_L_clean_route_corr_router"
PARENT = "L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr"
# In launch priority order: (wrapper stem, teacher input, null velocities in both S1 and S2).
ARMS = (
    (PARENT + "_s1_null", "clean", True),
    ("L_estimated_null_route_student_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null",
     "estimated_null", True),
    ("L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p0_ref_vel_no_corr", "clean", False),
    ("L_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p0_ref_vel_no_corr", "estimated", False),
)
DEC13 = (PARENT, "L_estimated_route_student_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr")
DEC09_V2 = tuple(
    f"L_{teacher}_corr_router_kl_detach_base_ref_null_drop{rate}_v2"
    for rate in ("0p75", "0p25")
    for teacher in ("clean_route_student_ratio0", "estimated_route_student")
)
RESUMES = DEC13 + DEC09_V2


def load_yaml(stem):
    return yaml.safe_load((ROOT / f"configs/004_ProMoE_{stem}.yaml").read_text())


def tiny_model(stem, *, full_depth=False):
    merged = copy.deepcopy(cfg)
    deep_update(merged, load_yaml(stem))
    cls, key = train.model_dict[merged.model_name]
    kwargs = dict(merged[key], **h.MODEL_KWARGS)
    if full_depth:
        kwargs["depth"] = merged[key]["depth"]
    kwargs.update(hidden_size=16, num_heads=2)
    moe = kwargs["MoE_config"]
    moe.moe_intermediate_size = moe.shared_expert_intermediate_size = 32
    torch.manual_seed(merged.global_seed)
    return h.perturb_correctors(h.perturb(cls(**kwargs)))


class UnifiedReferenceTests(unittest.TestCase):
    def test_exact_l_overrides_and_b_counterparts(self):
        self.assertEqual(train.model_dict[MODEL], (h.clean_corr.DiT, "DiT_L_config"))
        self.assertEqual(sample.model_dict[MODEL], train.model_dict[MODEL])
        self.assertIn(MODEL, train.CLEAN_ROUTE_MODELS)
        self.assertIn(MODEL, train.CORR_ROUTER_MODELS)
        for stem, teacher, null in ARMS:
            with self.subTest(stem=stem):
                actual = load_yaml(stem)
                expected = load_yaml(PARENT)
                dit = expected["DiT_L_config"]
                dit["clean_route_config"]["teacher_input"] = teacher
                corr = dit["corr_router_config"]
                corr["no_reference_prob"] = float(null)
                if null:
                    corr["previous_state_null_class"] = True
                self.assertEqual(actual, expected)

                # Only the registry/config keys and the two FFN widths change with scale.
                scaled = load_yaml("B_" + stem.removeprefix("L_"))
                scaled["model_name"] = MODEL
                scaled["DiT_L_config"] = scaled.pop("DiT_B_config")
                moe = scaled["DiT_L_config"]["MoE_config"]
                moe["moe_intermediate_size"] = moe["shared_expert_intermediate_size"] = 2048
                self.assertEqual(actual, scaled)
                self.assertEqual(actual["gpu_ids"], [0, 1, 2, 3])
                self.assertEqual(actual["total_train_batch_size"], 256)
                self.assertIs(corr["reference_velocity_use_corrector"], False)

    def test_output_guard_and_launch_chain_in_priority_order(self):
        table = (ROOT / RUNS / "commands.md").read_text()
        self.assertNotIn("`", table)
        lines = table.splitlines()
        self.assertEqual(lines[:2], ["| 实验描述 | git分支 | 启动命令 | 输出位置 |", "|---|---|---|---|"])
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]
        self.assertTrue(all(len(row) == 4 for row in rows))
        order = [
            *(f"{stem}_resume" for stem in DEC13),
            *(stem for stem, _, _ in ARMS),
            "XL_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null",
            "XL_estimated_null_route_student_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null",
            *(f"{stem}_resume" for stem in DEC09_V2),
        ]
        self.assertEqual(len(rows), 12)
        self.assertEqual({p.stem for p in (ROOT / RUNS).glob("*.sh")}, set(order))
        for row, name in zip(rows, order):
            with self.subTest(launch=name):
                bucket = name.removesuffix("_resume")
                xl = name.startswith("XL_")
                model = "ProMoE_TC_XL_clean_route_corr_router" if xl else MODEL
                output = f"outputs/{model}/004_ProMoE_{bucket}/"
                wrapper = RUNS / f"{name}.sh"
                self.assertEqual(row[1:], ["repa", f"bash {wrapper}", output])
                self.assertIn("8 卡" if xl else "4 卡", row[0])
                self.assertTrue(os.access(ROOT / wrapper, os.X_OK))
                subprocess.run(["bash", "-n", ROOT / wrapper], check=True)
                if name.endswith("_resume"):
                    original = bucket.removesuffix("_v2")
                    date = "2026_12_09" if bucket in DEC09_V2 else "2026_12_13"
                    desc = (ROOT / RUNS / f"{name}-describe.txt").read_text()
                    for field in (f"实验 / Experiment: {name}", f"{date}/{original}.sh", output,
                                  "4 卡", "无 300K FID 停机门槛"):
                        self.assertIn(field, desc)

        helper = ROOT / "scripts/corr_router/_L_corr_router_train_sample_eval.sh"
        subprocess.run(["bash", "-n", helper], check=True)
        self.assertIn("step_already_evaluated 300000", helper.read_text())
        self.assertNotIn("promoe_300k_fid_gate", helper.read_text())
        for stem, teacher, null in ARMS:
            with self.subTest(stem=stem):
                config = f"configs/004_ProMoE_{stem}.yaml"
                output = f"outputs/{MODEL}/004_ProMoE_{stem}/"
                guard = subprocess.run(
                    [sys.executable, "-B", "scripts/check_output_dir.py", "--config", config],
                    cwd=ROOT, capture_output=True, text=True, check=True,
                )
                self.assertRegex(guard.stdout, r"RESULT\s+: OK")
                self.assertIn(output, guard.stdout)
                wrapper = RUNS / f"{stem}.sh"
                semantic = f"scripts/corr_router/run_{stem}_train_sample_eval.sh"
                self.assertTrue(os.access(ROOT / semantic, os.X_OK))
                subprocess.run(["bash", "-n", ROOT / semantic], check=True)
                launch = (ROOT / wrapper).read_text()
                self.assertIn("# Date group: 2026_12_16   GPUs needed: 4", launch)
                self.assertRegex(launch, r"(?m)^ +promoe_claim_gpus 4$")
                self.assertIn('export PROMOE_GPU_IDS_OVERRIDE="${PROMOE_CLAIMED_GPUS}"', launch)
                self.assertIn(f'exec bash "${{REPO_ROOT}}/{semantic}"', launch)
                script = (ROOT / semantic).read_text()
                self.assertIn(f'CONFIG="{config}"', script)
                self.assertIn(f'LOG="${{REPO_ROOT}}/logs/log_{stem}_train_sample_eval.log"', script)
                self.assertIn('source "${SCRIPT_DIR}/_L_corr_router_train_sample_eval.sh"', script)
                self.assertNotIn("promoe_300k_fid_gate", script)
                row = next(row for row in rows if row[2] == f"bash {wrapper}")
                self.assertIn("全 null" if null else "全 cond", row[0])
                self.assertIn(teacher, row[0])
                desc = (ROOT / RUNS / f"{stem}-describe.txt").read_text()
                for field in (f"实验 / Experiment: {stem}", f"model_name: {MODEL}", f"config: {config}",
                              f"teacher_input: {teacher}", "reference_velocity_use_corrector: false", output):
                    self.assertIn(field, desc)

    def test_auxiliary_labels_and_shared_estimates(self):
        # Keep a mix of conditional and unconditional images, away from the t=1000 mask.
        _, _, z, _, _ = h.batch(sigma_value=0.5)
        for stem, teacher, null in ARMS:
            with self.subTest(stem=stem):
                model = tiny_model(stem)
                model.y_embedder.dropout_prob = 0.0
                self.assertIs(model.previous_state_null_class, null)
                self.assertFalse(model.reference_velocity_use_corrector)
                self.assertEqual(model.gate_score_source, "corrected")
                with record_runs(model) as calls:
                    output, grads = h.train_step(model, "clean_corr", sigma_value=0.5, training_step=0)
                self.assertTrue(torch.isfinite(output).all())
                self.assertEqual(set(grads), {name for name, p in model.named_parameters() if p.requires_grad})
                self.assertTrue(all(torch.isfinite(g).all() for g in grads.values()))
                clean = teacher == "clean"
                self.assertEqual([c["grad"] for c in calls], [False] * (2 if clean else 3) + [True])
                for auxiliary in calls[:-1]:
                    self.assertIsNone(auxiliary["reference"])  # _run bypasses the corrector
                s1, s2, student = calls[0], calls[1], calls[-1]
                self.assertTrue(torch.equal(student["labels"], h.LABELS))
                routed = h.LABELS != UNCOND_LABEL
                labels = h.LABELS[routed]
                n = len(labels)
                aux_labels = torch.full_like(labels, UNCOND_LABEL) if null else labels
                self.assertTrue(torch.equal(s1["labels"], aux_labels))
                # Clean fuses the teacher suffix into S2. Estimated teachers get exactly
                # one velocity batch (no extra conditional copy for estimated_null).
                expected_s2 = torch.cat((aux_labels, labels)) if clean else aux_labels
                self.assertTrue(torch.equal(s2["labels"], expected_s2))
                teacher_run = calls[-2]
                self.assertTrue(torch.equal(teacher_run["labels"][-n:], labels))
                self.assertTrue((teacher_run["t"][-n:] == 0).all())
                x0, levels, active, _ = student["reference"]
                self.assertTrue(torch.equal(active, routed))
                velocity = model._velocity(s2["result"], s2["x"][:n])
                estimate = s2["x"][:n] - levels[routed].view(n, 1, 1, 1, 1) * velocity
                torch.testing.assert_close(x0[routed], estimate, rtol=0, atol=0)
                target = z[routed] if clean else estimate
                torch.testing.assert_close(teacher_run["x"][-n:], target, rtol=0, atol=0)

    def test_all_twelve_l_blocks_emit_training_metrics(self):
        # Keep the actual 24 interleaved layers for the log contract, shrinking widths only.
        for stem, _, _ in ARMS:
            with self.subTest(stem=stem):
                model = tiny_model(stem, full_depth=True)
                self.assertEqual(len(model.moe_blocks()), 12)
                h.train_step(model, "clean_corr", training_step=0)
                stats = train._collect_training_route_stats(model, clean_route=True, corr_router=True)
                for block in range(12):
                    self.assertGreater(stats[f"clean_route_student_max_share_b{block}"], 0)
                    self.assertGreater(stats[f"corr_router_delta_abs_b{block}"], 0)
                    self.assertTrue(torch.isfinite(stats[f"clean_route_kl_b{block}"]))
                    self.assertTrue(torch.isfinite(stats[f"corr_router_gate_neg_frac_b{block}"]))


class ResumeWrapperTests(unittest.TestCase):
    """Run the real L config parser in an isolated tree, stopping at the first metric check."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="promoe-l-resume-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.tmp = self.root / "tmp"
        self.tmp.mkdir()
        files = ["scripts/corr_router/_L_corr_router_train_sample_eval.sh", "scripts/_resume_checkpoint_step.py"]
        for bucket in RESUMES:
            files.append(RUNS / f"{bucket}_resume.sh")
            files.append(f"configs/004_ProMoE_{bucket.removesuffix('_v2')}.yaml")
        for stem in DEC13:
            files.append(f"scripts/corr_router/run_{stem}_train_sample_eval.sh")
        for path in files:
            dest = self.root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, dest)

        (self.root / "scripts/_run_times/claim_gpus.sh").write_text("""
promoe_claim_gpus() {
    echo "claim $1"
    export PROMOE_CLAIMED_GPUS=4,5,6,7
    export WRAPPER_PID=$$
    trap promoe_gpu_release EXIT
}
promoe_gpu_release() { echo "release $PROMOE_CLAIMED_GPUS"; }
""")
        (self.root / "scripts/_python_env.sh").write_text("""
PROMOE_TRAIN_PYTHON=cpu_python
PROMOE_EVAL_PYTHON=false
cpu_python() {
    case "$1" in
        -c|-|scripts/_resume_checkpoint_step.py) "$TEST_PYTHON" -B "$@" ;;
        *) echo "unexpected entrypoint: $1" >&2; return 99 ;;
    esac
}
""")
        (self.root / "scripts/_eval_metric_helpers.sh").write_text(r"""
promoe_eval_file_metrics_valid() {
    printf '%s\n' "$CONFIG" "$CUSTOM_CFG_NAME" "$OUTPUT_BASE" "$LOG" \
        "$PROMOE_RESUME" "$PROMOE_PIN_RESUME_CHECKPOINT" "$GPU_IDS" > "$REPO_ROOT/observed"
    cp "$CONFIG" "$REPO_ROOT/selected.yaml"
    if [[ -n "${INTERRUPT:-}" ]]; then
        # Signal only the isolated wrapper that invoked this child.
        [[ "$PPID" == "$WRAPPER_PID" ]] || exit 91
        trap 'echo received-TERM; exit 143' TERM
        trap 'echo received-INT; exit 130' INT
        kill -s "$INTERRUPT" "$WRAPPER_PID"
        sleep 2
        exit 92
    fi
    exit "${PIPELINE_STATUS:-0}"
}
""")

    def checkpoint_dir(self, bucket):
        return self.root / "outputs" / MODEL / f"004_ProMoE_{bucket}" / "checkpoints"

    def launch(self, bucket, **overrides):
        env = dict(PATH=os.environ["PATH"], TMPDIR=str(self.tmp), TEST_PYTHON=sys.executable,
                   CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", PROMOE_RESUME="0", PROMOE_PIN_RESUME_CHECKPOINT="1")
        proc = subprocess.run(
            ["bash", RUNS / f"{bucket}_resume.sh"], cwd=self.root, env={**env, **overrides},
            text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(list(self.tmp.iterdir()), [], proc.stderr)
        return proc

    def test_all_missing_or_empty_checkpoints_fail_before_claim(self):
        for bucket in RESUMES:
            with self.subTest(bucket=bucket):
                directory = self.checkpoint_dir(bucket)
                for empty in (False, True):
                    if empty:
                        directory.mkdir(parents=True)
                        (directory / "ckpt_step_300000.pth").touch()
                        (directory / "ckpt_step_bad.pth").write_bytes(b"invalid")
                    result = self.launch(bucket)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"no nonempty ckpt_step_*.pth found in {directory}", result.stderr)
                    self.assertNotIn("claim ", result.stdout)

    def test_resume_uses_the_original_bucket_and_config(self):
        for bucket in RESUMES:
            directory = self.checkpoint_dir(bucket)
            directory.mkdir(parents=True)
            for step in (90000, 300000):
                (directory / f"ckpt_step_{step}.pth").write_bytes(b"saved")
            (directory / "ckpt_step_450000.pth").touch()
            base = self.root / f"configs/004_ProMoE_{bucket.removesuffix('_v2')}.yaml"
            config = self.root / f"configs/004_ProMoE_{bucket}.yaml"
            modes = ("temporary", "symlink", "server") if bucket in DEC09_V2 else ("original",)
            for mode in modes:
                with self.subTest(bucket=bucket, mode=mode):
                    if mode == "symlink":
                        config.symlink_to(base)
                    elif mode == "server":
                        config.unlink()
                        config.write_text(base.read_text() + "# server-local config\n")
                    manual = mode == "temporary"
                    result = self.launch(bucket, PROMOE_GPU_IDS_OVERRIDE="0,1,2,3" if manual else "")
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn("latest checkpoint ckpt_step_300000.pth", result.stdout)
                    self.assertEqual(result.stdout.count("claim 4"), 0 if manual else 1)
                    observed = (self.root / "observed").read_text().splitlines()
                    selected = self.root / observed[0]
                    self.assertEqual(observed[1:4], [
                        config.stem, str(directory.parent), str(self.root / f"logs/log_{bucket}_train_sample_eval.log")
                    ])
                    self.assertEqual(observed[4:], ["1", "0", "0,1,2,3" if manual else "4,5,6,7"])
                    if mode in ("temporary", "symlink"):
                        self.assertEqual(selected.name, config.name)
                        self.assertEqual(selected.parent.parent, self.tmp)
                        self.assertFalse(selected.parent.exists())
                        self.assertEqual(config.is_symlink(), mode == "symlink")
                        self.assertEqual((self.root / "selected.yaml").read_bytes(), base.read_bytes())
                        if manual:
                            self.assertFalse(config.exists())
                            self.assertNotIn("release ", result.stdout)
                        else:
                            self.assertEqual(result.stdout.count("release 4,5,6,7"), 1)
                    else:
                        self.assertEqual(selected, config)
                        self.assertEqual((self.root / "selected.yaml").read_bytes(), config.read_bytes())

    def test_temporary_resume_propagates_failure_and_signals_before_release(self):
        bucket = DEC09_V2[0]
        directory = self.checkpoint_dir(bucket)
        directory.mkdir(parents=True)
        (directory / "ckpt_step_450000.pth").write_bytes(b"saved")
        for sig, expected in (("", 17), ("TERM", 143), ("INT", 130)):
            with self.subTest(signal=sig):
                result = self.launch(bucket, INTERRUPT=sig, PIPELINE_STATUS="17")
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                self.assertEqual(result.stdout.count("release 4,5,6,7"), 1)
                if sig:
                    self.assertIn(f"received-{sig}", result.stdout)
                    self.assertLess(result.stdout.index(f"received-{sig}"), result.stdout.index("release "))


if __name__ == "__main__":
    unittest.main()
