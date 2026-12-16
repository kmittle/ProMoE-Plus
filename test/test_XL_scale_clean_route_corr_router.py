"""CPU checks for the 2026-12-16 8-GPU XL clean-teacher corr_router experiment."""
import copy
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

import torch
import yaml

from config import cfg
from hw_monitor import STEP_TIMING_FWD_KEYS, StepForwardTimer, detect_teacher_kind
import sample
from test import test_models_ProMoE_TC_corr_router as h
from test.test_clean_route_mechanisms import record_runs
import train
from utils import deep_update


ROOT = Path(__file__).resolve().parents[1]
DATE_DIR = ROOT / "scripts/_run_times/2026_12_16"
XL_STEM = "XL_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr"
L_STEM = "L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr"
REQUIRED_LATENT_PATH = "/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz"

TINY_XL_KWARGS = dict(
    h.MODEL_KWARGS,
    hidden_size=16,
    depth=28,  # real XL depth (14 interleaved MoE blocks)
    num_heads=2,
)


def _load_yaml(stem: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / f"004_ProMoE_{stem}.yaml").read_text())


class XLScaleCleanRouteConfigAndWrapperTests(unittest.TestCase):
    def test_xl_config_is_isomorphic_to_l_and_valid_for_8_gpus(self):
        xl_cfg = _load_yaml(XL_STEM)
        l_cfg = _load_yaml(L_STEM)

        self.assertEqual(xl_cfg["model_name"], "ProMoE_TC_XL_clean_route_corr_router")
        self.assertEqual(xl_cfg["gpu_ids"], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(xl_cfg["total_train_batch_size"] % len(xl_cfg["gpu_ids"]), 0)
        self.assertEqual(xl_cfg["img_num_workers"], 8)
        self.assertEqual(xl_cfg["latent_data_path"], REQUIRED_LATENT_PATH)
        self.assertTrue(xl_cfg["use_encoded_latents"])
        self.assertEqual(xl_cfg["corr_reference_velocity"], "cfg")

        expected = copy.deepcopy(l_cfg)
        expected["model_name"] = "ProMoE_TC_XL_clean_route_corr_router"
        expected["gpu_ids"] = [0, 1, 2, 3, 4, 5, 6, 7]
        expected["img_num_workers"] = 8
        xl_model_cfg = expected.pop("DiT_L_config")
        xl_model_cfg["MoE_config"]["moe_intermediate_size"] = 2304
        xl_model_cfg["MoE_config"]["shared_expert_intermediate_size"] = 2304
        expected["DiT_XL_config"] = xl_model_cfg
        self.assertEqual(xl_cfg, expected)

        # Four-way registry and schema consistency.
        self.assertIn(xl_cfg["model_name"], train.model_dict)
        self.assertEqual(train.model_dict[xl_cfg["model_name"]], sample.model_dict[xl_cfg["model_name"]])
        _, cfg_key = train.model_dict[xl_cfg["model_name"]]
        self.assertEqual(cfg_key, "DiT_XL_config")
        self.assertIn(cfg_key, xl_cfg)
        self.assertTrue(hasattr(cfg, cfg_key))
        self.assertEqual(cfg.DiT_XL_config["depth"], 28)
        self.assertEqual(cfg.DiT_XL_config["hidden_size"], 1152)
        self.assertIn(xl_cfg["model_name"], train.CLEAN_ROUTE_MODELS)
        self.assertIn(xl_cfg["model_name"], train.CORR_ROUTER_MODELS)
        self.assertIn(xl_cfg["model_name"], train.CORR_REFERENCE_MODELS)

    def test_output_guard_and_wrapper_chain_are_consistent(self):
        cfg_rel = f"configs/004_ProMoE_{XL_STEM}.yaml"
        proc = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts/check_output_dir.py"), "--config", cfg_rel],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("RESULT        : OK", proc.stdout)

        helper = ROOT / "scripts/corr_router/_L_corr_router_train_sample_eval.sh"
        helper_txt = helper.read_text()
        self.assertNotIn("promoe_300k_fid_gate", helper_txt)
        self.assertIn("step_already_evaluated 300000", helper_txt)
        subprocess.run(["bash", "-n", str(helper)], check=True)

        wrapper = DATE_DIR / f"{XL_STEM}.sh"
        desc = DATE_DIR / f"{XL_STEM}-describe.txt"
        cmd_md = DATE_DIR / "commands.md"
        self.assertTrue(wrapper.is_file() and os.access(wrapper, os.X_OK))
        self.assertTrue(desc.is_file())
        self.assertTrue(cmd_md.is_file())
        subprocess.run(["bash", "-n", str(wrapper)], check=True)

        w_txt = wrapper.read_text()
        self.assertIn("# Date group: 2026_12_16   GPUs needed: 8", w_txt)
        self.assertRegex(w_txt, r"(?m)^\s*promoe_claim_gpus 8\s*$")
        self.assertNotIn("$(promoe_claim_gpus", w_txt)
        self.assertIn("PROMOE_GPU_IDS_OVERRIDE", w_txt)

        m_exec = re.search(r'exec bash "\$\{REPO_ROOT\}/([^"]+)"', w_txt)
        self.assertIsNotNone(m_exec)
        sem = ROOT / m_exec.group(1)
        self.assertTrue(sem.is_file() and os.access(sem, os.X_OK))
        subprocess.run(["bash", "-n", str(sem)], check=True)
        sem_txt = sem.read_text()
        self.assertIn('source "${SCRIPT_DIR}/_L_corr_router_train_sample_eval.sh"', sem_txt)
        self.assertNotIn("promoe_300k_fid_gate", sem_txt)

        m_cfg = re.search(r'^CONFIG="([^"]+)"', sem_txt, flags=re.M)
        self.assertIsNotNone(m_cfg)
        self.assertEqual(m_cfg.group(1), cfg_rel)

        expected_out = f"outputs/ProMoE_TC_XL_clean_route_corr_router/004_ProMoE_{XL_STEM}/"
        cmd_txt = cmd_md.read_text()
        self.assertNotIn("`", cmd_txt)
        lines = [ln for ln in cmd_txt.splitlines() if ln.strip()]
        self.assertEqual(lines[0], "| 实验描述 | git分支 | 启动命令 | 输出位置 |")
        rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[2:]]
        launch_cmd = f"bash scripts/_run_times/2026_12_16/{XL_STEM}.sh"
        matching = [r for r in rows if r[2] == launch_cmd]
        self.assertEqual(len(matching), 1)
        self.assertEqual(matching[0][1], "repa")
        self.assertEqual(matching[0][3], expected_out)

        desc_txt = desc.read_text()
        self.assertIn(f"实验 / Experiment: {XL_STEM}", desc_txt)
        self.assertIn(f"config: {cfg_rel}", desc_txt)
        self.assertIn(expected_out, desc_txt)

    def test_xl_14_moe_block_model_trains_with_uncorrected_ref_and_logs_all_14_blocks(self):
        merged = copy.deepcopy(cfg)
        deep_update(merged, _load_yaml(XL_STEM))
        cls, key = train.model_dict[merged.model_name]
        kwargs = dict(merged[key], **TINY_XL_KWARGS)
        kwargs["MoE_config"].moe_intermediate_size = 32
        kwargs["MoE_config"].shared_expert_intermediate_size = 32
        model = h.perturb_correctors(h.perturb(cls(**kwargs)))
        self.assertEqual(len(model.moe_blocks()), 14)
        self.assertEqual(detect_teacher_kind(model), "clean")

        timer = StepForwardTimer(
            device=torch.device("cpu"),
            teacher_kind=detect_teacher_kind(model),
            enabled=True,
        )
        timer.begin_step(active=True)
        timer.begin_microbatch_compute()
        with record_runs(model) as calls, timer.instrument_model(model):
            out, grads = h.train_step(model, "clean_corr", autocast=True)
        metrics = timer.finish_step(grad_mix=1)

        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertEqual(set(grads), {n for n, p in model.named_parameters() if p.requires_grad})
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads.values()))
        self.assertEqual([c["grad"] for c in calls], [False, False, True])
        # S1 (ref_prev) and S2+S3 (null-ref + clean teacher) run with corrector OFF; student runs ON.
        self.assertIsNone(calls[0]["reference"])
        self.assertIsNone(calls[1]["reference"])
        self.assertIsNotNone(calls[2]["reference"])
        observed = tuple(k for k in STEP_TIMING_FWD_KEYS if metrics[f"count_{k}"] > 0)
        self.assertEqual(observed, ("ref_prev", "ref_teacher", "student"))

        corr_stats = train._collect_corr_router_stats(model)
        clean_stats = train._collect_clean_route_stats(model)
        self.assertTrue(all(bool(torch.isfinite(v)) for v in corr_stats.values()))
        self.assertTrue(all(bool(torch.isfinite(v)) for v in clean_stats.values()))
        # All 14 XL MoE blocks (b0..b13) have populated routing stats.
        for b in range(14):
            self.assertGreater(float(clean_stats[f"clean_route_student_max_share_b{b}"]), 0.0)
            self.assertIn(f"clean_route_kl_b{b}", clean_stats)
            self.assertIn(f"corr_router_gate_neg_frac_b{b}", corr_stats)


if __name__ == "__main__":
    unittest.main()
