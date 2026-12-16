"""CPU checks for the 2026-12-16 8-GPU XL unified null-class rollback/jump experiments."""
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
from models.models_ProMoE_TC_corr_router import UNCOND_LABEL
import sample
from test import test_models_ProMoE_TC_corr_router as h
from test.test_clean_route_mechanisms import record_runs
import train
from utils import deep_update


ROOT = Path(__file__).resolve().parents[1]
DATE_DIR = ROOT / "scripts/_run_times/2026_12_16"
REQUIRED_LATENT_PATH = "/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz"

# In launch priority order: (XL stem, L counterpart stem, teacher_input, expected StepForwardTimer keys).
XL_ARMS = (
    (
        "XL_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null",
        "L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null",
        "clean",
        ("ref_prev", "ref_teacher", "student"),
    ),
    (
        "XL_estimated_null_route_student_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null",
        "L_estimated_null_route_student_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null",
        "estimated_null",
        ("ref_prev", "ref_est", "teacher", "student"),
    ),
)

TINY_XL_KWARGS = dict(
    h.MODEL_KWARGS,
    hidden_size=16,
    depth=28,  # real XL depth (14 interleaved MoE blocks)
    num_heads=2,
)


def _load_yaml(stem: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / f"004_ProMoE_{stem}.yaml").read_text())


class XLScaleCleanRouteConfigAndWrapperTests(unittest.TestCase):
    def test_xl_configs_are_isomorphic_to_l_and_valid_for_8_gpus(self):
        for xl_stem, l_stem, teacher_input, _ in XL_ARMS:
            with self.subTest(stem=xl_stem):
                xl_cfg = _load_yaml(xl_stem)
                l_cfg = _load_yaml(l_stem)

                self.assertEqual(xl_cfg["model_name"], "ProMoE_TC_XL_clean_route_corr_router")
                self.assertEqual(xl_cfg["gpu_ids"], [0, 1, 2, 3, 4, 5, 6, 7])
                self.assertEqual(xl_cfg["total_train_batch_size"] % len(xl_cfg["gpu_ids"]), 0)
                self.assertEqual(xl_cfg["img_num_workers"], 8)
                self.assertEqual(xl_cfg["latent_data_path"], REQUIRED_LATENT_PATH)
                self.assertTrue(xl_cfg["use_encoded_latents"])
                self.assertEqual(xl_cfg["corr_reference_velocity"], "cfg")
                self.assertEqual(xl_cfg["DiT_XL_config"]["clean_route_config"]["teacher_input"], teacher_input)
                self.assertIs(xl_cfg["DiT_XL_config"]["corr_router_config"]["previous_state_null_class"], True)
                self.assertEqual(xl_cfg["DiT_XL_config"]["corr_router_config"]["no_reference_prob"], 1.0)
                self.assertIs(xl_cfg["DiT_XL_config"]["corr_router_config"]["reference_velocity_use_corrector"], False)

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
        helper = ROOT / "scripts/corr_router/_L_corr_router_train_sample_eval.sh"
        helper_txt = helper.read_text()
        self.assertNotIn("promoe_300k_fid_gate", helper_txt)
        self.assertIn("step_already_evaluated 300000", helper_txt)
        subprocess.run(["bash", "-n", str(helper)], check=True)

        cmd_md = DATE_DIR / "commands.md"
        self.assertTrue(cmd_md.is_file())
        cmd_txt = cmd_md.read_text()
        self.assertNotIn("`", cmd_txt)
        lines = [ln for ln in cmd_txt.splitlines() if ln.strip()]
        self.assertEqual(lines[0], "| 实验描述 | git分支 | 启动命令 | 输出位置 |")
        rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[2:]]

        # Both 8-GPU XL arms sit immediately ahead of the 2026-12-09 _v2 resumes (rows 7-8, 0-based 6-7).
        for idx, (xl_stem, _, teacher_input, _) in enumerate(XL_ARMS):
            row_idx = 6 + idx
            with self.subTest(stem=xl_stem):
                cfg_rel = f"configs/004_ProMoE_{xl_stem}.yaml"
                proc = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "scripts/check_output_dir.py"), "--config", cfg_rel],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn("RESULT        : OK", proc.stdout)

                wrapper = DATE_DIR / f"{xl_stem}.sh"
                desc = DATE_DIR / f"{xl_stem}-describe.txt"
                self.assertTrue(wrapper.is_file() and os.access(wrapper, os.X_OK))
                self.assertTrue(desc.is_file())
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

                expected_out = f"outputs/ProMoE_TC_XL_clean_route_corr_router/004_ProMoE_{xl_stem}/"
                launch_cmd = f"bash scripts/_run_times/2026_12_16/{xl_stem}.sh"
                self.assertEqual(rows[row_idx][1:], ["repa", launch_cmd, expected_out])
                self.assertIn("8 卡", rows[row_idx][0])

                desc_txt = desc.read_text()
                self.assertIn(f"实验 / Experiment: {xl_stem}", desc_txt)
                self.assertIn(f"config: {cfg_rel}", desc_txt)
                self.assertIn(f"teacher_input: {teacher_input}", desc_txt)
                self.assertIn("previous_state_null_class: true", desc_txt)
                self.assertIn(expected_out, desc_txt)

    def test_xl_14_moe_block_models_train_with_null_aux_and_log_all_14_blocks(self):
        _, _, z, _, _ = h.batch(sigma_value=0.5)
        routed = h.LABELS != UNCOND_LABEL
        cond_labels = h.LABELS[routed]
        null_labels = torch.full_like(cond_labels, UNCOND_LABEL)
        n = len(cond_labels)

        for xl_stem, _, teacher_input, expected_fwd_keys in XL_ARMS:
            with self.subTest(stem=xl_stem):
                merged = copy.deepcopy(cfg)
                deep_update(merged, _load_yaml(xl_stem))
                cls, key = train.model_dict[merged.model_name]
                kwargs = dict(merged[key], **TINY_XL_KWARGS)
                kwargs["MoE_config"].moe_intermediate_size = 32
                kwargs["MoE_config"].shared_expert_intermediate_size = 32
                model = h.perturb_correctors(h.perturb(cls(**kwargs)))
                model.y_embedder.dropout_prob = 0.0
                self.assertEqual(len(model.moe_blocks()), 14)
                self.assertEqual(detect_teacher_kind(model), teacher_input)
                self.assertIs(model.previous_state_null_class, True)
                self.assertFalse(model.reference_velocity_use_corrector)

                timer = StepForwardTimer(
                    device=torch.device("cpu"),
                    teacher_kind=detect_teacher_kind(model),
                    enabled=True,
                )
                timer.begin_step(active=True)
                timer.begin_microbatch_compute()
                with record_runs(model) as calls, timer.instrument_model(model):
                    out, grads = h.train_step(model, "clean_corr", sigma_value=0.5, autocast=True)
                metrics = timer.finish_step(grad_mix=1)

                self.assertTrue(bool(torch.isfinite(out).all()))
                self.assertEqual(set(grads), {name for name, p in model.named_parameters() if p.requires_grad})
                self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads.values()))

                is_clean = teacher_input == "clean"
                self.assertEqual([c["grad"] for c in calls], [False] * (2 if is_clean else 3) + [True])
                for aux in calls[:-1]:
                    self.assertIsNone(aux["reference"])
                self.assertIsNotNone(calls[-1]["reference"])

                # Both S1 rollback and S2 jump use null-class velocities; teacher uses real labels at t=0.
                self.assertTrue(torch.equal(calls[0]["labels"], null_labels))
                expected_s2 = torch.cat((null_labels, cond_labels)) if is_clean else null_labels
                self.assertTrue(torch.equal(calls[1]["labels"], expected_s2))
                teacher_run = calls[-2]
                self.assertTrue(torch.equal(teacher_run["labels"][-n:], cond_labels))
                self.assertTrue((teacher_run["t"][-n:] == 0).all())
                if is_clean:
                    torch.testing.assert_close(teacher_run["x"][-n:], z[routed], rtol=0, atol=0)
                else:
                    x0_ref = calls[-1]["reference"][0]
                    torch.testing.assert_close(teacher_run["x"][-n:], x0_ref[routed], rtol=0, atol=0)

                observed = tuple(k for k in STEP_TIMING_FWD_KEYS if metrics[f"count_{k}"] > 0)
                self.assertEqual(observed, expected_fwd_keys)

                corr_stats = train._collect_corr_router_stats(model)
                clean_stats = train._collect_clean_route_stats(model)
                self.assertTrue(all(bool(torch.isfinite(v)) for v in corr_stats.values()))
                self.assertTrue(all(bool(torch.isfinite(v)) for v in clean_stats.values()))
                for b in range(14):
                    self.assertGreater(float(clean_stats[f"clean_route_student_max_share_b{b}"]), 0.0)
                    self.assertIn(f"clean_route_kl_b{b}", clean_stats)
                    self.assertIn(f"corr_router_gate_neg_frac_b{b}", corr_stats)


if __name__ == "__main__":
    unittest.main()
