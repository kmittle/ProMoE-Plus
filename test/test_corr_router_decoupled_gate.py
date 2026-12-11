"""CPU unit tests for decoupled routing/FFN-gate heads and non-centered tanh ablations."""

import copy
import math
from pathlib import Path
import unittest
from unittest import mock

from easydict import EasyDict
import torch
import yaml

from models import models_ProMoE_TC_clean_route_corr_router as clean_corr
from models import models_ProMoE_TC_corr_router as corr_router
from test import test_models_ProMoE_TC_corr_router as h


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"
RUN_DIR = REPO_ROOT / "scripts" / "_run_times" / "2026_12_11"

REF_VEL_NO_CORR_YAML = CONFIGS / "004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr.yaml"
LOG_GAP_YAML = CONFIGS / "004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_log_gap.yaml"

DECOUPLED_YAML = CONFIGS / "004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr_decoupled_gate_tanh2.yaml"
TANH1_YAML = CONFIGS / "004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr_delta_tanh1.yaml"
TANH2_YAML = CONFIGS / "004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr_delta_tanh2.yaml"
REF_LOG_GAP_YAML = CONFIGS / "004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr_log_gap.yaml"
REF_DWCONV3_YAML = CONFIGS / "004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr_ref_dwconv3.yaml"
TOKEN_INPUT_YAML = CONFIGS / "004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr_token_input.yaml"


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _perturb_both_heads(model, route_scale=0.35, gate_scale=0.45):
    """Give both corrector heads non-zero deterministic weights so routing & gating diverge from 0."""
    with torch.no_grad():
        for idx, block in enumerate(model.moe_blocks()):
            gen = torch.Generator().manual_seed(9100 + idx)
            block.corrector.out.weight.copy_(
                torch.randn(block.corrector.out.weight.shape, generator=gen) * route_scale
            )
            block.corrector.out.bias.copy_(
                torch.randn(block.corrector.out.bias.shape, generator=gen) * (0.5 * route_scale)
            )
            if block.corrector.gate_out is not None:
                block.corrector.gate_out.weight.copy_(
                    torch.randn(block.corrector.gate_out.weight.shape, generator=gen) * gate_scale
                )
                block.corrector.gate_out.bias.copy_(
                    torch.randn(block.corrector.gate_out.bias.shape, generator=gen) * (0.5 * gate_scale)
                )
    return model


class ConfigAndScaffoldingTests(unittest.TestCase):
    def test_parse_corr_router_config_validates_decoupled_gate_and_bound(self):
        defaults = corr_router.parse_corr_router_config(h.corr_config())
        self.assertEqual(defaults["gate_score_source"], "corrected")
        self.assertIsNone(defaults["gate_delta_bound"])

        parsed = corr_router.parse_corr_router_config(
            h.corr_config(gate_score_source="decoupled", gate_delta_bound=2)
        )
        self.assertEqual(parsed["gate_score_source"], "decoupled")
        self.assertEqual(parsed["gate_delta_bound"], 2.0)
        self.assertIsInstance(parsed["gate_delta_bound"], float)

        parsed_unbounded = corr_router.parse_corr_router_config(
            h.corr_config(gate_score_source="decoupled")
        )
        self.assertIsNone(parsed_unbounded["gate_delta_bound"])

        for invalid in (0, 0.0, -1.5, False, True, "2.0", float("nan"), float("inf"), 10**400):
            with self.subTest(invalid_gate_delta_bound=invalid):
                with self.assertRaisesRegex(ValueError, "gate_delta_bound"):
                    corr_router.parse_corr_router_config(
                        h.corr_config(gate_score_source="decoupled", gate_delta_bound=invalid)
                    )

        for source in ("corrected", "base"):
            with self.subTest(disallowed_source=source):
                with self.assertRaisesRegex(ValueError, "gate_delta_bound"):
                    corr_router.parse_corr_router_config(
                        h.corr_config(gate_score_source=source, gate_delta_bound=2.0)
                    )

        # Standalone corr_router (without clean-route KL) must reject decoupled gates.
        with self.assertRaisesRegex(ValueError, "gate_score_source"):
            h.build_corr(gate_score_source="decoupled", gate_delta_bound=2.0)

        # Direct RoutingCorrector guardrails.
        with self.assertRaisesRegex(ValueError, "gate_delta_bound"):
            corr_router.RoutingCorrector(8, 4, 6, use_gate_head=False, gate_delta_bound=2.0)
        plain_corr = corr_router.RoutingCorrector(8, 4, 6, use_gate_head=False)
        with self.assertRaisesRegex(ValueError, "return_gate"):
            plain_corr(torch.zeros(2, 8), torch.zeros(2, 4), torch.zeros(2, 6), return_gate=True)

    def test_six_2026_12_11_yamls_have_strict_single_factor_differences_and_wrappers(self):
        anchor = _load_yaml(REF_VEL_NO_CORR_YAML)
        log_gap_control = _load_yaml(LOG_GAP_YAML)
        expected_variants = (
            ("decoupled_gate_tanh2", DECOUPLED_YAML, {"gate_score_source": "decoupled", "gate_delta_bound": 2.0}),
            ("delta_tanh1", TANH1_YAML, {"delta_bound": 1.0, "delta_zero_mean": False}),
            ("delta_tanh2", TANH2_YAML, {"delta_bound": 2.0, "delta_zero_mean": False}),
            ("log_gap", REF_LOG_GAP_YAML, {"reference_time_mode": "log_gap"}),
            ("ref_dwconv3", REF_DWCONV3_YAML, {"use_reference_dwconv": True}),
            ("token_input", TOKEN_INPUT_YAML, {"use_token_input": True}),
        )

        # Each of the 6 YAMLs must differ from ref_vel_no_corr ONLY in its intended single-factor override.
        for suf, ypath, overrides in expected_variants:
            with self.subTest(yaml_variant=suf):
                actual = _load_yaml(ypath)
                expected = copy.deepcopy(anchor)
                expected["DiT_B_config"]["corr_router_config"].update(overrides)
                self.assertEqual(actual, expected)
                # Ensure the real YAML clean_route_config + corr_router_config instantiate DiT cleanly.
                tiny = clean_corr.DiT(
                    input_size=4,
                    patch_size=2,
                    in_channels=4,
                    hidden_size=8,
                    depth=2,
                    num_heads=2,
                    mlp_ratio=2.0,
                    num_classes=1000,
                    MoE_config=EasyDict(
                        dict(
                            actual["DiT_B_config"]["MoE_config"],
                            num_routed_experts=4,
                            moe_intermediate_size=8,
                            shared_expert_intermediate_size=8,
                        )
                    ),
                    clean_route_config=actual["DiT_B_config"]["clean_route_config"],
                    corr_router_config=actual["DiT_B_config"]["corr_router_config"],
                )
                self.assertFalse(tiny.reference_velocity_use_corrector)

        # Cross-check: ref_vel_no_corr_log_gap vs log_gap differs ONLY in reference_velocity_use_corrector=False.
        expected_from_log_gap = copy.deepcopy(log_gap_control)
        expected_from_log_gap["DiT_B_config"]["corr_router_config"]["reference_velocity_use_corrector"] = False
        self.assertEqual(_load_yaml(REF_LOG_GAP_YAML), expected_from_log_gap)

        # Verify wrappers, commands.md (prioritized launch order, exact per-row pairing), semantic scripts, and descriptions.
        commands_lines = [
            line.strip()
            for line in (RUN_DIR / "commands.md").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(commands_lines[0], "| 实验描述 | git分支 | 启动命令 | 输出位置 |")
        self.assertEqual(commands_lines[1], "|---|---|---|---|")
        data_rows = []
        for row in commands_lines[2:]:
            cells = [cell.strip() for cell in row.strip("|").split("|")]
            self.assertEqual(len(cells), 4, row)
            data_rows.append(cells)
        expected_suffixes = tuple(suf for suf, _, _ in expected_variants)
        prefix = "B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr"
        new_ablation_stems = [f"{prefix}_{suf}" for suf in expected_suffixes]
        moved_resume_stems = [
            "B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p1_resume",
            "B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p25_resume",
            "B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p35_resume",
            "B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p75_resume",
        ]
        expected_priority_stems = [
            f"{prefix}_log_gap",
            f"{prefix}_decoupled_gate_tanh2",
            "B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p75_resume",
            f"{prefix}_token_input",
            f"{prefix}_ref_dwconv3",
            f"{prefix}_delta_tanh2",
            f"{prefix}_delta_tanh1",
            "B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p1_resume",
            "B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p25_resume",
            "B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p35_resume",
        ]
        all_expected_stems = sorted(new_ablation_stems + moved_resume_stems)
        self.assertEqual(sorted(expected_priority_stems), all_expected_stems)
        self.assertEqual(len(data_rows), len(all_expected_stems))
        launch_cmds = [cells[2] for cells in data_rows]
        self.assertEqual(
            launch_cmds,
            [f"bash scripts/_run_times/2026_12_11/{stem}.sh" for stem in expected_priority_stems],
            "commands.md rows must match the prioritized launch order",
        )

        actual_wrappers = sorted(p.name for p in RUN_DIR.glob("*.sh"))
        self.assertEqual(actual_wrappers, [f"{stem}.sh" for stem in all_expected_stems])
        actual_descs = sorted(p.name for p in RUN_DIR.glob("*-describe.txt"))
        self.assertEqual(actual_descs, [f"{stem}-describe.txt" for stem in all_expected_stems])

        row_by_cmd = {cells[2]: cells for cells in data_rows}
        for stem in all_expected_stems:
            cmd = f"bash scripts/_run_times/2026_12_11/{stem}.sh"
            self.assertIn(cmd, row_by_cmd)
            cells = row_by_cmd[cmd]
            base_stem = stem[:-len("_resume")] if stem.endswith("_resume") else stem
            wrapper = RUN_DIR / f"{stem}.sh"
            desc = RUN_DIR / f"{stem}-describe.txt"
            semantic = REPO_ROOT / "scripts" / "corr_router" / f"run_{base_stem}_train_sample_eval.sh"
            self.assertTrue(wrapper.is_file(), wrapper)
            self.assertTrue(desc.is_file(), desc)
            self.assertTrue(semantic.is_file(), semantic)
            self.assertEqual(cells[1], "repa")
            self.assertEqual(cells[3], f"outputs/ProMoE_TC_B_clean_route_corr_router/004_ProMoE_{base_stem}/")
            wrapper_text = wrapper.read_text(encoding="utf-8")
            self.assertIn("promoe_claim_gpus 4", wrapper_text)
            self.assertIn("# Date group: 2026_12_11", wrapper_text)
            self.assertIn(f'exec bash "${{REPO_ROOT}}/scripts/corr_router/run_{base_stem}_train_sample_eval.sh"', wrapper_text)
            if stem.endswith("_resume"):
                self.assertIn("export PROMOE_RESUME=1", wrapper_text)
            semantic_text = semantic.read_text(encoding="utf-8")
            self.assertIn(f'CONFIG="configs/004_ProMoE_{base_stem}.yaml"', semantic_text)
            self.assertIn(f'LOG="${{REPO_ROOT}}/logs/log_{base_stem}_train_sample_eval.log"', semantic_text)
            desc_text = desc.read_text(encoding="utf-8")
            self.assertIn(f"实验 / Experiment: {stem}", desc_text)
            self.assertIn(f"config: configs/004_ProMoE_{base_stem}.yaml", desc_text)

    def test_all_six_2026_12_11_variants_run_train_and_sample_with_ref_vel_no_corr(self):
        x, timestep, z, noise, sigma = h.batch()
        ref_x0 = torch.randn(x.shape, generator=torch.Generator().manual_seed(9299), dtype=x.dtype)
        ref_sigma = (sigma + 0.05).clamp(max=1.0)
        variant_yamls = (
            ("decoupled_gate_tanh2", DECOUPLED_YAML),
            ("delta_tanh1", TANH1_YAML),
            ("delta_tanh2", TANH2_YAML),
            ("log_gap", REF_LOG_GAP_YAML),
            ("ref_dwconv3", REF_DWCONV3_YAML),
            ("token_input", TOKEN_INPUT_YAML),
        )
        for idx, (name, ypath) in enumerate(variant_yamls):
            with self.subTest(variant=name):
                yaml_cfg = _load_yaml(ypath)["DiT_B_config"]
                corr_cfg = copy.deepcopy(yaml_cfg["corr_router_config"])
                corr_cfg["hidden_dim"] = 16
                clean_cfg = copy.deepcopy(yaml_cfg["clean_route_config"])
                moe_cfg = EasyDict(
                    dict(
                        yaml_cfg["MoE_config"],
                        num_routed_experts=4,
                        moe_intermediate_size=32,
                        shared_expert_intermediate_size=32,
                    )
                )
                torch.manual_seed(9300 + idx)
                model = _perturb_both_heads(
                    h.perturb(
                        clean_corr.DiT(
                            **h.MODEL_KWARGS,
                            MoE_config=moe_cfg,
                            clean_route_config=clean_cfg,
                            corr_router_config=corr_cfg,
                        )
                    )
                ).train()
                # Perturb optional dwconv too so eval reference sensitivity tests its active path.
                if model.corr_ref_dwconv is not None:
                    with torch.no_grad():
                        gen_dw = torch.Generator().manual_seed(9200)
                        model.corr_ref_dwconv.weight.copy_(
                            torch.randn(model.corr_ref_dwconv.weight.shape, generator=gen_dw) * 0.25
                        )

                # Spy on _run to verify exact 4-pass semantics:
                # 2 base ref-vel passes (phase=None), 1 base teacher at t=0 (phase='teacher'), 1 corrected student (phase='student').
                pass_records = []
                orig_run = model._run

                def _spy_run(*args, **kwargs):
                    ts_arg = kwargs.get("timestep") if "timestep" in kwargs else args[1]
                    ref_arg = kwargs.get("reference") if "reference" in kwargs else (args[4] if len(args) >= 5 else None)
                    phase = getattr(model.moe_blocks()[0], "_phase", None)
                    pass_records.append((phase, bool(torch.all(ts_arg == 0)), ref_arg is not None))
                    return orig_run(*args, **kwargs)

                with mock.patch.object(model, "_run", side_effect=_spy_run):
                    torch.manual_seed(h.DROPOUT_SEED)
                    out = model(
                        x, timestep, h.LABELS.clone(),
                        clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                        corr_router_sigma=sigma,
                        corr_router_generator=torch.Generator().manual_seed(h.GENERATOR_SEED),
                    )
                self.assertEqual(
                    pass_records,
                    [
                        (None, False, False),
                        (None, False, False),
                        ("teacher", True, False),
                        ("student", False, True),
                    ],
                    f"{name}: unexpected 4-pass trace {pass_records}",
                )
                self.assertTrue(bool(torch.isfinite(out).all()))
                out.pow(2).mean().backward()
                missing_grads = [pname for pname, param in model.named_parameters() if param.requires_grad and param.grad is None]
                self.assertEqual(missing_grads, [], f"{name}: missing grads on {missing_grads}")
                for pname, param in model.named_parameters():
                    if param.requires_grad:
                        self.assertTrue(bool(torch.isfinite(param.grad).all()), f"non-finite grad on {pname}")
                        if "corrector" in pname or "corr_ref_dwconv" in pname:
                            self.assertGreater(
                                param.grad.abs().max().item(), 0.0,
                                f"{name}: zero grad on active corrector parameter {pname}",
                            )

                model.eval()
                alt_sigma = (ref_sigma + 0.15).clamp(max=1.0)
                with torch.no_grad():
                    sample_out = model(
                        x, timestep, h.LABELS.clone(),
                        corr_reference_x0=ref_x0, corr_reference_sigma=ref_sigma,
                    )
                    sample_out_zero_x0 = model(
                        x, timestep, h.LABELS.clone(),
                        corr_reference_x0=torch.zeros_like(ref_x0), corr_reference_sigma=ref_sigma,
                    )
                    sample_out_alt_sigma = model(
                        x, timestep, h.LABELS.clone(),
                        corr_reference_x0=ref_x0, corr_reference_sigma=alt_sigma,
                    )
                self.assertTrue(bool(torch.isfinite(sample_out).all()))
                self.assertFalse(
                    torch.allclose(sample_out, sample_out_zero_x0),
                    f"{name}: eval output ignored corr_reference_x0",
                )
                self.assertFalse(
                    torch.allclose(sample_out, sample_out_alt_sigma),
                    f"{name}: eval output ignored corr_reference_sigma",
                )


class NonCenteredTanhAndDecoupledGateBehaviorTests(unittest.TestCase):
    def test_delta_bound_without_zero_mean_preserves_nonzero_mean_and_respects_bound(self):
        for bound in (1.0, 2.0):
            with self.subTest(bound=bound):
                corrector = corr_router.RoutingCorrector(
                    8, 4, 6, delta_bound=bound, delta_zero_mean=False
                )
                with torch.no_grad():
                    corrector.out.weight.zero_()
                    corrector.out.bias.fill_(3.0)
                delta = corrector(torch.randn(5, 8), torch.randn(5, 4), torch.randn(5, 6))
                expected = bound * math.tanh(3.0 / bound)
                self.assertTrue(torch.allclose(delta, torch.full_like(delta, expected), atol=1e-6))
                self.assertGreater(delta.mean().item(), 0.7 * bound)
                self.assertLessEqual(delta.abs().max().item(), bound)

    def test_fresh_decoupled_model_matches_conference_and_corrected_at_step_0(self):
        x, timestep, z, noise, sigma = h.batch()
        m_corr = h.perturb(
            h.build_clean_corr(
                align_lam=0.0,
                align_detach_base=True,
                teacher_input="estimated",
                corr_overrides={"no_reference_prob": 0.25, "reference_dropout_mode": "null_class"},
            )
        ).train()
        m_dec = h.perturb(
            h.build_clean_corr(
                align_lam=0.0,
                align_detach_base=True,
                teacher_input="estimated",
                corr_overrides={
                    "no_reference_prob": 0.25,
                    "reference_dropout_mode": "null_class",
                    "gate_score_source": "decoupled",
                    "gate_delta_bound": 2.0,
                },
            )
        ).train()
        # Shared weights and input projections must initialize bit-identically.
        for name, p_c in m_corr.named_parameters():
            self.assertTrue(torch.equal(p_c, dict(m_dec.named_parameters())[name]), f"init mismatch: {name}")
        for block in m_dec.moe_blocks():
            self.assertIsNotNone(block.corrector.gate_out)
            self.assertEqual(block.corrector.gate_out.weight.abs().max().item(), 0.0)
            self.assertEqual(block.corrector.gate_out.bias.abs().max().item(), 0.0)

        torch.manual_seed(h.DROPOUT_SEED)
        out_c = m_corr(
            x, timestep, h.LABELS.clone(),
            clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
            corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(h.GENERATOR_SEED),
        )
        torch.manual_seed(h.DROPOUT_SEED)
        out_d = m_dec(
            x, timestep, h.LABELS.clone(),
            clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
            corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(h.GENERATOR_SEED),
        )
        self.assertTrue(torch.equal(out_c, out_d))

    def test_decoupled_route_and_gate_heads_follow_exact_math_and_record_actual_gate(self):
        model = _perturb_both_heads(
            h.perturb(
                h.build_clean_corr(
                    align_lam=5e-4,
                    align_detach_base=True,
                    teacher_input="estimated",
                    corr_overrides={
                        "no_reference_prob": 0.25,
                        "reference_dropout_mode": "null_class",
                        "gate_score_source": "decoupled",
                        "gate_delta_bound": 2.0,
                    },
                )
            )
        ).eval()
        # Push gate_out bias very large so tanh saturation is actively tested, and route_out bias
        # non-zero so unbounded non-centered route_delta is actively verified.
        with torch.no_grad():
            for block in model.moe_blocks():
                block.corrector.out.bias.fill_(3.5)
                block.corrector.gate_out.bias.fill_(10.0)

        x, timestep, _, _, sigma = h.batch()
        ref_x0 = torch.randn_like(x)
        ref_sigma = (sigma + 0.05).clamp(max=1.0)

        block = model.moe_blocks()[0]
        captured = {}
        orig_compute = block.compute_router

        def _spy_compute(hidden_states, labels, ts=None):
            rw, ei, extra = orig_compute(hidden_states, labels, ts)
            captured["hidden"] = hidden_states.detach().clone()
            captured["labels"] = labels.detach().clone()
            captured["rw"] = rw.detach().clone()
            captured["ei"] = ei.detach().clone()
            captured["route_delta"] = block._corr_delta.detach().clone()
            captured["context"] = block._corr_context
            return rw, ei, extra

        with torch.no_grad(), mock.patch.object(block, "compute_router", side_effect=_spy_compute):
            out1 = model(x, timestep, h.LABELS.clone(), corr_reference_x0=ref_x0, corr_reference_sigma=ref_sigma)

        # Verify exact route_delta is unbounded (> 2.0) while gate_delta is bounded (< 2.0).
        self.assertGreater(captured["route_delta"].abs().max().item(), 2.5)
        cond_mask = captured["labels"] != corr_router.UNCOND_LABEL
        cond_idx = cond_mask.nonzero(as_tuple=False).squeeze(1)
        seq_len = captured["hidden"].shape[1]
        cond_tokens = captured["hidden"][cond_idx].reshape(-1, block.hidden_size)
        cos_sim = torch.nn.functional.normalize(cond_tokens, p=2, dim=1) @ torch.nn.functional.normalize(
            block.cluster_centers, p=2, dim=1
        ).T
        with torch.no_grad():
            rd, gd = block._correction_for_images(
                cos_sim, cond_idx, seq_len, captured["context"], all_cond=False, return_gate=True
            )
        self.assertTrue(torch.equal(rd, captured["route_delta"]))
        self.assertLessEqual(gd.abs().max().item(), 2.0)
        self.assertGreater(gd.min().item(), 1.9)  # saturated near +2.0 from bias=10.0
        _, expected_idx = torch.topk(cos_sim + rd.to(cos_sim.dtype), k=block.top_k, dim=1)
        expected_gate = cos_sim.gather(1, expected_idx) + gd.to(cos_sim.dtype).gather(1, expected_idx)
        self.assertTrue(torch.equal(captured["ei"][cond_idx].reshape(-1, block.top_k), expected_idx))
        self.assertTrue(
            torch.equal(captured["rw"][cond_idx].reshape(-1, block.top_k), expected_gate.to(captured["rw"].dtype))
        )

        # Changing gate_out must change model output while leaving selected expert indices IDENTICAL.
        with torch.no_grad():
            for blk in model.moe_blocks():
                blk.corrector.gate_out.bias.fill_(-10.0)
        captured2 = {}

        def _spy_compute2(hidden_states, labels, ts=None):
            rw, ei, extra = orig_compute(hidden_states, labels, ts)
            captured2["ei"] = ei.detach().clone()
            return rw, ei, extra

        with torch.no_grad(), mock.patch.object(block, "compute_router", side_effect=_spy_compute2):
            out2 = model(x, timestep, h.LABELS.clone(), corr_reference_x0=ref_x0, corr_reference_sigma=ref_sigma)
        self.assertTrue(torch.equal(captured["ei"], captured2["ei"]))
        self.assertFalse(torch.equal(out1, out2))

        # Recorded training pass (positive route_out bias +3.5 vs negative saturated gate_out bias -10.0)
        # must record route_delta in delta_* stats and the actual negative decoupled gate in gate_* stats.
        _, _, z, noise, _ = h.batch()
        model.train()
        torch.manual_seed(h.DROPOUT_SEED)
        with torch.no_grad():
            model(
                x, timestep, h.LABELS.clone(),
                clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(h.GENERATOR_SEED),
                record_diagnostics=True,
            )
        row_idx = {name: i for i, name in enumerate(corr_router.CORR_BIN_ROWS)}
        bins = block.last_corr_bins
        extrema = block.last_corr_extrema
        self.assertIsNotNone(bins)
        self.assertIsNotNone(extrema)
        total_tok = bins[row_idx["tokens"]].sum().item()
        self.assertGreater(total_tok, 0.0)
        recorded_delta_mean = bins[row_idx["delta_mean"]].sum().item() / total_tok
        recorded_delta_abs = bins[row_idx["delta_abs"]].sum().item() / total_tok
        recorded_gate_mean = bins[row_idx["gate"]].sum().item() / total_tok
        recorded_gate_neg_frac = bins[row_idx["gate_negative"]].sum().item() / total_tok
        self.assertGreater(recorded_delta_mean, 2.5)
        self.assertGreater(recorded_delta_abs, 2.5)
        self.assertGreater(extrema[0].item(), 2.5)
        self.assertLess(recorded_gate_mean, -0.5)
        self.assertGreater(recorded_gate_neg_frac, 0.9)
        self.assertLess(extrema[1].item(), -0.5)
        self.assertLess(extrema[2].item(), 0.0)
        self.assertIsNotNone(block.last_gate_mean)
        self.assertAlmostEqual(block.last_gate_mean.item(), recorded_gate_mean, places=5)

    def test_strict_gradient_decoupling_between_fm_and_kl_heads_and_ddp_safety(self):
        x, timestep, z, noise, sigma = h.batch()

        def _make_model(align_lam, rc_lam=1):
            moe = h.moe_config()
            moe.routing_contrastive_lam = rc_lam
            torch.manual_seed(0)
            return _perturb_both_heads(
                h.perturb(
                    clean_corr.DiT(
                        MoE_config=moe,
                        clean_route_config=h.route_config(
                            align_lam=align_lam,
                            align_detach_base=True,
                            teacher_input="estimated",
                        ),
                        corr_router_config=h.corr_config(
                            no_reference_prob=0.25,
                            reference_dropout_mode="null_class",
                            gate_score_source="decoupled",
                            gate_delta_bound=2.0,
                        ),
                        **h.MODEL_KWARGS,
                    )
                )
            ).train()

        # 1. No-KL (align_lam = 0.0; pure FM when rc_lam = 0, FM + routing contrastive when rc_lam = 1):
        #    route head grad must exist (DDP-safe) and be identically 0; gate head grad must be non-zero.
        for rc_lam in (0, 1):
            with self.subTest(rc_lam=rc_lam):
                m_fm = _make_model(align_lam=0.0, rc_lam=rc_lam)
                torch.manual_seed(h.DROPOUT_SEED)
                out_fm = m_fm(
                    x, timestep, h.LABELS.clone(),
                    clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                    corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(h.GENERATOR_SEED),
                )
                out_fm.float().square().mean().backward()
                for blk in m_fm.moe_blocks():
                    self.assertIsNotNone(blk.corrector.out.weight.grad)
                    self.assertIsNotNone(blk.corrector.out.bias.grad)
                    self.assertEqual(blk.corrector.out.weight.grad.abs().max().item(), 0.0)
                    self.assertEqual(blk.corrector.out.bias.grad.abs().max().item(), 0.0)
                    self.assertGreater(blk.corrector.gate_out.weight.grad.abs().max().item(), 0.0)
                    self.assertGreater(blk.corrector.gate_out.bias.grad.abs().max().item(), 0.0)

                # 2. Pure KL-only (0 * FM loss, rc_lam = 0): gate head grad must be identically 0 on every block;
                #    route head grad must be non-zero.
                m_kl = _make_model(align_lam=5e-4, rc_lam=0)
                torch.manual_seed(h.DROPOUT_SEED)
                out_kl = m_kl(
                    x, timestep, h.LABELS.clone(),
                    clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                    corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(h.GENERATOR_SEED),
                )
                (0.0 * out_kl.float().sum()).backward()
                for blk in m_kl.moe_blocks():
                    self.assertIsNotNone(blk.corrector.gate_out.weight.grad)
                    self.assertIsNotNone(blk.corrector.gate_out.bias.grad)
                    self.assertEqual(blk.corrector.gate_out.weight.grad.abs().max().item(), 0.0)
                    self.assertEqual(blk.corrector.gate_out.bias.grad.abs().max().item(), 0.0)
                    self.assertGreater(blk.corrector.out.weight.grad.abs().max().item(), 0.0)
                    self.assertGreater(blk.corrector.out.bias.grad.abs().max().item(), 0.0)

                # 3. Joint FM (+ RC) + KL: route head grad matches KL-only bit-for-bit;
                #    gate head grad matches FM (+ RC)-only bit-for-bit (zero KL contamination).
                m_both = _make_model(align_lam=5e-4, rc_lam=rc_lam)
                torch.manual_seed(h.DROPOUT_SEED)
                out_both = m_both(
                    x, timestep, h.LABELS.clone(),
                    clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                    corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(h.GENERATOR_SEED),
                )
                out_both.float().square().mean().backward()
                for b_both, b_fm, b_kl in zip(m_both.moe_blocks(), m_fm.moe_blocks(), m_kl.moe_blocks()):
                    self.assertTrue(torch.equal(b_both.corrector.out.weight.grad, b_kl.corrector.out.weight.grad))
                    self.assertTrue(torch.equal(b_both.corrector.out.bias.grad, b_kl.corrector.out.bias.grad))
                    self.assertTrue(torch.equal(b_both.corrector.gate_out.weight.grad, b_fm.corrector.gate_out.weight.grad))
                    self.assertTrue(torch.equal(b_both.corrector.gate_out.bias.grad, b_fm.corrector.gate_out.bias.grad))

        # 4. All-unconditional batch keeps every parameter (including gate_out) in the autograd graph for DDP.
        m_uncond = _make_model(align_lam=5e-4, rc_lam=1)
        all_uncond = torch.full_like(h.LABELS, corr_router.UNCOND_LABEL)
        torch.manual_seed(h.DROPOUT_SEED)
        out_u = m_uncond(
            x, timestep, all_uncond,
            clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
            corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(h.GENERATOR_SEED),
        )
        out_u.float().square().mean().backward()
        for name, param in m_uncond.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"missing grad on all-uncond batch: {name}")

        # 5. Overflow-proof DDP zero-gradient edges (both forward AND backward):
        #    values are chosen so naive 0.0 * sum() overflows in forward AND (x * 0.0).sum()
        #    overflows in backward for BOTH FP16 and BF16 in conditional and all-uncond branches.
        overflow_cases = (
            (torch.float16, 2.0, 5.0, 1e4, 1e4),       # 16384*12*2=393216 > 65504; 16384*5=81920 > 65504
            (torch.bfloat16, 1e35, 3e34, 1e35, 3e34),  # 16384*12*1e35 > bf16 max; 16384*3e34 > bf16 max
        )
        for dtype, cond_val, cond_gval, uncond_val, uncond_gval in overflow_cases:
            with self.subTest(ddp_zero_edge_dtype=dtype):
                m_ovf = _make_model(align_lam=0.0, rc_lam=0)
                blk_ovf = m_ovf.moe_blocks()[0]
                big_tokens = 64 * 256
                big_delta = torch.full(
                    (big_tokens, blk_ovf.num_routed_experts), cond_val, dtype=dtype, requires_grad=True
                )
                big_gate = torch.zeros(
                    (big_tokens, blk_ovf.num_routed_experts), dtype=dtype, requires_grad=True
                )
                hs_big = torch.randn(64, 256, blk_ovf.hidden_size)
                lbl_big = torch.zeros(64, dtype=torch.long)
                blk_ovf.set_corr_context(
                    {
                        "reference_embed": torch.zeros(64, 256, blk_ovf.hidden_size),
                        "condition": torch.zeros(64, blk_ovf.hidden_size),
                        "reference_sigma_embed": torch.zeros(64, blk_ovf.hidden_size),
                        "sample_sigma": torch.full((64,), 0.5),
                        "has_reference": torch.ones(64, dtype=torch.bool),
                    },
                    record=False,
                )
                try:
                    with mock.patch.object(
                        blk_ovf, "_correction_for_images", return_value=(big_delta, big_gate)
                    ):
                        rw_ovf, _, _ = blk_ovf.compute_router(hs_big, lbl_big)
                finally:
                    blk_ovf.set_corr_context(None, record=False)
                self.assertTrue(bool(torch.isfinite(rw_ovf).all()))
                rw_ovf.backward(torch.full_like(rw_ovf, cond_gval))
                self.assertIsNotNone(big_delta.grad)
                self.assertTrue(bool(torch.isfinite(big_delta.grad).all()))
                self.assertEqual(big_delta.grad.abs().max().item(), 0.0)

                # All-unconditional branch with huge finite parameter values and huge upstream grads.
                m_ovf_u = _make_model(align_lam=0.0, rc_lam=0)
                blk_u = m_ovf_u.moe_blocks()[0].to(dtype=dtype)
                with torch.no_grad():
                    blk_u.cluster_centers.fill_(uncond_val)
                    for p in blk_u.corrector.parameters():
                        p.fill_(uncond_val)
                ref_huge = torch.full((64, 256, blk_u.hidden_size), uncond_val, dtype=dtype, requires_grad=True)
                blk_u.set_corr_context({"reference_embed": ref_huge}, record=False)
                try:
                    rw_u, _, _ = blk_u.compute_router(
                        torch.zeros(64, 256, blk_u.hidden_size, dtype=dtype),
                        torch.full((64,), corr_router.UNCOND_LABEL, dtype=torch.long),
                    )
                finally:
                    blk_u.set_corr_context(None, record=False)
                self.assertTrue(bool(torch.isfinite(rw_u).all()))
                rw_u.backward(torch.full_like(rw_u, uncond_gval))
                self.assertIsNotNone(ref_huge.grad)
                self.assertTrue(bool(torch.isfinite(ref_huge.grad).all()))
                self.assertEqual(ref_huge.grad.abs().max().item(), 0.0)
                self.assertIsNotNone(blk_u.cluster_centers.grad)
                self.assertTrue(bool(torch.isfinite(blk_u.cluster_centers.grad).all()))
                self.assertEqual(blk_u.cluster_centers.grad.abs().max().item(), 0.0)
                for p in blk_u.corrector.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(bool(torch.isfinite(p.grad).all()))
                    self.assertEqual(p.grad.abs().max().item(), 0.0)

        # Non-contiguous tensor input to _zero_grad_scalar must stay zero-copy (must not call reshape).
        nc_ref = torch.randn(6, 48, 16).transpose(1, 2).requires_grad_(True)
        self.assertFalse(nc_ref.is_contiguous())
        with mock.patch.object(torch.Tensor, "reshape", side_effect=AssertionError("must not copy via reshape")):
            z_nc = corr_router._zero_grad_scalar(nc_ref)
        self.assertEqual(z_nc.item(), 0.0)
        z_nc.backward()
        self.assertIsNotNone(nc_ref.grad)
        self.assertEqual(nc_ref.grad.abs().max().item(), 0.0)

    def test_decoupled_gate_fused_clean_teacher_bf16_topk2_and_extreme_bounds(self):
        x, timestep, z, noise, sigma = h.batch()

        # Fused clean-teacher (corrector_batch_limit != None) must run cleanly with finite outputs & grads.
        m_clean = _perturb_both_heads(
            h.perturb(
                h.build_clean_corr(
                    align_lam=5e-4,
                    align_detach_base=True,
                    teacher_input="clean",
                    corr_overrides={
                        "no_reference_prob": 0.25,
                        "reference_dropout_mode": "null_class",
                        "gate_score_source": "decoupled",
                        "gate_delta_bound": 2.0,
                    },
                )
            )
        ).train()
        m_clean_ref = copy.deepcopy(m_clean).train()

        # Run fused path (default clean teacher) and assert finite outputs & every parameter grad.
        torch.manual_seed(h.DROPOUT_SEED)
        out_fused = m_clean(
            x, timestep, h.LABELS.clone(),
            clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
            corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(h.GENERATOR_SEED),
        )
        self.assertTrue(bool(torch.isfinite(out_fused).all()))
        out_fused.float().square().mean().backward()
        for name, param in m_clean.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(bool(torch.isfinite(param.grad).all()), name)

        # Verify ALL three corrector_batch_limit branches in compute_router against separate prefix + suffix calls:
        #   (a) partial prefix (0 < prefix_token_count < cos_sim.shape[0])
        #   (b) zero prefix (prefix_token_count == 0: limit=0 and all-uncond prefix)
        #   (c) full prefix (prefix_token_count == cos_sim.shape[0]: limit=batch and all-uncond suffix)
        blk = m_clean_ref.moe_blocks()[0]
        hs = torch.randn(4, 16, blk.hidden_size)
        u = corr_router.UNCOND_LABEL
        cases = (
            ("partial_all_cond", torch.tensor([1, 2, 3, 4], dtype=torch.long), 2),
            ("zero_limit", torch.tensor([1, 2, 3, 4], dtype=torch.long), 0),
            ("zero_prefix_uncond", torch.tensor([u, u, 3, 4], dtype=torch.long), 2),
            ("full_limit", torch.tensor([1, 2, 3, 4], dtype=torch.long), 4),
            ("full_prefix_uncond_suffix", torch.tensor([1, 2, u, u], dtype=torch.long), 2),
        )
        for case_name, lbls, limit in cases:
            with self.subTest(batch_limit_case=case_name):
                ref_ctx = {
                    "reference_embed": torch.randn(max(limit, 1), 16, blk.hidden_size)[:limit],
                    "condition": torch.randn(max(limit, 1), blk.hidden_size)[:limit],
                    "reference_sigma_embed": torch.randn(max(limit, 1), blk.hidden_size)[:limit],
                    "sample_sigma": torch.full((limit,), 0.35),
                    "has_reference": torch.ones(limit, dtype=torch.bool),
                    "corrector_batch_limit": limit,
                }
                prefix_ctx = {k: v for k, v in ref_ctx.items() if k != "corrector_batch_limit"}
                with torch.no_grad():
                    blk.set_corr_context(ref_ctx, record=False)
                    rw_fused, ei_fused, _ = blk.compute_router(hs, lbls)
                    parts_rw, parts_ei = [], []
                    if limit > 0:
                        blk.set_corr_context(prefix_ctx, record=False)
                        rw_pre, ei_pre, _ = blk.compute_router(hs[:limit], lbls[:limit])
                        parts_rw.append(rw_pre)
                        parts_ei.append(ei_pre)
                    if limit < hs.shape[0]:
                        blk.set_corr_context(None, record=False)
                        rw_suf, ei_suf, _ = blk.compute_router(hs[limit:], lbls[limit:])
                        parts_rw.append(rw_suf)
                        parts_ei.append(ei_suf)
                    blk.set_corr_context(None, record=False)
                self.assertTrue(torch.equal(rw_fused, torch.cat(parts_rw, dim=0)))
                self.assertTrue(torch.equal(ei_fused, torch.cat(parts_ei, dim=0)))

        # BF16 autocast end-to-end training on estimated + decoupled_gate_tanh2 & top_k=2.
        for top_k in (1, 2):
            with self.subTest(top_k=top_k):
                moe = h.moe_config()
                moe.top_k = top_k
                torch.manual_seed(0)
                m_bf16 = _perturb_both_heads(
                    h.perturb(
                        clean_corr.DiT(
                            MoE_config=moe,
                            clean_route_config=h.route_config(
                                align_lam=5e-4,
                                align_detach_base=True,
                                teacher_input="estimated",
                            ),
                            corr_router_config=h.corr_config(
                                no_reference_prob=0.25,
                                reference_dropout_mode="null_class",
                                gate_score_source="decoupled",
                                gate_delta_bound=2.0,
                            ),
                            **h.MODEL_KWARGS,
                        )
                    )
                ).train()
                torch.manual_seed(h.DROPOUT_SEED)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    out_b = m_bf16(
                        x, timestep, h.LABELS.clone(),
                        clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                        corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(h.GENERATOR_SEED),
                    )
                out_b.float().square().mean().backward()
                self.assertTrue(bool(torch.isfinite(out_b).all()))
                for name, p in m_bf16.named_parameters():
                    if p.requires_grad:
                        self.assertIsNotNone(p.grad, name)
                        self.assertTrue(bool(torch.isfinite(p.grad).all()), name)

        # Extreme valid gate_delta_bound values stay finite in forward & backward (including
        # subnormal float64 bounds like 5e-324 under mean() loss, large bounds near/above
        # float32 max where naive grad_out * bound overflows, and saturated +/-inf logits).
        for extreme_bound in (5e-324, 1e-40, 1e-30, 2.0e38, 1e308):
            with self.subTest(extreme_bound=extreme_bound):
                c = corr_router.RoutingCorrector(
                    8, 4, 6, use_gate_head=True, gate_delta_bound=extreme_bound
                )
                with torch.no_grad():
                    c.gate_out.weight.zero_()
                    c.gate_out.bias.zero_()
                rd, gd = c(torch.randn(3, 8), torch.randn(3, 4), torch.randn(3, 6), return_gate=True)
                self.assertTrue(bool(torch.isfinite(rd).all()))
                self.assertTrue(bool(torch.isfinite(gd).all()))
                (2.0 * gd.sum()).backward()
                self.assertTrue(bool(torch.isfinite(c.gate_out.weight.grad).all()))
                self.assertTrue(bool(torch.isfinite(c.gate_out.bias.grad).all()))
                self.assertTrue(torch.allclose(c.gate_out.bias.grad, torch.full_like(c.gate_out.bias.grad, 6.0)))

                # Mean loss (fractional upstream gradient 1/12 per element -> 0.25 per expert bias)
                # must NOT underflow to zero even at subnormal float64 bound 5e-324.
                c.zero_grad(set_to_none=True)
                _, gd_mean = c(torch.randn(3, 8), torch.randn(3, 4), torch.randn(3, 6), return_gate=True)
                gd_mean.mean().backward()
                self.assertTrue(bool(torch.isfinite(c.gate_out.bias.grad).all()))
                self.assertTrue(torch.allclose(c.gate_out.bias.grad, torch.full_like(c.gate_out.bias.grad, 0.25)))

        # Non-zero & +/-inf raw logits must saturate with exact zero derivative at +/-inf
        # across subnormal, tiny, and huge bounds (no identity-shortcut derivative leak).
        for sat_bound, expected_pos in ((5e-324, 0.0), (1e-30, 1e-30), (1e308, float("inf"))):
            with self.subTest(sat_bound=sat_bound):
                raw_sat = torch.tensor([0.0, 5.0, float("inf"), float("-inf")], dtype=torch.float32, requires_grad=True)
                out_sat = corr_router._apply_tanh_bound(raw_sat, sat_bound)
                self.assertEqual(out_sat[0].item(), 0.0)
                if math.isinf(expected_pos):
                    self.assertEqual(out_sat[1].item(), 5.0)
                    self.assertEqual(out_sat[2].item(), float("inf"))
                    self.assertEqual(out_sat[3].item(), float("-inf"))
                    expected_grads = [2.0, 2.0, 0.0, 0.0]
                else:
                    self.assertTrue(bool(torch.isfinite(out_sat).all()))
                    self.assertAlmostEqual(out_sat[1].item(), expected_pos, delta=max(expected_pos * 1e-6, 1e-45))
                    self.assertAlmostEqual(out_sat[2].item(), expected_pos, delta=max(expected_pos * 1e-6, 1e-45))
                    self.assertAlmostEqual(out_sat[3].item(), -expected_pos, delta=max(expected_pos * 1e-6, 1e-45))
                    expected_grads = [2.0, 0.0, 0.0, 0.0]
                (2.0 * out_sat.sum()).backward()
                self.assertTrue(bool(torch.isfinite(raw_sat.grad).all()))
                self.assertEqual(raw_sat.grad.tolist(), expected_grads)

        # Second derivative, native/functional JVP, vmap, hessian, functionalize,
        # gradient-enabled compile(fullgraph=True) & strict export, and FP16 forward-AD
        # all stay finite and exact across subnormal, small, normal, and huge bounds.
        x_d2 = torch.tensor([1e-19], dtype=torch.float32, requires_grad=True)
        y_d2 = corr_router._apply_tanh_bound(x_d2, 1e-19)
        (g1_d2,) = torch.autograd.grad(y_d2.sum(), x_d2, create_graph=True)
        (g2_d2,) = torch.autograd.grad(g1_d2.sum(), x_d2)
        self.assertTrue(bool(torch.isfinite(g2_d2).all()))
        self.assertLess(g2_d2.item(), -1e18)

        x_jvp = torch.tensor([0.0, 1.0, -1.0, float("inf"), float("-inf")], dtype=torch.float32)
        t_jvp = torch.ones_like(x_jvp)
        for jvp_bound, expected_tan in (
            (5e-324, [1.0, 0.0, 0.0, 0.0, 0.0]),
            (1e308, [1.0, 1.0, 1.0, 0.0, 0.0]),
        ):
            with self.subTest(jvp_bound=jvp_bound):
                with torch.autograd.forward_ad.dual_level():
                    dual = torch.autograd.forward_ad.make_dual(x_jvp, t_jvp)
                    _, tan_native = torch.autograd.forward_ad.unpack_dual(
                        corr_router._apply_tanh_bound(dual, jvp_bound)
                    )
                self.assertTrue(bool(torch.isfinite(tan_native).all()))
                self.assertEqual(tan_native.tolist(), expected_tan)
                _, tan_func = torch.func.jvp(
                    lambda z: corr_router._apply_tanh_bound(z, jvp_bound), (x_jvp,), (t_jvp,)
                )
                self.assertTrue(bool(torch.isfinite(tan_func).all()))
                self.assertEqual(tan_func.tolist(), expected_tan)

        xb = torch.tensor([[0.0, 1.0, -1.0, 0.5], [-0.5, 0.0, 2.0, -2.0], [0.25, -0.25, 0.0, 1.5]])
        for b in (5e-324, 1e-19, 2.0e38, 1e308):
            with self.subTest(transform_bound=b):
                out_v = torch.func.vmap(lambda z: corr_router._apply_tanh_bound(z, b))(xb)
                self.assertEqual(tuple(out_v.shape), (3, 4))
                self.assertTrue(bool(torch.isfinite(out_v).all()))
                hess = torch.func.hessian(lambda z: corr_router._apply_tanh_bound(z, b).sum())(xb[0])
                self.assertTrue(bool(torch.isfinite(hess).all()))
                out_f = torch.func.functionalize(lambda z: corr_router._apply_tanh_bound(z, b))(xb[0])
                self.assertTrue(bool(torch.isfinite(out_f).all()))

                # Keep graph live through 2nd derivative even at extreme bounds.
                x_g2 = xb[0].clone().requires_grad_(True)
                y_g2 = corr_router._apply_tanh_bound(x_g2, b)
                (g1_b,) = torch.autograd.grad(y_g2.sum(), x_g2, create_graph=True)
                self.assertTrue(g1_b.requires_grad)
                (g2_b,) = torch.autograd.grad(g1_b.sum(), x_g2)
                self.assertTrue(bool(torch.isfinite(g2_b).all()))

                class _BoundMod(torch.nn.Module):
                    def forward(self, z):
                        return corr_router._apply_tanh_bound(z, b)

                bm = _BoundMod()
                xref = xb.clone().requires_grad_(True)
                yref = bm(xref)
                yref.sum().backward()

                xc = xb.clone().requires_grad_(True)
                yc = torch.compile(bm, fullgraph=True, backend="aot_eager")(xc)
                self.assertTrue(torch.equal(yc.detach(), yref.detach()))
                yc.sum().backward()
                self.assertTrue(bool(torch.isfinite(xc.grad).all()))
                torch.testing.assert_close(xc.grad, xref.grad, rtol=0, atol=0)

                xe = xb.clone().requires_grad_(True)
                ep = torch.export.export(bm, (xe,), strict=True)
                ye = ep.module()(xe)
                self.assertTrue(torch.equal(ye.detach(), yref.detach()))
                ye.sum().backward()
                self.assertTrue(bool(torch.isfinite(xe.grad).all()))
                torch.testing.assert_close(xe.grad, xref.grad, rtol=0, atol=0)

        # Max-scale double-backward parity on large bounds (e.g. 1e90, 1e308):
        # 2 * (3e38)^3 / b_eff^2 must still round to exact 0.0 in float32.
        for huge_bound in (1e90, 1e308):
            with self.subTest(huge_bound=huge_bound):
                x_hb = torch.tensor([3.0e38, -3.0e38, 0.0], dtype=torch.float32, requires_grad=True)
                y_hb = corr_router._apply_tanh_bound(x_hb, huge_bound)
                go_hb = torch.full_like(y_hb, 3.0e38)
                (g1_hb,) = torch.autograd.grad(y_hb, x_hb, grad_outputs=go_hb, create_graph=True)
                (g2_hb,) = torch.autograd.grad(g1_hb, x_hb, grad_outputs=go_hb)
                self.assertTrue(torch.equal(g1_hb.detach(), go_hb))
                self.assertEqual(g2_hb.tolist(), [0.0, 0.0, 0.0])

        # Mixed-precision FP16 tangent promotion:
        # 1) Small bound (1e-40) must NOT underflow tangent to 0.
        # 2) Extreme/normal bounds (5e-324, 2.0, 1e308) promote FP16 tangent 65504 to FP32
        #    so doubling produces finite 131008.0 instead of FP16 Inf.
        with torch.autograd.forward_ad.dual_level():
            dual_mp = torch.autograd.forward_ad.make_dual(
                torch.tensor([1e-39], dtype=torch.float32),
                torch.tensor([65504.0], dtype=torch.float16),
            )
            _, tan_mp = torch.autograd.forward_ad.unpack_dual(corr_router._apply_tanh_bound(dual_mp, 1e-40))
            self.assertEqual(tan_mp.dtype, torch.float32)
            self.assertGreater(tan_mp.item(), 5e-4)

        for fp16_tan_bound in (5e-324, 2.0, 1e308):
            with self.subTest(fp16_tan_bound=fp16_tan_bound):
                with torch.autograd.forward_ad.dual_level():
                    dual_hi = torch.autograd.forward_ad.make_dual(
                        torch.tensor([0.0], dtype=torch.float32),
                        torch.tensor([65504.0], dtype=torch.float16),
                    )
                    _, tan_hi = torch.autograd.forward_ad.unpack_dual(
                        2.0 * corr_router._apply_tanh_bound(dual_hi, fp16_tan_bound)
                    )
                    self.assertEqual(tan_hi.dtype, torch.float32)
                    self.assertEqual(tan_hi.item(), 131008.0)


if __name__ == "__main__":
    unittest.main()
