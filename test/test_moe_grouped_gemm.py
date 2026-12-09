"""Unit tests for PyTorch 2.9+ BF16 MoE Grouped GEMM acceleration and safe fallbacks."""

import copy
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn

import config as repo_config
import hw_monitor as hm
from models import moe_grouped_gemm as mgg
from models.models_ProMoE_TC import SparseMoeBlock
from models.modules import MoeMLP
from test import test_models_ProMoE_TC_corr_router as h


def _strict_mock_grouped_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    *,
    offs: torch.Tensor,
    out_dtype=None,
    expected_align: int = mgg.GROUP_ALIGN,
    expected_dtype: torch.dtype = torch.bfloat16,
    call_counter: dict | None = None,
) -> torch.Tensor:
    """Differentiable reference grouped_mm enforcing PyTorch 2.9 SM80/SM90 invariants."""
    assert mat_a.ndim == 2, f"mat_a must be 2D, got {mat_a.shape}"
    assert mat_b.ndim == 3, f"mat_b must be 3D, got {mat_b.shape}"
    assert mat_a.dtype == expected_dtype, f"mat_a dtype {mat_a.dtype} != {expected_dtype}"
    assert mat_b.dtype == expected_dtype, f"mat_b dtype {mat_b.dtype} != {expected_dtype}"
    assert offs.ndim == 1 and offs.dtype == torch.int32, f"offs must be 1D int32, got {offs.shape}/{offs.dtype}"
    num_groups = mat_b.shape[0]
    assert offs.numel() == num_groups, f"offs len {offs.numel()} != num_groups {num_groups}"
    assert mat_a.shape[1] == mat_b.shape[1], f"K mismatch: {mat_a.shape} vs {mat_b.shape}"

    offs_list = offs.tolist()
    assert offs_list[-1] == mat_a.shape[0], f"offs[-1]={offs_list[-1]} != mat_a.shape[0]={mat_a.shape[0]}"
    prev = 0
    chunks = []
    for g, end in enumerate(offs_list):
        size = end - prev
        assert size >= expected_align and size % expected_align == 0, (
            f"group {g} size {size} violates non-empty multiple of {expected_align}"
        )
        chunk = mat_a[prev:end] @ mat_b[g]
        if out_dtype is not None:
            chunk = chunk.to(out_dtype)
        chunks.append(chunk)
        prev = end
    if call_counter is not None:
        call_counter["calls"] = call_counter.get("calls", 0) + 1
    return torch.cat(chunks, dim=0)


class ConfigAndSwitchTests(unittest.TestCase):
    def tearDown(self):
        mgg.set_moe_grouped_gemm_enabled(None)
        mgg.clear_capability_cache()

    def test_defaults_env_override_and_context_manager(self):
        self.assertIs(repo_config.cfg.moe_grouped_gemm, True)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(mgg.ENV_MOE_GROUPED_GEMM, None)
            self.assertTrue(mgg.resolve_moe_grouped_gemm_enabled(None))
            self.assertFalse(mgg.resolve_moe_grouped_gemm_enabled(SimpleNamespace(moe_grouped_gemm=False)))
            self.assertTrue(mgg.is_moe_grouped_gemm_enabled())

            mgg.set_moe_grouped_gemm_enabled(False)
            self.assertFalse(mgg.is_moe_grouped_gemm_enabled())
            with mgg.moe_grouped_gemm_override(True):
                self.assertTrue(mgg.is_moe_grouped_gemm_enabled())
            self.assertFalse(mgg.is_moe_grouped_gemm_enabled())

        with mock.patch.dict(os.environ, {mgg.ENV_MOE_GROUPED_GEMM: "0"}):
            mgg.set_moe_grouped_gemm_enabled(True)
            self.assertFalse(mgg.resolve_moe_grouped_gemm_enabled(SimpleNamespace(moe_grouped_gemm=True)))
            self.assertFalse(mgg.is_moe_grouped_gemm_enabled())
            with mgg.moe_grouped_gemm_override(True):
                self.assertTrue(mgg.is_moe_grouped_gemm_enabled())
            self.assertFalse(mgg.is_moe_grouped_gemm_enabled())

        with mock.patch.dict(os.environ, {mgg.ENV_MOE_GROUPED_GEMM: "1"}):
            mgg.set_moe_grouped_gemm_enabled(False)
            self.assertTrue(mgg.is_moe_grouped_gemm_enabled())
            with mgg.moe_grouped_gemm_override(False):
                self.assertFalse(mgg.is_moe_grouped_gemm_enabled())
            self.assertTrue(mgg.is_moe_grouped_gemm_enabled())

            # DDP rank-mismatch safety: override_env=True overrides ENV="1", still yields
            # to thread-local moe_grouped_gemm_override(True), and clears via None.
            mgg.set_moe_grouped_gemm_enabled(False, override_env=True)
            self.assertFalse(mgg.is_moe_grouped_gemm_enabled())
            with mgg.moe_grouped_gemm_override(True):
                self.assertTrue(mgg.is_moe_grouped_gemm_enabled())
            self.assertFalse(mgg.is_moe_grouped_gemm_enabled())
            mgg.set_moe_grouped_gemm_enabled(None)
            self.assertTrue(mgg.is_moe_grouped_gemm_enabled())

        with mock.patch.dict(os.environ, {mgg.ENV_MOE_GROUPED_GEMM: "yes"}):
            with self.assertRaises(ValueError):
                mgg.resolve_moe_grouped_gemm_enabled(None)
        with self.assertRaises(ValueError):
            mgg.resolve_moe_grouped_gemm_enabled(SimpleNamespace(moe_grouped_gemm="true"))


class GroupedGemmEquivalenceTests(unittest.TestCase):
    def tearDown(self):
        mgg.set_moe_grouped_gemm_enabled(None)
        mgg.clear_capability_cache()

    def _run_legacy_bf16(self, block: SparseMoeBlock, hidden_states: torch.Tensor, labels: torch.Tensor):
        # Simulate CUDA BF16 autocast inside expert MoeMLP while keeping outer routing/accumulation fp32.
        orig_forwards = []
        for exp in block.experts:
            orig_fwd = exp.forward

            def _bf16_fwd(x, _exp=exp):
                x_bf = x.to(torch.bfloat16)
                h_bf = _exp.act_fn(
                    nn.functional.linear(
                        x_bf,
                        _exp.up_proj.weight.to(torch.bfloat16),
                        None if _exp.up_proj.bias is None else _exp.up_proj.bias.to(torch.bfloat16),
                    )
                )
                return nn.functional.linear(
                    h_bf,
                    _exp.down_proj.weight.to(torch.bfloat16),
                    None if _exp.down_proj.bias is None else _exp.down_proj.bias.to(torch.bfloat16),
                )

            orig_forwards.append((exp, orig_fwd))
            exp.forward = _bf16_fwd
        try:
            with mgg.moe_grouped_gemm_override(False):
                return block(hidden_states, labels)
        finally:
            for exp, orig_fwd in orig_forwards:
                exp.forward = orig_fwd

    def test_exact_forward_and_backward_parity_top1_top3_and_zero_token_experts(self):
        for top_k, labels_vals, sparse_routing in [
            (1, [0, 1, 2, 1000], False),   # mixed cond + uncond, top-1
            (3, [0, 1, 2, 1000], False),   # top-3 with repeated uncond indices [E-1, E-1, E-1]
            (1, [0, 1, 2, 3], True),       # all-cond + zero-token uncond & routed experts
            (1, [1000, 1000, 1000, 1000], False),  # all-uncond -> all 12 routed experts get 0 tokens!
        ]:
            with self.subTest(top_k=top_k, labels=labels_vals, sparse=sparse_routing):
                torch.manual_seed(2026 + top_k)
                block_ref = SparseMoeBlock(
                    num_routed_experts=6,
                    hidden_size=32,
                    moe_intermediate_size=64,
                    shared_expert_intermediate_size=64,
                    top_k=top_k,
                    use_shared_expert=True,
                    use_uncond_expert=True,
                    router_weight_mode="identity",
                    routing_contrastive_lam=0.0,
                ).train()
                if sparse_routing:
                    # Force all conditional tokens to route strongly to expert 0 so experts 1..6 get 0 tokens.
                    with torch.no_grad():
                        block_ref.cluster_centers.zero_()
                        block_ref.cluster_centers[0, 0] = 10.0
                block_grp = copy.deepcopy(block_ref)

                x_ref = torch.randn(4, 16, 32, requires_grad=True)
                if sparse_routing:
                    with torch.no_grad():
                        x_ref[:, :, 0] += 5.0
                x_grp = x_ref.detach().clone().requires_grad_(True)
                labels = torch.tensor(labels_vals, dtype=torch.long)
                grad_out = torch.randn_like(x_ref)

                y_ref, _ = self._run_legacy_bf16(block_ref, x_ref, labels)
                (y_ref * grad_out).mean().backward()

                counter = {"calls": 0}
                fake_cap = mgg.GroupedMmCapability(
                    supported=True,
                    op=lambda a, b, offs=None, out_dtype=None: _strict_mock_grouped_mm(
                        a, b, offs=offs, out_dtype=out_dtype, call_counter=counter
                    ),
                    pass_out_dtype=True,
                    align=mgg.GROUP_ALIGN,
                )
                with mock.patch("models.models_ProMoE_TC.can_use_grouped_gemm", return_value=(True, fake_cap)):
                    y_grp, _ = block_grp(x_grp, labels)
                (y_grp * grad_out).mean().backward()

                self.assertEqual(counter["calls"], 2)  # exactly 2 grouped_mm calls (up_proj + down_proj)
                self.assertEqual(y_grp.dtype, y_ref.dtype)
                self.assertTrue(torch.allclose(y_grp, y_ref, rtol=2e-2, atol=2e-2))
                self.assertTrue(torch.allclose(x_grp.grad, x_ref.grad, rtol=2e-2, atol=2e-2))

                with torch.no_grad():
                    _, ei_check, _ = block_ref.compute_router(x_ref, labels)
                used_eids = set(ei_check.reshape(-1).tolist())
                empty_eids = {e for e in range(block_ref.num_experts) if e not in used_eids}

                # Every single expert parameter (including 0-token experts!) must have a non-None matching grad,
                # and zero-token experts must have exact zero gradients for DDP safety.
                for (name, p_ref), (_, p_grp) in zip(
                    block_ref.named_parameters(), block_grp.named_parameters()
                ):
                    if p_ref.grad is not None:
                        self.assertIsNotNone(p_grp.grad, msg=f"Missing grad on {name}")
                        self.assertTrue(
                            torch.allclose(p_grp.grad, p_ref.grad, rtol=2e-2, atol=2e-2),
                            msg=f"Grad mismatch on {name}: max diff={(p_grp.grad - p_ref.grad).abs().max().item()}",
                        )
                    if name.startswith("experts.") and int(name.split(".")[1]) in empty_eids:
                        self.assertIsNotNone(p_grp.grad, msg=f"DDP requires non-None grad on {name}")
                        self.assertTrue(torch.all(p_grp.grad == 0), msg=f"Zero-token leak on {name}")

    def test_fp32_exact_mathematical_equivalence_proves_zero_routing_or_padding_bug(self):
        # Verify routing, sorting, 16-row padding, bias add, scatter, and zero-token grads
        # are exact to 1e-5 in float32 (proving any bf16 delta is pure 7-bit mantissa rounding).
        for top_k, labels_vals in [(1, [0, 1, 2, 1000]), (3, [0, 1, 2, 1000]), (1, [1000, 1000, 1000, 1000])]:
            with self.subTest(top_k=top_k, labels=labels_vals):
                torch.manual_seed(99 + top_k)
                block_ref = SparseMoeBlock(
                    num_routed_experts=6,
                    hidden_size=24,
                    moe_intermediate_size=48,
                    shared_expert_intermediate_size=48,
                    top_k=top_k,
                    use_shared_expert=True,
                    use_uncond_expert=True,
                    router_weight_mode="identity",
                    routing_contrastive_lam=0.0,
                ).train()
                block_grp = copy.deepcopy(block_ref)
                x_ref = torch.randn(4, 16, 24, requires_grad=True)
                x_grp = x_ref.detach().clone().requires_grad_(True)
                labels = torch.tensor(labels_vals, dtype=torch.long)
                grad_out = torch.randn_like(x_ref)

                with mgg.moe_grouped_gemm_override(False):
                    y_ref, _ = block_ref(x_ref, labels)
                (y_ref * grad_out).sum().backward()

                rw, ei, _ = block_grp.compute_router(x_grp, labels)
                flat_out = mgg.grouped_moe_mlp_forward(
                    block_grp.experts,
                    x_grp.view(-1, 24),
                    ei.view(-1, top_k),
                    rw.view(-1, top_k),
                    top_k=top_k,
                    grouped_mm_fn=lambda a, b, offs=None, out_dtype=None: _strict_mock_grouped_mm(
                        a, b, offs=offs, out_dtype=out_dtype, expected_dtype=torch.float32
                    ),
                    pass_out_dtype=True,
                    align=16,
                    compute_dtype=torch.float32,
                )
                y_grp = flat_out.view(4, 16, 24) + block_grp.shared_expert(x_grp)
                (y_grp * grad_out).sum().backward()

                self.assertTrue(torch.allclose(y_grp, y_ref, rtol=1e-5, atol=1e-5))
                self.assertTrue(torch.allclose(x_grp.grad, x_ref.grad, rtol=1e-5, atol=1e-5))
                for (name, p_ref), (_, p_grp) in zip(
                    block_ref.named_parameters(), block_grp.named_parameters()
                ):
                    if p_ref.grad is not None:
                        self.assertIsNotNone(p_grp.grad, msg=name)
                        self.assertTrue(
                            torch.allclose(p_grp.grad, p_ref.grad, rtol=1e-5, atol=1e-5),
                            msg=f"{name}: max diff={(p_grp.grad - p_ref.grad).abs().max().item()}",
                        )

    def test_biasless_moe_mlp_and_clean_route_corr_router_end_to_end(self):
        torch.manual_seed(7)
        experts = nn.ModuleList([MoeMLP(16, 32) for _ in range(4)])
        for e in experts:
            e.up_proj.bias = None
            e.down_proj.bias = None
        flat_x = torch.randn(20, 16, requires_grad=True)
        flat_idx = torch.randint(0, 4, (20, 1))
        flat_w = torch.randn(20, 1)
        out = mgg.grouped_moe_mlp_forward(
            experts,
            flat_x,
            flat_idx,
            flat_w,
            top_k=1,
            grouped_mm_fn=lambda a, b, offs=None, out_dtype=None: _strict_mock_grouped_mm(
                a, b, offs=offs, out_dtype=out_dtype
            ),
            pass_out_dtype=True,
            align=16,
            compute_dtype=torch.bfloat16,
        )
        self.assertEqual(out.dtype, torch.float32)
        out.sum().backward()
        for e in experts:
            self.assertIsNotNone(e.up_proj.weight.grad)
            self.assertIsNotNone(e.down_proj.weight.grad)

        # Full ProMoE_TC_B_clean_route_corr_router forward+backward (student + teacher + ref_vel).
        torch.manual_seed(11)
        m = h.perturb_correctors(
            h.perturb(h.build_clean_corr(align_lam=5e-4, teacher_input="estimated", align_detach_base=True))
        ).train()
        z = torch.randn(4, 4, 1, 8, 8)
        noise = torch.randn_like(z)
        sigma = torch.linspace(0.2, 0.8, 4).view(4, 1, 1, 1)
        t = sigma.reshape(-1) * 1000.0
        y = torch.tensor([0, 1, 2, 1000])
        noised = (1.0 - sigma.view(4, 1, 1, 1, 1)) * z + sigma.view(4, 1, 1, 1, 1) * noise
        gen = torch.Generator().manual_seed(3)

        counter = {"calls": 0}
        fake_cap = mgg.GroupedMmCapability(
            supported=True,
            op=lambda a, b, offs=None, out_dtype=None: _strict_mock_grouped_mm(
                a, b, offs=offs, out_dtype=out_dtype, call_counter=counter
            ),
            pass_out_dtype=True,
            align=16,
        )
        with mock.patch("models.models_ProMoE_TC.can_use_grouped_gemm", return_value=(True, fake_cap)):
            out = m(
                noised, t, y,
                clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
                corr_router_sigma=sigma, corr_router_generator=gen,
            )
            pred, _ = out.chunk(2, dim=1)
            loss = (pred.unsqueeze(2) - (noise - z)).square().mean()
            loss.backward()
        # Multiple MoE blocks x (student + teacher + ref_vel) all used grouped GEMM.
        self.assertGreater(counter["calls"], 0)
        for name, p in m.named_parameters():
            if p.requires_grad and "experts." in name:
                self.assertIsNotNone(p.grad, msg=f"Missing grad on {name}")
                self.assertTrue(torch.isfinite(p.grad).all(), msg=f"Non-finite grad on {name}")


class FallbackAndGuardTests(unittest.TestCase):
    def tearDown(self):
        mgg.set_moe_grouped_gemm_enabled(None)
        mgg.clear_capability_cache()

    def test_safe_fallbacks_cpu_fp32_heterogeneous_hooks_and_failed_probe(self):
        experts = nn.ModuleList([MoeMLP(16, 32) for _ in range(4)])
        x_cpu_fp32 = torch.randn(2, 8, 16, dtype=torch.float32)
        x_cpu_bf16 = torch.randn(2, 8, 16, dtype=torch.bfloat16)

        # CPU and FP32 always fall back cleanly.
        self.assertEqual(mgg.can_use_grouped_gemm(experts, x_cpu_fp32), (False, None))
        self.assertEqual(mgg.can_use_grouped_gemm(experts, x_cpu_bf16), (False, None))

        # Homogeneous check passes on 8-aligned plain MoeMLP, fails on unaligned dims,
        # heterogeneous widths, or forward hooks.
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, torch.device("cpu")))
        unaligned_h = nn.ModuleList([MoeMLP(20, 32), MoeMLP(20, 32)])
        unaligned_i = nn.ModuleList([MoeMLP(16, 30), MoeMLP(16, 30)])
        self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(unaligned_h, torch.device("cpu")))
        self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(unaligned_i, torch.device("cpu")))
        hetero = nn.ModuleList([MoeMLP(16, 32), MoeMLP(16, 48)])
        self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(hetero, torch.device("cpu")))

        handle = experts[0].up_proj.register_forward_hook(lambda _m, _i, _o: None)
        try:
            self.assertFalse(mgg.experts_are_homogeneous_moe_mlp(experts, torch.device("cpu")))
        finally:
            handle.remove()
        self.assertTrue(mgg.experts_are_homogeneous_moe_mlp(experts, torch.device("cpu")))

        # Probe cleanly degrades on non-CUDA or missing CUTLASS op.
        cap_cpu = mgg.probe_grouped_mm_support(torch.device("cpu"))
        self.assertFalse(cap_cpu.supported)

        with mock.patch.dict(os.environ, {mgg.ENV_MOE_GROUPED_GEMM_BACKEND: "cutlass"}):
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
                mock.patch.object(mgg, "_get_grouped_mm_op", return_value=None),
            ):
                cap_no_op = mgg._probe_grouped_mm_on_device(torch.device("cuda", 0))
                self.assertFalse(cap_no_op.supported)
                self.assertIn("unavailable", cap_no_op.reason)

        # Non-SM9x/SM10x GPUs (including SM80/86/89/120) prefer Triton in auto mode
        # and NEVER silently fall back to PyTorch 2.9's CPU-sync CUTLASS fallback unless opted in.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(mgg.ENV_MOE_GROUPED_GEMM_ALLOW_SM80, None)
            os.environ.pop(mgg.ENV_MOE_GROUPED_GEMM_BACKEND, None)
            for cc, tag in [((8, 0), "SM80"), ((8, 6), "SM86"), ((8, 9), "SM89"), ((12, 0), "SM120")]:
                # 1. Explicit cutlass backend rejects non-SM9x/SM10x by default.
                with mock.patch.dict(os.environ, {mgg.ENV_MOE_GROUPED_GEMM_BACKEND: "cutlass"}):
                    with (
                        mock.patch.object(mgg, "_get_grouped_mm_op", return_value=_strict_mock_grouped_mm),
                        mock.patch.object(torch.cuda, "is_available", return_value=True),
                        mock.patch.object(torch.cuda, "get_device_capability", return_value=cc),
                    ):
                        cap = mgg._probe_grouped_mm_on_device(torch.device("cuda", 0))
                        self.assertFalse(cap.supported, msg=tag)
                        self.assertIn(tag, cap.reason)
                        self.assertIn("SM9x", cap.reason)

                # 2. Auto mode selects Triton first without calling CUTLASS.
                fake_tri_cap = mgg.GroupedMmCapability(
                    supported=True,
                    op=mgg.triton_grouped_mm_unchecked,
                    pass_out_dtype=True,
                    contiguous_b=False,
                    align=1,
                    requires_padding=False,
                    backend="triton",
                    reason=f"[triton] Fake ({tag})",
                )
                with (
                    mock.patch.object(torch.cuda, "is_available", return_value=True),
                    mock.patch.object(torch.cuda, "get_device_capability", return_value=cc),
                    mock.patch.object(mgg, "_probe_triton_on_device", return_value=fake_tri_cap) as mock_tri,
                    mock.patch.object(mgg, "_probe_cutlass_on_device") as mock_cut,
                ):
                    cap_auto = mgg._probe_grouped_mm_on_device(torch.device("cuda", 0))
                    self.assertTrue(cap_auto.supported, msg=tag)
                    self.assertEqual(cap_auto.backend, "triton")
                    self.assertFalse(cap_auto.requires_padding)
                    mock_tri.assert_called_once()
                    mock_cut.assert_not_called()

            # 3. Auto mode on SM80 with ALLOW_SM80_FALLBACK=1 falls back to CUTLASS only if Triton fails.
            fake_cut_sm80 = mgg.GroupedMmCapability(
                supported=True,
                op=_strict_mock_grouped_mm,
                backend="cutlass",
                reason="[cutlass] SM80 fallback",
            )
            with mock.patch.dict(os.environ, {mgg.ENV_MOE_GROUPED_GEMM_ALLOW_SM80: "1"}):
                with (
                    mock.patch.object(torch.cuda, "is_available", return_value=True),
                    mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)),
                    mock.patch.object(
                        mgg,
                        "_probe_triton_on_device",
                        return_value=mgg.GroupedMmCapability(supported=False, reason="triton failed"),
                    ) as mock_tri_fail,
                    mock.patch.object(mgg, "_probe_cutlass_on_device", return_value=fake_cut_sm80) as mock_cut_sm80,
                ):
                    cap_fb = mgg._probe_grouped_mm_on_device(torch.device("cuda", 0))
                    self.assertTrue(cap_fb.supported)
                    self.assertEqual(cap_fb.backend, "cutlass")
                    mock_tri_fail.assert_called_once()
                    mock_cut_sm80.assert_called_once()

            # 4. Auto mode on SM90 & SM100 tries CUTLASS first, then falls back to Triton;
            #    explicit backend="triton" bypasses CUTLASS on SM90/SM100.
            for cc in ((9, 0), (10, 0)):
                fake_tri_hi = mgg.GroupedMmCapability(
                    supported=True,
                    op=mgg.triton_grouped_mm_unchecked,
                    pass_out_dtype=True,
                    contiguous_b=False,
                    align=1,
                    requires_padding=False,
                    backend="triton",
                    reason=f"[triton] Fake SM{cc[0]}{cc[1]}",
                )
                with (
                    mock.patch.object(torch.cuda, "is_available", return_value=True),
                    mock.patch.object(torch.cuda, "get_device_capability", return_value=cc),
                    mock.patch.object(
                        mgg,
                        "_probe_cutlass_on_device",
                        return_value=mgg.GroupedMmCapability(supported=False, reason="cutlass unavailable"),
                    ) as mock_cut_hi,
                    mock.patch.object(mgg, "_probe_triton_on_device", return_value=fake_tri_hi) as mock_tri_hi,
                ):
                    cap_hi = mgg._probe_grouped_mm_on_device(torch.device("cuda", 0))
                    self.assertTrue(cap_hi.supported)
                    self.assertEqual(cap_hi.backend, "triton")
                    mock_cut_hi.assert_called_once()
                    mock_tri_hi.assert_called_once()

                with mock.patch.dict(os.environ, {mgg.ENV_MOE_GROUPED_GEMM_BACKEND: "triton"}):
                    with (
                        mock.patch.object(torch.cuda, "is_available", return_value=True),
                        mock.patch.object(torch.cuda, "get_device_capability", return_value=cc),
                        mock.patch.object(mgg, "_probe_cutlass_on_device") as mock_cut_skip,
                        mock.patch.object(mgg, "_probe_triton_on_device", return_value=fake_tri_hi) as mock_tri_only,
                    ):
                        cap_t = mgg._probe_grouped_mm_on_device(torch.device("cuda", 0))
                        self.assertTrue(cap_t.supported)
                        self.assertEqual(cap_t.backend, "triton")
                        mock_cut_skip.assert_not_called()
                        mock_tri_only.assert_called_once()

            # 5. Pre-SM80 GPUs cleanly degrade.
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)),
            ):
                cap_sm75 = mgg._probe_grouped_mm_on_device(torch.device("cuda", 0))
                self.assertFalse(cap_sm75.supported)
                self.assertIn("SM75", cap_sm75.reason)

            # 6. Unindexed torch.device("cuda") resolves current_device() and never poisons cuda:0 cache,
            #    and cache keys isolate (dev_idx, backend_pref, allow_sm80).
            mgg.clear_capability_cache()
            caps_by_dev = {0: (7, 5), 1: (8, 0)}

            def _fake_cc(dev):
                return caps_by_dev[dev.index]

            fake_tri_1 = mgg.GroupedMmCapability(
                supported=True,
                op=mgg.triton_grouped_mm_unchecked,
                backend="triton",
                requires_padding=False,
                reason="[triton] cuda:1",
            )
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "current_device", return_value=1),
                mock.patch.object(torch.cuda, "get_device_capability", side_effect=_fake_cc),
                mock.patch.object(mgg, "_probe_triton_on_device", return_value=fake_tri_1),
            ):
                cap_cur = mgg.probe_grouped_mm_support(torch.device("cuda"))
                self.assertTrue(cap_cur.supported)
                self.assertEqual(cap_cur.backend, "triton")
                # cuda:0 (SM75) must NOT receive cuda:1's cached capability!
                cap_dev0 = mgg.probe_grouped_mm_support(torch.device("cuda", 0))
                self.assertFalse(cap_dev0.supported)
                self.assertIn("SM75", cap_dev0.reason)

        # Invalid backend env var raises ValueError loudly.
        with mock.patch.dict(os.environ, {mgg.ENV_MOE_GROUPED_GEMM_BACKEND: "bogus"}):
            with self.assertRaises(ValueError):
                mgg.resolve_moe_grouped_gemm_backend()

    def test_hw_monitor_calibration_disables_grouped_gemm_for_exact_flops(self):
        torch.manual_seed(5)
        block = SparseMoeBlock(
            num_routed_experts=4,
            hidden_size=16,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            top_k=1,
            use_shared_expert=True,
            use_uncond_expert=True,
            router_weight_mode="identity",
            routing_contrastive_lam=0.0,
        ).train()
        seen_enabled = []

        def _fwd(m, bs, device):
            seen_enabled.append(mgg.is_moe_grouped_gemm_enabled())
            x = torch.randn(bs, 8, 16, device=device)
            y = torch.arange(bs, device=device)
            out, _ = m(x, y)
            return out.square().mean()

        with mock.patch.dict(os.environ, {mgg.ENV_MOE_GROUPED_GEMM: "1"}):
            self.assertTrue(mgg.is_moe_grouped_gemm_enabled())
            flops = hm.calibrate_step_flops_per_gpu(
                block,
                local_batch_size=4,
                grad_mix=1,
                param_dtype=torch.float32,
                use_amp=False,
                forward_fn=_fwd,
                cal_batch_size=2,
            )
            self.assertTrue(mgg.is_moe_grouped_gemm_enabled())
        self.assertEqual(seen_enabled, [False])
        self.assertIsNotNone(flops)
        self.assertGreater(flops, 0.0)

    def test_searchsorted_group_layout_avoids_bincount_and_handles_empty_edges(self):
        # Leading, middle, and trailing empty groups + single-expert case without calling bincount.
        with mock.patch.object(torch, "bincount", side_effect=AssertionError("bincount must not be called")):
            for num_experts, sorted_ids in [
                (5, [1, 1, 3]),        # empty 0, 2, 4
                (4, [0, 0, 0]),        # empty 1, 2, 3
                (4, [3, 3]),           # empty 0, 1, 2
                (1, [0, 0, 0, 0]),     # single expert
            ]:
                ids = torch.tensor(sorted_ids, dtype=torch.long)
                dst_pos, offs, m_cap = mgg._compute_padded_group_layout(ids, num_experts, len(sorted_ids), 16)
                self.assertEqual(offs.dtype, torch.int32)
                self.assertEqual(offs.numel(), num_experts)
                self.assertEqual(int(offs[-1].item()), m_cap)
                self.assertEqual(len(set(dst_pos.tolist())), len(sorted_ids))
                prev = 0
                for g, end in enumerate(offs.tolist()):
                    self.assertGreaterEqual(end - prev, 16)
                    self.assertEqual((end - prev) % 16, 0)
                    for pos, eid in zip(dst_pos.tolist(), sorted_ids):
                        if eid == g:
                            self.assertGreaterEqual(pos, prev)
                            self.assertLess(pos, end)
                    prev = end

                # Also verify unpadded searchsorted offs (used by Triton backend).
                u_offs = mgg._compute_unpadded_group_offs(ids, num_experts)
                self.assertEqual(u_offs.dtype, torch.int32)
                self.assertEqual(u_offs.numel(), num_experts)
                self.assertEqual(int(u_offs[-1].item()), len(sorted_ids))
                u_prev = 0
                for g, u_end in enumerate(u_offs.tolist()):
                    expected_cnt = sum(1 for eid in sorted_ids if eid == g)
                    self.assertEqual(u_end - u_prev, expected_cnt)
                    u_prev = u_end


if __name__ == "__main__":
    unittest.main()
