"""Unit tests for custom Triton BF16/FP16/FP32 Grouped GEMM kernels.

Covers both:
1. Real ``@triton.jit`` kernel execution via ``TRITON_INTERPRET=1`` (in an isolated
   subprocess so Triton binds the interpreter at import time), validating:
   - forward, backward ``dA`` and ``dB``, and all 4 ``needs_input_grad`` combos,
   - zero-token experts (exact zero grad), unaligned M/N/K, non-contiguous &
     negative strides, zero-dim edge cases,
   - partial ``offs[-1] < M_total`` buffers (including all-zero ``offs``) with
     deterministic exact-zero forward & backward tails,
   - FP32 ``out_dtype`` upstream gradient dynamic range (``dY = 100000.0`` on
     FP16 inputs without ``inf`` overflow),
   - public ``offs`` range/monotonicity validation vs zero-sync internal path,
   - unpadded ``SparseMoeBlock`` (top-1, top-3, all-uncond) and full
     ``ProMoE_TC_B_clean_route_corr_router`` end-to-end training step parity.
2. Real offline SM80 (A100) & SM90 (H100/H800) PTX/CUBIN compilation (version-
   adapted for both Triton 3.2 and Triton 3.5+) of both
   ``_grouped_gemm_2d_3d_kernel`` and ``_grouped_gemm_dw_kernel``:
   - BF16 Tensor Core MMA/WGMMA emission, ``cp.async`` pipelining, zero spills,
   - 64-bit pointer loop-step increments on dynamic ``i32`` strides (no 32-bit
     ``shl.b32`` stride truncation),
   - FP32 IEEE precision emission (no accidental TF32 when ``input_precision="ieee"``).
"""

import inspect
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch

from models import triton_grouped_gemm as tgg


_INTERPRET_TEST_SCRIPT = r"""
import copy
import torch
import torch.nn.functional as F
from unittest import mock

from models import moe_grouped_gemm as mgg
from models import triton_grouped_gemm as tgg
from models.models_ProMoE_TC import SparseMoeBlock
from models.triton_grouped_gemm import triton_grouped_mm, triton_grouped_mm_unchecked
from test import test_models_ProMoE_TC_corr_router as h


def check_grouped_mm_case(
    dtype,
    tol,
    counts,
    K,
    N,
    contig_b=False,
    flip_a=False,
    out_dtype=None,
    need_a=True,
    need_b=True,
    extra_tail_rows=0,
    grad_scale=1.0,
):
    torch.manual_seed(1234 + K + N + sum(counts) + extra_tail_rows)
    E = len(counts)
    M_used = sum(counts)
    M = M_used + extra_tail_rows
    out_dt = dtype if out_dtype is None else out_dtype

    x_base = torch.randn(M, K, dtype=dtype)
    if flip_a and M > 0:
        x_base = x_base.flip(0)
    x_ref = x_base.clone().requires_grad_(need_a)
    w_ref = torch.randn(E, N, K, dtype=dtype, requires_grad=need_b)
    g_out = torch.randn(M, N, dtype=out_dt) * grad_scale

    if M_used > 0 and K > 0 and N > 0:
        parts = []
        cur = 0
        for eid, cnt in enumerate(counts):
            if cnt > 0:
                parts.append(F.linear(x_ref[cur:cur + cnt], w_ref[eid]).to(out_dt))
                cur += cnt
        y_used_ref = torch.cat(parts, dim=0)
        if extra_tail_rows > 0:
            y_ref = torch.cat([y_used_ref, torch.zeros(extra_tail_rows, N, dtype=out_dt)], dim=0)
        else:
            y_ref = y_used_ref
    else:
        y_ref = torch.zeros(M, N, dtype=out_dt)
    if (need_a or need_b) and M_used > 0 and K > 0 and N > 0:
        # Differentiate only the active prefix to test backward tail-zeroing too.
        (y_ref[:M_used].float() * g_out[:M_used].float()).sum().backward()

    if flip_a and M > 0:
        x_leaf = x_base.flip(0).detach().clone().requires_grad_(need_a)
        x_t = x_leaf.flip(0)
    else:
        x_leaf = x_base.detach().clone().requires_grad_(need_a)
        x_t = x_leaf
    w_t = w_ref.detach().clone().requires_grad_(need_b)
    b_t = w_t.transpose(-2, -1)
    if contig_b:
        b_t = b_t.contiguous()
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0)

    y_t = triton_grouped_mm(x_t, b_t, offs=offs, out_dtype=out_dt)
    assert y_t.shape == (M, N) and y_t.dtype == out_dt, f"shape/dtype mismatch: {y_t.shape}/{y_t.dtype}"
    if need_a or need_b:
        if M_used > 0:
            (y_t[:M_used].float() * g_out[:M_used].float()).sum().backward()
        else:
            (y_t.float() * g_out.float()).sum().backward()

    if M_used > 0 and K > 0 and N > 0:
        assert torch.allclose(y_t[:M_used].float(), y_ref[:M_used].float(), rtol=tol, atol=tol), (
            f"forward diff={(y_t[:M_used].float() - y_ref[:M_used].float()).abs().max().item()}"
        )
    if extra_tail_rows > 0:
        assert torch.all(y_t[M_used:] == 0), "trailing unowned forward rows must be exact 0.0"
    elif M_used == 0 or K == 0 or N == 0:
        assert torch.all(y_t == 0)

    if need_a:
        assert x_leaf.grad is not None and x_leaf.grad.dtype == dtype
        assert torch.isfinite(x_leaf.grad).all(), "non-finite dA"
        expected_dx = x_ref.grad.flip(0) if (flip_a and M_used > 0 and x_ref.grad is not None) else x_ref.grad
        if M_used > 0 and K > 0 and N > 0:
            assert torch.allclose(x_leaf.grad.float(), expected_dx.float(), rtol=tol, atol=tol), (
                f"dA diff={(x_leaf.grad.float() - expected_dx.float()).abs().max().item()}"
            )
            if extra_tail_rows > 0 and not flip_a:
                assert torch.all(x_leaf.grad[M_used:] == 0), "trailing dA rows must be exact 0.0"
        else:
            assert torch.all(x_leaf.grad == 0)
    else:
        assert x_leaf.grad is None

    if need_b:
        assert w_t.grad is not None and w_t.grad.dtype == dtype
        assert torch.isfinite(w_t.grad).all(), "non-finite dB"
        for eid, cnt in enumerate(counts):
            if cnt == 0 or K == 0 or N == 0:
                assert torch.all(w_t.grad[eid] == 0), f"non-zero grad leaked into empty expert {eid}"
            else:
                assert torch.allclose(w_t.grad[eid].float(), w_ref.grad[eid].float(), rtol=tol, atol=tol), (
                    f"dB[{eid}] diff={(w_t.grad[eid].float() - w_ref.grad[eid].float()).abs().max().item()}"
                )
    else:
        assert w_t.grad is None


# 1. Comprehensive Triton kernel matrix across float32 and float16.
for dtype, tol in [(torch.float32, 1e-4), (torch.float16, 3e-2)]:
    check_grouped_mm_case(dtype, tol, [5, 0, 17, 10], 32, 48, contig_b=False)
    check_grouped_mm_case(dtype, tol, [0, 7, 0, 19, 0], 24, 28, contig_b=False)
    check_grouped_mm_case(dtype, tol, [3, 18, 1], 40, 20, contig_b=True)
    check_grouped_mm_case(dtype, tol, [33], 32, 32, contig_b=False)
    check_grouped_mm_case(dtype, tol, [32, 16], 32, 32, contig_b=False)
    check_grouped_mm_case(dtype, tol, [5, 0, 17], 32, 32, flip_a=True)
    check_grouped_mm_case(dtype, tol, [5, 0, 17], 32, 32, out_dtype=torch.float32)
    check_grouped_mm_case(dtype, tol, [5, 0, 17], 32, 32, need_a=True, need_b=False)
    check_grouped_mm_case(dtype, tol, [5, 0, 17], 32, 32, need_a=False, need_b=True)
    check_grouped_mm_case(dtype, tol, [5, 0, 17], 32, 32, need_a=False, need_b=False)
    check_grouped_mm_case(dtype, tol, [0, 0, 0], 16, 16)
    check_grouped_mm_case(dtype, tol, [4, 2], 0, 16)
    check_grouped_mm_case(dtype, tol, [4, 2], 16, 0)
    # Partial offs (offs[-1] < M_total) and all-zero offs with M_total > 0.
    check_grouped_mm_case(dtype, tol, [2, 0, 3], 16, 16, extra_tail_rows=7)
    check_grouped_mm_case(dtype, tol, [0, 0, 0], 16, 16, extra_tail_rows=10)

# 2. Regression: FP32 upstream grad_out with magnitude > FP16 max (100000.0) on FP16 inputs
#    with small weights/activations must stay finite (no pre-matmul downcast overflow to inf).
torch.manual_seed(9)
a_fp16 = (torch.ones(4, 16, dtype=torch.float16) * 1e-3).requires_grad_(True)
w_fp16 = (torch.ones(2, 16, 16, dtype=torch.float16) * 1e-3).requires_grad_(True)
offs_2 = torch.tensor([2, 4], dtype=torch.int32)
y_fp32 = triton_grouped_mm(a_fp16, w_fp16.transpose(-2, -1), offs=offs_2, out_dtype=torch.float32)
y_fp32.backward(torch.full_like(y_fp32, 100000.0))
assert torch.isfinite(a_fp16.grad).all() and torch.isfinite(w_fp16.grad).all()
assert torch.allclose(a_fp16.grad.float(), torch.full((4, 16), 1600.0), rtol=2e-2, atol=2.0)
assert torch.allclose(w_fp16.grad.float(), torch.full((2, 16, 16), 200.0), rtol=2e-2, atol=1.0)

# 3. Public offs range/monotonicity validation (before int32 cast).
a_val = torch.randn(8, 16, dtype=torch.float32)
b_val = torch.randn(3, 16, 16, dtype=torch.float32)
for bad_offs in [
    torch.tensor([-1, 4, 8], dtype=torch.int32),
    torch.tensor([5, 3, 8], dtype=torch.int32),
    torch.tensor([2, 4, 9], dtype=torch.int32),
    torch.tensor([2, 4, 1 << 35], dtype=torch.int64),
]:
    try:
        triton_grouped_mm(a_val, b_val, offs=bad_offs)
    except ValueError:
        pass
    else:
        raise AssertionError(f"Expected ValueError for bad offs={bad_offs.tolist()}")

# 3b. Persistent grid-stride dW verification: 16 tiles (E=4, 2x2 K/N tiles) on 2 CTAs
#     forces every CTA to iterate 8 times across empty and uneven-boundary experts.
with mock.patch.object(tgg, "_MAX_DW_GRID_X", 2):
    check_grouped_mm_case(torch.float32, 1e-4, [0, 7, 6, 7], 70, 70)

# 4. Unpadded grouped_moe_mlp_forward (requires_padding=False) with REAL Triton kernels
#    in SparseMoeBlock (top-1, top-3, all-uncond -> 4 empty experts verified exact zero).
for top_k, labels_vals in [
    (1, [0, 1, 2, 1000]),
    (3, [0, 1, 2, 1000]),
    (1, [1000, 1000, 1000, 1000]),
]:
    torch.manual_seed(77 + top_k)
    block_ref = SparseMoeBlock(
        num_routed_experts=4,
        hidden_size=24,
        moe_intermediate_size=48,
        shared_expert_intermediate_size=48,
        top_k=top_k,
        use_shared_expert=True,
        use_uncond_expert=True,
        router_weight_mode="identity",
        routing_contrastive_lam=0.0,
    ).train()
    block_tri = copy.deepcopy(block_ref)
    x_ref = torch.randn(4, 12, 24, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    labels = torch.tensor(labels_vals, dtype=torch.long)
    grad_out = torch.randn_like(x_ref)

    with torch.no_grad():
        _, ei_check, _ = block_ref.compute_router(x_ref, labels)
    used_eids = set(ei_check.reshape(-1).tolist())
    empty_eids = {e for e in range(block_ref.num_experts) if e not in used_eids}
    if labels_vals == [1000, 1000, 1000, 1000]:
        assert empty_eids == {0, 1, 2, 3}

    with mgg.moe_grouped_gemm_override(False):
        y_ref, _ = block_ref(x_ref, labels)
    (y_ref * grad_out).sum().backward()

    rw, ei, _ = block_tri.compute_router(x_tri, labels)
    flat_out = mgg.grouped_moe_mlp_forward(
        block_tri.experts,
        x_tri.view(-1, 24),
        ei.view(-1, top_k),
        rw.view(-1, top_k),
        top_k=top_k,
        grouped_mm_fn=triton_grouped_mm_unchecked,
        pass_out_dtype=True,
        contiguous_b=False,
        align=1,
        requires_padding=False,
        compute_dtype=torch.float32,
    )
    y_tri = flat_out.view(4, 12, 24) + block_tri.shared_expert(x_tri)
    (y_tri * grad_out).sum().backward()

    assert torch.allclose(y_tri, y_ref, rtol=1e-4, atol=1e-4)
    assert torch.allclose(x_tri.grad, x_ref.grad, rtol=1e-4, atol=1e-4)
    for (name, p_ref), (_, p_tri) in zip(block_ref.named_parameters(), block_tri.named_parameters()):
        if p_ref.grad is not None:
            assert p_tri.grad is not None, f"missing grad on {name}"
            assert torch.allclose(p_tri.grad, p_ref.grad, rtol=1e-4, atol=1e-4), (
                f"grad mismatch on {name}: max={(p_tri.grad - p_ref.grad).abs().max().item()}"
            )
        else:
            assert p_tri.grad is None, f"unexpected grad on unused {name}"
        if name.startswith("experts.") and int(name.split(".")[1]) in empty_eids:
            assert p_tri.grad is not None and torch.all(p_tri.grad == 0), f"DDP exact zero grad failed on empty {name}"

# 5. End-to-end ProMoE_TC_B_clean_route_corr_router training step parity using real
#    unpadded Triton kernels (student + teacher + reference velocity passes).
torch.manual_seed(17)
m_ref = h.perturb_correctors(
    h.perturb(h.build_clean_corr(align_lam=5e-4, teacher_input="estimated", align_detach_base=True))
).train()
m_tri = copy.deepcopy(m_ref)
z = torch.randn(4, 4, 1, 8, 8)
noise = torch.randn_like(z)
sigma = torch.linspace(0.2, 0.8, 4).view(4, 1, 1, 1)
t = sigma.reshape(-1) * 1000.0
y = torch.tensor([0, 1, 2, 1000])
noised = (1.0 - sigma.view(4, 1, 1, 1, 1)) * z + sigma.view(4, 1, 1, 1, 1) * noise

with mgg.moe_grouped_gemm_override(False):
    out_ref = m_ref(
        noised, t, y,
        clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
        corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(5),
    )
    pred_ref, _ = out_ref.chunk(2, dim=1)
    loss_ref = (pred_ref.unsqueeze(2) - (noise - z)).square().mean()
    loss_ref.backward()

tri_calls = {"n": 0}
def _triton_fp32_counted(a, b, offs=None, out_dtype=None):
    tri_calls["n"] += 1
    return triton_grouped_mm_unchecked(a, b, offs=offs, out_dtype=out_dtype)

fake_cap = mgg.GroupedMmCapability(
    supported=True,
    op=_triton_fp32_counted,
    pass_out_dtype=True,
    contiguous_b=False,
    align=1,
    requires_padding=False,
    backend="triton",
)
orig_fwd = mgg.grouped_moe_mlp_forward
def _fp32_grouped_fwd(*args, **kwargs):
    kwargs["compute_dtype"] = torch.float32
    return orig_fwd(*args, **kwargs)

with (
    mock.patch("models.models_ProMoE_TC.can_use_grouped_gemm", return_value=(True, fake_cap)),
    mock.patch("models.models_ProMoE_TC.grouped_moe_mlp_forward", side_effect=_fp32_grouped_fwd),
):
    out_tri = m_tri(
        noised, t, y,
        clean_route_z=z, clean_route_noise=noise, clean_route_sigma=sigma,
        corr_router_sigma=sigma, corr_router_generator=torch.Generator().manual_seed(5),
    )
    pred_tri, _ = out_tri.chunk(2, dim=1)
    loss_tri = (pred_tri.unsqueeze(2) - (noise - z)).square().mean()
    loss_tri.backward()

assert tri_calls["n"] > 0
assert torch.allclose(loss_tri, loss_ref, rtol=1e-4, atol=1e-4)
for (name, p_ref), (_, p_tri) in zip(m_ref.named_parameters(), m_tri.named_parameters()):
    if p_ref.requires_grad and "experts." in name:
        assert p_tri.grad is not None and torch.isfinite(p_tri.grad).all(), f"bad grad on {name}"
        if p_ref.grad is not None:
            assert torch.allclose(p_tri.grad, p_ref.grad, rtol=1e-3, atol=1e-3), (
                f"clean_corr grad mismatch on {name}: max={(p_tri.grad - p_ref.grad).abs().max().item()}"
            )

print("TRITON_INTERPRET_ALL_PASSED")
"""


def _make_ast_source(
    fn,
    signature,
    constexprs,
    divisibility_indices,
    equal_to_1_indices,
    *,
    ast_source_cls=None,
    attrs_descriptor_cls="auto",
):
    """Build a Triton ASTSource compatible with both Triton 3.2 and Triton 3.3-3.5+."""
    if ast_source_cls is None:
        from triton.compiler import ASTSource

        ast_source_cls = ASTSource

    if attrs_descriptor_cls == "auto":
        try:
            from triton.backends.compiler import AttrsDescriptor
        except ImportError:
            AttrsDescriptor = None
    else:
        AttrsDescriptor = attrs_descriptor_cls

    init_params = inspect.signature(ast_source_cls.__init__).parameters
    const_kw = "constexprs" if "constexprs" in init_params else "constants"

    if AttrsDescriptor is not None:
        return ast_source_cls(
            fn=fn,
            signature=signature,
            **{const_kw: constexprs},
            attrs=AttrsDescriptor.from_dict(
                {
                    "arg_properties": {
                        "tt.divisibility": tuple(divisibility_indices),
                        "tt.equal_to": tuple(equal_to_1_indices),
                    },
                    "cls": "AttrsDescriptor",
                }
            ),
        )

    # Triton 3.3-3.5+: AttrsDescriptor and tt.equal_to were removed; == 1 specialization
    # is expressed by placing 1 in constexprs and setting signature[name] = "constexpr"
    # in fn.arg_names order.
    eq1_set = set(equal_to_1_indices)
    full_signature = {}
    merged_constexprs = {}
    for idx, name in enumerate(fn.arg_names):
        if idx in eq1_set:
            full_signature[name] = "constexpr"
            merged_constexprs[name] = 1
        elif name in constexprs:
            full_signature[name] = "constexpr"
            merged_constexprs[name] = constexprs[name]
        else:
            full_signature[name] = signature[name]
    attrs_dict = {
        (idx,): [["tt.divisibility", 16]]
        for idx in divisibility_indices
        if idx not in eq1_set
    }
    return ast_source_cls(
        fn=fn,
        signature=full_signature,
        **{const_kw: merged_constexprs},
        attrs=attrs_dict,
    )


def _find_ptxas() -> str:
    try:
        from triton.backends.nvidia.compiler import path_to_ptxas

        candidate = path_to_ptxas()
        if isinstance(candidate, tuple):
            candidate = candidate[0]
        if candidate and os.path.exists(candidate):
            return candidate
    except Exception:
        pass
    try:
        import triton

        candidate = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")
        if os.path.exists(candidate):
            return candidate
    except Exception:
        pass
    which = shutil.which("ptxas")
    if which:
        return which
    return ""


def _assert_zero_ptxas_spills(
    test_case: unittest.TestCase,
    ptx: str,
    sm: int,
    label: str,
    *,
    output: str | None = None,
    enable_fp_fusion: bool = True,
) -> None:
    """Check ptxas diagnostics, assembling PTX when the compiler log is unavailable."""
    arch = "sm_90a" if sm == 90 else f"sm_{sm}"
    if output is None:
        ptxas = _find_ptxas()
        test_case.assertTrue(ptxas, msg=f"{label}: ptxas binary not found for spill verification")
        line_info = [] if os.environ.get("TRITON_DISABLE_LINE_INFO") else ["-lineinfo"]
        fmad = [] if enable_fp_fusion else ["--fmad=false"]
        opt_level = ["--opt-level", "0"] if os.environ.get("DISABLE_PTXAS_OPT", "0") == "1" else []
        with tempfile.TemporaryDirectory() as tmpdir:
            ptx_path = os.path.join(tmpdir, "kernel.ptx")
            cubin_path = os.path.join(tmpdir, "kernel.cubin")
            with open(ptx_path, "w", encoding="utf-8") as fh:
                fh.write(ptx)
            proc = subprocess.run(
                [ptxas, *line_info, *fmad, "-v", *opt_level, f"--gpu-name={arch}", ptx_path, "-o", cubin_path],
                capture_output=True,
                text=True,
                timeout=60,
            )
            output = f"{proc.stdout}\n{proc.stderr}"
            test_case.assertEqual(
                proc.returncode,
                0,
                msg=f"{label} ({arch}) ptxas -v failed:\n{output}",
            )
    spill_summaries = re.findall(
        r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads",
        output,
    )
    test_case.assertTrue(
        spill_summaries,
        msg=f"{label} ({arch}) ptxas -v output missing spill summary:\n{output}",
    )
    for summary in spill_summaries:
        stack_b, spill_st, spill_ld = map(int, summary)
        test_case.assertEqual(
            (stack_b, spill_st, spill_ld),
            (0, 0, 0),
            msg=f"{label} ({arch}) had ptxas register spills: stack={stack_b}B store={spill_st}B load={spill_ld}B",
        )


def _assert_stride_arg_step_uses_i64(
    test_case: unittest.TestCase,
    ttir: str,
    arg_idx: int,
    step_const: int,
    label: str,
) -> None:
    """Verify TTIR promotes dynamic i32 ``%arg{arg_idx}`` to i64, computes its
    ``step_const`` stride step in i64, and preserves i64 width across EVERY
    reachable SSA dataflow path into ``tt.addptr`` without truncation.
    """
    # 0. Global kernel invariants:
    #    (a) EVERY data-tensor tt.addptr (!tt.ptr<bf16|f16|f32|f64>) must use an i64 /
    #        tensor<...xi64> offset regardless of control flow (scf.if/scf.for/scf.yield).
    #    (b) ZERO arith.trunci instructions may appear anywhere in the kernel TTIR
    #        (precluding i64 -> i32 -> i64 truncate-and-reextend bugs through any op).
    bad_global_data_addptr = []
    bad_global_trunci = []
    for line in ttir.splitlines():
        if re.search(r"\barith\.trunci\b", line):
            bad_global_trunci.append(line.strip())
        if "tt.addptr" in line and re.search(r"!tt\.ptr<(?:bf16|f16|f32|f64)>", line):
            if not re.search(
                r"\btt\.addptr\s+[^,\n]+,\s*[^:\n]+:\s*[^,\n]+,\s*(?:i64\b|tensor<[^>]*xi64>)",
                line,
            ):
                bad_global_data_addptr.append(line.strip())
    test_case.assertEqual(
        bad_global_data_addptr,
        [],
        msg=f"{label}: found non-i64 offset on data-pointer tt.addptr: {bad_global_data_addptr}",
    )
    test_case.assertEqual(
        bad_global_trunci,
        [],
        msg=f"{label}: found integer truncation (arith.trunci) in kernel TTIR: {bad_global_trunci}",
    )

    arg_sym = f"%arg{arg_idx}"
    # 1. Must never multiply or left-shift the raw i32 stride argument in 32-bit arithmetic.
    bad_i32 = re.findall(
        rf"arith\.(?:muli|shli)\s+(?:{re.escape(arg_sym)}(?!\w)\s*,|[^,\n]+,\s*{re.escape(arg_sym)}(?!\w))[^\n]*:\s*i32\b",
        ttir,
    )
    test_case.assertEqual(bad_i32, [], msg=f"{label} ({arg_sym}) had i32 step arithmetic: {bad_i32}")

    # 2. Must sign-extend %arg{arg_idx} to i64.
    ext_matches = re.findall(
        rf"(%\w+)\s*=\s*arith\.extsi\s+{re.escape(arg_sym)}(?!\w)\s*:\s*i32\s+to\s+i64\b",
        ttir,
    )
    test_case.assertTrue(ext_matches, msg=f"{label} ({arg_sym}) missing i32->i64 extsi in TTIR")

    # 3. Must compute the step_const stride increment in i64 (muli by %c{step}_i64, or
    #    equivalent power-of-2 shli by %c{log2}_i64 if canonicalized).
    c_sym = f"%c{step_const}_i64"
    shift_sym = (
        f"%c{step_const.bit_length() - 1}_i64"
        if step_const > 0 and (step_const & (step_const - 1)) == 0
        else None
    )
    step_vals = []
    for ext in ext_matches:
        step_vals.extend(
            re.findall(
                rf"(%\w+)\s*=\s*arith\.muli\s+(?:{re.escape(ext)}(?!\w)\s*,\s*{re.escape(c_sym)}(?!\w)|{re.escape(c_sym)}(?!\w)\s*,\s*{re.escape(ext)}(?!\w))\s*:\s*i64\b",
                ttir,
            )
        )
        if shift_sym is not None:
            step_vals.extend(
                re.findall(
                    rf"(%\w+)\s*=\s*arith\.shli\s+{re.escape(ext)}(?!\w)\s*,\s*{re.escape(shift_sym)}(?!\w)\s*:\s*i64\b",
                    ttir,
                )
            )
    test_case.assertTrue(
        step_vals,
        msg=f"{label} ({arg_sym} -> {ext_matches}) missing i64 step multiply by {c_sym} in TTIR",
    )

    # 4. Follow ALL forward SSA dataflow paths from step_vals:
    #    - Reject any arith.trunci or narrowing to i8/i16/i32 on ANY reachable SSA value.
    #    - Propagate through ANY SSA-defining op (splat/broadcast/expand_dims/select/addi/etc.)
    #      and loop iter_args bindings (excluding pointer-valued tt.addptr and boolean cmpi).
    #    - Reject ANY reachable tt.addptr offset use that is not i64 / tensor<...xi64>,
    #      and require at least one reachable i64 offset to feed tt.addptr.
    lines = ttir.splitlines()
    reachable = set(step_vals)
    queue = list(step_vals)
    trunc_hits = []
    bad_addptr_hits = []
    reached_i64_addptr = False

    while queue:
        sym = queue.pop(0)
        sym_pat = rf"{re.escape(sym)}(?!\w)"
        for line in lines:
            if not re.search(sym_pat, line):
                continue
            eq_idx = line.find("=")
            rhs = line[eq_idx + 1 :] if eq_idx != -1 else line
            if not re.search(sym_pat, rhs):
                continue

            if re.search(rf"\barith\.trunci\b[^\n]*{sym_pat}", rhs):
                trunc_hits.append(line.strip())
                continue

            if re.search(rf"\btt\.addptr\s+[^,\n]+,\s*{sym_pat}", rhs):
                if re.search(
                    rf"\btt\.addptr\s+[^,\n]+,\s*{sym_pat}\s*:\s*[^,\n]+,\s*(?:i64\b|tensor<[^>]*xi64>)",
                    rhs,
                ):
                    reached_i64_addptr = True
                else:
                    bad_addptr_hits.append(line.strip())
                continue

            for alias in re.findall(rf"(%\w+)\s*=\s*{sym_pat}", rhs):
                if alias not in reachable:
                    reachable.add(alias)
                    queue.append(alias)

            if re.search(r"\b(?:tt\.addptr|arith\.cmpi)\b", rhs):
                continue
            m_def = re.match(r"^\s*(%\w+)\s*=", line)
            if m_def is not None:
                lhs = m_def.group(1)
                if re.search(r"(?:->|to)\s*(?:i(?:8|16|32)\b|tensor<[^>]*xi(?:8|16|32)>)", rhs):
                    trunc_hits.append(line.strip())
                    continue
                if lhs not in reachable:
                    reachable.add(lhs)
                    queue.append(lhs)

    test_case.assertEqual(
        trunc_hits,
        [],
        msg=f"{label} ({arg_sym}) narrowed/truncated i64 stride step on a reachable path: {trunc_hits}",
    )
    test_case.assertEqual(
        bad_addptr_hits,
        [],
        msg=f"{label} ({arg_sym}) passed non-i64 stride step offset to tt.addptr: {bad_addptr_hits}",
    )
    test_case.assertTrue(
        reached_i64_addptr,
        msg=f"{label} ({arg_sym} -> {sorted(reachable)}) never reached tt.addptr with an i64 offset in TTIR",
    )


def _run_offline_compilation_assertions(test_case: unittest.TestCase) -> None:
    from triton.backends.compiler import GPUTarget
    from triton.compiler import compile as triton_compile

    sig_2d_3d_bf16 = {
        "a_ptr": "*bf16",
        "b_ptr": "*bf16",
        "c_ptr": "*bf16",
        "offs_ptr": "*i32",
        "num_experts": "i32",
        "M": "i32",
        "N": "i32",
        "K": "i32",
        "stride_am": "i32",
        "stride_ak": "i32",
        "stride_be": "i32",
        "stride_bk": "i32",
        "stride_bn": "i32",
        "stride_cm": "i32",
        "stride_cn": "i32",
    }
    for sm in (80, 90):
        for bm, bn, bk, nw, ns, ek, en in [
            (128, 128, 32, 8, 3, True, True),
            (64, 128, 32, 4, 4, True, True),
            (64, 64, 32, 4, 4, False, False),
        ]:
            with test_case.subTest(kernel="2d_3d", sm=sm, tile=(bm, bn, bk), even=(ek, en)):
                src = _make_ast_source(
                    tgg._grouped_gemm_2d_3d_kernel,
                    sig_2d_3d_bf16,
                    {
                        "BLOCK_M": bm,
                        "BLOCK_N": bn,
                        "BLOCK_K": bk,
                        "GROUP_SIZE_M": 8,
                        "EVEN_K": ek,
                        "EVEN_N": en,
                        "INPUT_PRECISION": "ieee",
                    },
                    divisibility_indices=(0, 1, 2, 8, 12, 13),
                    equal_to_1_indices=(9, 11, 14),
                )
                comp = triton_compile(
                    src,
                    target=GPUTarget("cuda", sm, 32),
                    options={"num_warps": nw, "num_stages": ns},
                )
                ptx = comp.asm["ptx"]
                test_case.assertIn("cubin", comp.asm)
                test_case.assertGreater(len(comp.asm["cubin"]), 0)
                mma_hits = len(re.findall(r"mma\.sync\.aligned\..*bf16|wgmma\.mma_async", ptx))
                spill_hits = len(re.findall(r"\.local\s+\.align", ptx))
                test_case.assertGreater(mma_hits, 0)
                test_case.assertEqual(spill_hits, 0)
                _assert_zero_ptxas_spills(test_case, ptx, sm, f"2d_3d({bm},{bn},{bk},nw={nw},ns={ns})")
                if ek and en:
                    test_case.assertGreater(len(re.findall(r"cp\.async", ptx)), 0)

    sig_dw_bf16 = {
        "a_ptr": "*bf16",
        "dy_ptr": "*bf16",
        "db_ptr": "*bf16",
        "offs_ptr": "*i32",
        "num_experts": "i32",
        "M": "i32",
        "K": "i32",
        "N": "i32",
        "stride_am": "i32",
        "stride_ak": "i32",
        "stride_dym": "i32",
        "stride_dyn": "i32",
        "stride_dbe": "i32",
        "stride_dbk": "i32",
        "stride_dbn": "i32",
    }
    for sm in (80, 90):
        for bk, bn, bm, nw, ns, ekn in [
            (64, 128, 32, 8, 4, True),
            (128, 64, 32, 8, 4, True),
            (64, 64, 32, 4, 4, False),
        ]:
            with test_case.subTest(kernel="dw", sm=sm, tile=(bk, bn, bm), even=ekn):
                src = _make_ast_source(
                    tgg._grouped_gemm_dw_kernel,
                    sig_dw_bf16,
                    {
                        "BLOCK_K": bk,
                        "BLOCK_N": bn,
                        "BLOCK_M": bm,
                        "GROUP_SIZE_K": 8,
                        "EVEN_KN": ekn,
                        "INPUT_PRECISION": "ieee",
                    },
                    divisibility_indices=(0, 1, 2, 8, 10, 14),
                    equal_to_1_indices=(9, 11, 13),
                )
                comp = triton_compile(
                    src,
                    target=GPUTarget("cuda", sm, 32),
                    options={"num_warps": nw, "num_stages": ns},
                )
                ptx = comp.asm["ptx"]
                test_case.assertIn("cubin", comp.asm)
                test_case.assertGreater(len(comp.asm["cubin"]), 0)
                mma_hits = len(re.findall(r"mma\.sync\.aligned\..*bf16|wgmma\.mma_async", ptx))
                spill_hits = len(re.findall(r"\.local\s+\.align", ptx))
                test_case.assertGreater(mma_hits, 0)
                test_case.assertEqual(spill_hits, 0)
                _assert_zero_ptxas_spills(test_case, ptx, sm, f"dw({bk},{bn},{bm},nw={nw},ns={ns})")
                if ekn:
                    test_case.assertGreater(len(re.findall(r"cp\.async", ptx)), 0)

    # Dynamic non-1 i32 stride audit: compile BOTH kernels with ALL strides dynamic i32
    # (no equal_to_1 specialization) and verify every loop-step stride multiply stays i64
    # all the way into tt.addptr.
    src_2d_dyn = _make_ast_source(
        tgg._grouped_gemm_2d_3d_kernel,
        sig_2d_3d_bf16,
        {
            "BLOCK_M": 64,
            "BLOCK_N": 64,
            "BLOCK_K": 32,
            "GROUP_SIZE_M": 8,
            "EVEN_K": True,
            "EVEN_N": False,
            "INPUT_PRECISION": "ieee",
        },
        divisibility_indices=(),
        equal_to_1_indices=(),
    )
    comp_2d_dyn = triton_compile(
        src_2d_dyn,
        target=GPUTarget("cuda", 80, 32),
        options={"num_warps": 4, "num_stages": 3},
    )
    ttir_2d_dyn = comp_2d_dyn.asm["ttir"]
    _assert_stride_arg_step_uses_i64(
        test_case,
        ttir_2d_dyn,
        tgg._grouped_gemm_2d_3d_kernel.arg_names.index("stride_ak"),
        32,
        "2d_3d.stride_ak",
    )
    _assert_stride_arg_step_uses_i64(
        test_case,
        ttir_2d_dyn,
        tgg._grouped_gemm_2d_3d_kernel.arg_names.index("stride_bk"),
        32,
        "2d_3d.stride_bk",
    )

    src_dw_dyn = _make_ast_source(
        tgg._grouped_gemm_dw_kernel,
        sig_dw_bf16,
        {
            "BLOCK_K": 64,
            "BLOCK_N": 64,
            "BLOCK_M": 32,
            "GROUP_SIZE_K": 8,
            "EVEN_KN": False,
            "INPUT_PRECISION": "ieee",
        },
        divisibility_indices=(),
        equal_to_1_indices=(),
    )
    comp_dw_dyn = triton_compile(
        src_dw_dyn,
        target=GPUTarget("cuda", 80, 32),
        options={"num_warps": 4, "num_stages": 3},
    )
    ttir_dw_dyn = comp_dw_dyn.asm["ttir"]
    _assert_stride_arg_step_uses_i64(
        test_case,
        ttir_dw_dyn,
        tgg._grouped_gemm_dw_kernel.arg_names.index("stride_am"),
        32,
        "dw.stride_am",
    )
    _assert_stride_arg_step_uses_i64(
        test_case,
        ttir_dw_dyn,
        tgg._grouped_gemm_dw_kernel.arg_names.index("stride_dym"),
        32,
        "dw.stride_dym",
    )

    # Verify FP32 input with INPUT_PRECISION="ieee" avoids TF32 MMA truncation on SM80.
    sig_2d_3d_fp32 = dict(sig_2d_3d_bf16)
    sig_2d_3d_fp32["a_ptr"] = "*fp32"
    sig_2d_3d_fp32["b_ptr"] = "*fp32"
    sig_2d_3d_fp32["c_ptr"] = "*fp32"
    src_fp32 = _make_ast_source(
        tgg._grouped_gemm_2d_3d_kernel,
        sig_2d_3d_fp32,
        {
            "BLOCK_M": 64,
            "BLOCK_N": 64,
            "BLOCK_K": 32,
            "GROUP_SIZE_M": 8,
            "EVEN_K": True,
            "EVEN_N": True,
            "INPUT_PRECISION": "ieee",
        },
        divisibility_indices=(0, 1, 2, 8, 12, 13),
        equal_to_1_indices=(9, 11, 14),
    )
    comp_fp32 = triton_compile(
        src_fp32,
        target=GPUTarget("cuda", 80, 32),
        options={"num_warps": 4, "num_stages": 3},
    )
    ptx_fp32 = comp_fp32.asm["ptx"]
    test_case.assertEqual(len(re.findall(r"mma\.sync\.aligned\..*tf32", ptx_fp32)), 0)
    test_case.assertGreater(len(re.findall(r"fma\.rn\.f32", ptx_fp32)), 0)


class TritonGroupedGemmTests(unittest.TestCase):
    def test_captured_ptxas_output_enforces_zero_spills(self):
        summary = "{} bytes stack frame, {} bytes spill stores, {} bytes spill loads"
        zero_spills = summary.format(0, 0, 0)
        nonzero_spills = summary.format(16, 12, 24)
        with mock.patch.object(subprocess, "run") as run:
            _assert_zero_ptxas_spills(self, "", 90, "captured", output=f"{zero_spills}\n{zero_spills}")
            with self.assertRaisesRegex(AssertionError, "register spills"):
                _assert_zero_ptxas_spills(self, "", 90, "captured", output=nonzero_spills)
            with self.assertRaisesRegex(AssertionError, "register spills"):
                _assert_zero_ptxas_spills(self, "", 90, "captured", output=f"{zero_spills}\n{nonzero_spills}")
            with self.assertRaisesRegex(AssertionError, "missing spill summary"):
                _assert_zero_ptxas_spills(self, "", 80, "captured", output="ptxas warning")
            run.assert_not_called()

    def test_input_validation_errors(self):
        if not tgg.is_triton_available():
            self.skipTest("Triton not installed")
        a = torch.randn(4, 16, dtype=torch.float32)
        b = torch.randn(2, 16, 32, dtype=torch.float32)
        offs = torch.tensor([2, 4], dtype=torch.int32)

        # Isolate TRITON_INTERPRET="0" so this test is independent of caller shell env.
        with mock.patch.dict(os.environ, {"TRITON_INTERPRET": "0"}):
            with self.assertRaisesRegex(ValueError, "CUDA tensors"):
                tgg.triton_grouped_mm(a, b, offs=offs)
            with self.assertRaisesRegex(ValueError, "2D"):
                tgg.triton_grouped_mm(a.unsqueeze(0), b, offs=offs)
            with self.assertRaisesRegex(ValueError, "3D"):
                tgg.triton_grouped_mm(a, b[0], offs=offs)
            with self.assertRaisesRegex(ValueError, "1D"):
                tgg.triton_grouped_mm(a, b, offs=offs.unsqueeze(0))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                tgg.triton_grouped_mm(a, torch.randn(2, 8, 32), offs=offs)
            with self.assertRaisesRegex(ValueError, "at least 1 expert"):
                tgg.triton_grouped_mm(a, torch.randn(0, 16, 32), offs=torch.empty(0, dtype=torch.int32))
            with self.assertRaisesRegex(ValueError, "num_experts"):
                tgg.triton_grouped_mm(a, b, offs=torch.tensor([4], dtype=torch.int32))

    def test_pytorch_29_fp32_precision_and_triton_35_ast_source_adapter(self):
        # Verify _resolve_dot_input_precision reads PyTorch 2.9's matmul.fp32_precision
        # BEFORE touching deprecated allow_tf32 (which throws RuntimeError on mismatch).
        class _FakeMatmul29:
            def __init__(self, fp32_precision):
                self.fp32_precision = fp32_precision

            @property
            def allow_tf32(self):
                raise RuntimeError("legacy allow_tf32 must not be accessed when fp32_precision exists")

        with mock.patch.dict(os.environ, {"TRITON_INTERPRET": "0"}):
            with mock.patch.object(torch.backends.cuda, "matmul", _FakeMatmul29("tf32")):
                self.assertEqual(
                    tgg._resolve_dot_input_precision(torch.float32, torch.device("cuda", 0)),
                    "tf32",
                )
            with mock.patch.object(torch.backends.cuda, "matmul", _FakeMatmul29("ieee")):
                self.assertEqual(
                    tgg._resolve_dot_input_precision(torch.float32, torch.device("cuda", 0)),
                    "ieee",
                )
            with mock.patch.object(torch.backends.cuda, "matmul", _FakeMatmul29("tf32")):
                self.assertEqual(
                    tgg._resolve_dot_input_precision(torch.bfloat16, torch.device("cuda", 0)),
                    "ieee",
                )

        # Verify _make_ast_source Triton 3.3-3.5+ branch specializes equal_to_1 via constexprs
        # and signature="constexpr" in fn.arg_names order, without emitting tt.equal_to.
        class _FakeFn:
            arg_names = ["a_ptr", "stride_am", "stride_ak", "BLOCK_K"]

        class _FakeASTSource35:
            def __init__(self, fn, signature, constexprs=None, attrs=None):
                self.fn = fn
                self.signature = signature
                self.constexprs = constexprs
                self.attrs = attrs

        src35 = _make_ast_source(
            _FakeFn(),
            {"a_ptr": "*bf16", "stride_am": "i32", "stride_ak": "i32"},
            {"BLOCK_K": 32},
            divisibility_indices=(0, 1),
            equal_to_1_indices=(2,),
            ast_source_cls=_FakeASTSource35,
            attrs_descriptor_cls=None,
        )
        self.assertEqual(list(src35.signature.keys()), _FakeFn.arg_names)
        self.assertEqual(src35.signature["stride_ak"], "constexpr")
        self.assertEqual(src35.signature["BLOCK_K"], "constexpr")
        self.assertEqual(src35.constexprs, {"stride_ak": 1, "BLOCK_K": 32})
        self.assertEqual(src35.attrs, {(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]})

    def test_dw_grid_cap_and_ttir_truncation_detector(self):
        # 1. Verify _launch_dw caps grid-X <= _MAX_DW_GRID_X (<< CUDA 2^31-1 limit)
        #    even when total_programs > 2^31-1 (e.g. E=2^31, K=1, N=1 or (32769, 65535)).
        captured_grids = []

        class _FakeLauncher:
            def __getitem__(self, grid):
                captured_grids.append(grid)
                return lambda *args, **kwargs: None

        class _FakeTensorMeta:
            def __init__(self, shape, strides, dtype=torch.float32):
                self.shape = shape
                self._strides = strides
                self.dtype = dtype
                self.device = torch.device("cpu")

            def stride(self, dim):
                return self._strides[dim]

        a_meta = _FakeTensorMeta((4, 1), (1, 1))
        dy_meta = _FakeTensorMeta((4, 1), (1, 1))
        b_meta = _FakeTensorMeta((1 << 31, 1, 1), (1, 1, 1))
        offs_meta = torch.tensor([4], dtype=torch.int32)
        dummy_grad_b = torch.empty((1, 1, 1), dtype=torch.float32)

        with (
            mock.patch.object(tgg, "_grouped_gemm_dw_kernel", _FakeLauncher(), create=True),
            mock.patch.object(tgg, "_ensure_coalesced_2d", side_effect=lambda x: x),
            mock.patch.object(torch, "empty", return_value=dummy_grad_b),
        ):
            tgg._launch_dw(a_meta, dy_meta, offs_meta, like_b=b_meta, out_dtype=torch.float32)
        self.assertEqual(len(captured_grids), 1)
        self.assertEqual(len(captured_grids[0]), 1)
        self.assertGreaterEqual(captured_grids[0][0], 1)
        self.assertLessEqual(captured_grids[0][0], tgg._MAX_DW_GRID_X)
        self.assertLess(captured_grids[0][0], (1 << 31) - 1)

        # 2. Verify _assert_stride_arg_step_uses_i64 catches scalar, vector, dual-path
        #    (via arith.select + arith.trunci alongside a valid i64 path), and raw i32 mul.
        good_ttir = """
            %65 = arith.extsi %arg10 : i32 to i64
            %84 = arith.muli %65, %c32_i64 : i64
            %85 = tt.splat %84 : i64 -> tensor<32x64xi64>
            %115 = tt.addptr %arg17, %85 : tensor<32x64x!tt.ptr<bf16>>, tensor<32x64xi64>
        """
        _assert_stride_arg_step_uses_i64(self, good_ttir, 10, 32, "good")

        bad_scalar_trunc = """
            %65 = arith.extsi %arg10 : i32 to i64
            %84 = arith.muli %65, %c32_i64 : i64
            %84t = arith.trunci %84 : i64 to i32
            %85 = tt.splat %84t : i32 -> tensor<32x64xi32>
            %115 = tt.addptr %arg17, %85 : tensor<32x64x!tt.ptr<bf16>>, tensor<32x64xi32>
        """
        with self.assertRaises(AssertionError):
            _assert_stride_arg_step_uses_i64(self, bad_scalar_trunc, 10, 32, "bad_scalar_trunc")

        bad_vec_trunc = """
            %65 = arith.extsi %arg10 : i32 to i64
            %84 = arith.muli %65, %c32_i64 : i64
            %85 = tt.splat %84 : i64 -> tensor<32x64xi64>
            %86 = arith.trunci %85 : tensor<32x64xi64> to tensor<32x64xi32>
            %115 = tt.addptr %arg17, %86 : tensor<32x64x!tt.ptr<bf16>>, tensor<32x64xi32>
        """
        with self.assertRaises(AssertionError):
            _assert_stride_arg_step_uses_i64(self, bad_vec_trunc, 10, 32, "bad_vec_trunc")

        bad_select_dual_path = """
            %65 = arith.extsi %arg10 : i32 to i64
            %84 = arith.muli %65, %c32_i64 : i64
            %85 = tt.splat %84 : i64 -> tensor<32x64xi64>
            %115 = tt.addptr %arg17, %85 : tensor<32x64x!tt.ptr<bf16>>, tensor<32x64xi64>
            %86 = arith.select %cond, %84, %c0_i64 : i64
            %87 = arith.trunci %86 : i64 to i32
            %88 = tt.splat %87 : i32 -> tensor<32x64xi32>
            %116 = tt.addptr %arg18, %88 : tensor<32x64x!tt.ptr<bf16>>, tensor<32x64xi32>
        """
        with self.assertRaises(AssertionError):
            _assert_stride_arg_step_uses_i64(
                self, bad_select_dual_path, 10, 32, "bad_select_dual_path"
            )

        bad_scf_yield_dual_path = """
            %65 = arith.extsi %arg10 : i32 to i64
            %84 = arith.muli %65, %c32_i64 : i64
            %85 = tt.splat %84 : i64 -> tensor<32x64xi64>
            %115 = tt.addptr %arg17, %85 : tensor<32x64x!tt.ptr<bf16>>, tensor<32x64xi64>
            %86 = scf.if %cond -> (i64) {
                scf.yield %84 : i64
            } else {
                scf.yield %c0_i64 : i64
            }
            %87 = arith.trunci %86 : i64 to i32
            %88 = tt.splat %87 : i32 -> tensor<32x64xi32>
            %116 = tt.addptr %arg18, %88 : tensor<32x64x!tt.ptr<bf16>>, tensor<32x64xi32>
        """
        with self.assertRaises(AssertionError):
            _assert_stride_arg_step_uses_i64(
                self, bad_scf_yield_dual_path, 10, 32, "bad_scf_yield_dual_path"
            )

        bad_scf_yield_trunc_reextend = """
            %65 = arith.extsi %arg10 : i32 to i64
            %84 = arith.muli %65, %c32_i64 : i64
            %85 = tt.splat %84 : i64 -> tensor<32x64xi64>
            %115 = tt.addptr %arg17, %85 : tensor<32x64x!tt.ptr<bf16>>, tensor<32x64xi64>
            %86 = scf.if %cond -> (i64) {
                scf.yield %84 : i64
            } else {
                scf.yield %c0_i64 : i64
            }
            %87 = arith.trunci %86 : i64 to i32
            %88 = arith.extsi %87 : i32 to i64
            %89 = tt.splat %88 : i64 -> tensor<32x64xi64>
            %116 = tt.addptr %arg18, %89 : tensor<32x64x!tt.ptr<bf16>>, tensor<32x64xi64>
        """
        with self.assertRaises(AssertionError):
            _assert_stride_arg_step_uses_i64(
                self, bad_scf_yield_trunc_reextend, 10, 32, "bad_scf_yield_trunc_reextend"
            )

        bad_i32_mul = """
            %64 = arith.muli %arg10, %c32_i32 : i32
            %65 = arith.extsi %64 : i32 to i64
            %85 = tt.splat %65 : i64 -> tensor<32x64xi64>
            %115 = tt.addptr %arg17, %85 : tensor<32x64x!tt.ptr<bf16>>, tensor<32x64xi64>
        """
        with self.assertRaises(AssertionError):
            _assert_stride_arg_step_uses_i64(self, bad_i32_mul, 10, 32, "bad_i32_mul")

    def test_real_triton_kernels_forward_backward_and_sparse_moe_via_interpreter(self):
        if not tgg.is_triton_available():
            self.skipTest("Triton not installed")
        env = dict(os.environ)
        env["TRITON_INTERPRET"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-B", "-c", _INTERPRET_TEST_SCRIPT],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"TRITON_INTERPRET subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("TRITON_INTERPRET_ALL_PASSED", proc.stdout)

    def test_offline_sm80_and_sm90_ptx_cubin_compilation_zero_spills_i64_steps_and_ieee_fp32(self):
        if not tgg.is_triton_available():
            self.skipTest("Triton not installed")
        # If caller set TRITON_INTERPRET=1 before Python started, kernels are bound as
        # InterpretedFunction objects without cache_key; isolate in a TRITON_INTERPRET=0 subprocess.
        if (
            os.environ.get("TRITON_INTERPRET", "0").strip() == "1"
            or not hasattr(tgg._grouped_gemm_2d_3d_kernel, "cache_key")
        ):
            env = dict(os.environ)
            env["TRITON_INTERPRET"] = "0"
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "unittest",
                    "test.test_triton_grouped_gemm.TritonGroupedGemmTests."
                    "test_offline_sm80_and_sm90_ptx_cubin_compilation_zero_spills_i64_steps_and_ieee_fp32",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"Offline compile subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            return

        _run_offline_compilation_assertions(self)


if __name__ == "__main__":
    unittest.main()
