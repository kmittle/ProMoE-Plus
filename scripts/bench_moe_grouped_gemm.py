#!/usr/bin/env python
"""On-GPU correctness verification and latency benchmark for MoE Grouped GEMM.

Run on an A100 (SM80) or H800/H100 (SM90) GPU server to verify:
1. Strict BF16 forward + backward (y, dX, every dW and dBias, and exact zero
   gradients on actual BF16-routed zero-token experts) parity vs the legacy
   per-expert loop using scale-invariant relative L2, cosine similarity, and
   adaptive-atol checks across ProMoE-TC shapes, top-1/top-3, skewed routing,
   and all-uncond batches.
2. End-to-end CUDA-event forward and forward+backward latency comparing:
   - legacy per-expert loop,
   - custom Triton BF16 Grouped GEMM (unpadded),
   - PyTorch 2.9 CUTLASS ``torch._grouped_mm`` (on SM9x/SM10x, or opt-in on SM80).

Read-only diagnostic script: writes nothing to ``outputs/``.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
import torch.nn.functional as F

from models import moe_grouped_gemm as mgg
from models.models_ProMoE_TC import SparseMoeBlock
from models.triton_grouped_gemm import is_triton_available


@contextlib.contextmanager
def _temp_env(**updates: str | None):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _run_block_step(
    block: SparseMoeBlock,
    x: torch.Tensor,
    labels: torch.Tensor,
    grad_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, set[int]]:
    """Run one BF16-autocast forward+backward step and capture exact routed empty experts."""
    block.zero_grad(set_to_none=True)
    if x.grad is not None:
        x.grad = None

    captured_indices: list[torch.Tensor] = []
    orig_compute_router = block.compute_router

    def _wrapped_compute_router(*args, **kwargs):
        rw, ei, lb = orig_compute_router(*args, **kwargs)
        captured_indices.append(ei.detach())
        return rw, ei, lb

    block.compute_router = _wrapped_compute_router
    try:
        with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            y, _ = block(x, labels)
            # Normalize by token count (not numel) so dX/dW/dBias remain O(1),
            # preventing tiny gradients from hiding behind absolute tolerances.
            loss = (y.float() * grad_out.float()).sum() / max(x.shape[0] * x.shape[1], 1)
        loss.backward()
    finally:
        block.compute_router = orig_compute_router

    assert len(captured_indices) == 1, f"Expected 1 router call, got {len(captured_indices)}"
    used = set(captured_indices[0].reshape(-1).cpu().tolist())
    empty_experts = {eid for eid in range(block.num_experts) if eid not in used}
    return y.detach(), x.grad.detach(), empty_experts


def _check_tensor_parity(
    actual: torch.Tensor,
    ref: torch.Tensor,
    *,
    max_rel_l2: float = 2e-2,
    min_cos: float = 0.999,
    rtol: float = 3e-2,
    rel_atol: float = 2e-2,
) -> tuple[bool, float, float, float]:
    """Return ``(ok, max_abs_diff, rel_l2, cos_sim)`` with scale-invariant checks."""
    if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(ref).all()):
        return False, float("inf"), float("inf"), float("nan")
    act_f = actual.float()
    ref_f = ref.float()
    diff_f = act_f - ref_f
    max_abs = float(diff_f.abs().max().item())
    ref_norm = float(ref_f.norm().item())
    if ref_norm == 0.0:
        ok = bool(torch.all(act_f == 0))
        return ok, max_abs, 0.0 if ok else float("inf"), 1.0 if ok else 0.0

    rel_l2 = float(diff_f.norm().item()) / ref_norm
    act_norm = float(act_f.norm().item())
    if act_norm == 0.0:
        return False, max_abs, rel_l2, 0.0
    cos_sim = float(F.cosine_similarity(act_f.reshape(1, -1), ref_f.reshape(1, -1), eps=1e-12).item())
    adaptive_atol = max(1e-5, rel_atol * float(ref_f.abs().max().item()))
    ok = (
        rel_l2 <= max_rel_l2
        and cos_sim >= min_cos
        and torch.allclose(act_f, ref_f, rtol=rtol, atol=adaptive_atol)
    )
    return ok, max_abs, rel_l2, cos_sim


def verify_parity(device: torch.device, hidden_size: int, intermediate_size: int, batch_size: int, seq_len: int):
    print(
        f"\n=== Parity Check (Triton vs Legacy): H={hidden_size}, I={intermediate_size}, "
        f"B={batch_size}, S={seq_len} (tokens={batch_size * seq_len}) ==="
    )
    scenarios = [
        ("top1_mixed", 1, "mixed"),
        ("top3_mixed", 3, "mixed"),
        ("top1_all_uncond_12_empty", 1, "all_uncond"),
        ("top1_skewed_single_expert", 1, "skewed"),
    ]
    with _temp_env(
        **{
            mgg.ENV_MOE_GROUPED_GEMM_BACKEND: "triton",
            mgg.ENV_MOE_GROUPED_GEMM_ALLOW_SM80: None,
        }
    ):
        mgg.clear_capability_cache()
        cap = mgg.probe_grouped_mm_support(device, force=True)
        if not (cap.supported and cap.backend == "triton"):
            raise RuntimeError(
                f"Triton backend failed to activate during parity check: "
                f"supported={cap.supported}, backend={cap.backend!r}, reason={cap.reason}"
            )

        for name, top_k, mode in scenarios:
            torch.manual_seed(2026 + top_k)
            block_ref = SparseMoeBlock(
                num_routed_experts=12,
                hidden_size=hidden_size,
                moe_intermediate_size=intermediate_size,
                shared_expert_intermediate_size=intermediate_size,
                top_k=top_k,
                use_shared_expert=True,
                use_uncond_expert=True,
                router_weight_mode="identity",
                routing_contrastive_lam=0.0,
            ).to(device).train()
            if mode == "skewed":
                with torch.no_grad():
                    block_ref.cluster_centers.zero_()
                    block_ref.cluster_centers[0, 0] = 10.0
            block_tri = copy.deepcopy(block_ref)

            x_ref = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=torch.float32, requires_grad=True)
            if mode == "skewed":
                with torch.no_grad():
                    x_ref[:, :, 0] += 5.0
            x_tri = x_ref.detach().clone().requires_grad_(True)

            if mode == "all_uncond":
                labels = torch.full((batch_size,), 1000, device=device, dtype=torch.long)
            else:
                labels = torch.randint(0, 1000, (batch_size,), device=device, dtype=torch.long)
                labels[::10] = 1000
            grad_out = torch.randn_like(x_ref)

            with mgg.moe_grouped_gemm_override(False):
                y_ref, dx_ref, empty_ref = _run_block_step(block_ref, x_ref, labels, grad_out)

            with mgg.moe_grouped_gemm_override(True):
                y_tri, dx_tri, empty_tri = _run_block_step(block_tri, x_tri, labels, grad_out)

            if empty_ref != empty_tri:
                raise AssertionError(f"Routing mismatch on {name}: ref empty={empty_ref} vs tri empty={empty_tri}")

            y_ok, y_diff, y_rel, y_cos = _check_tensor_parity(y_tri, y_ref)
            dx_ok, dx_diff, dx_rel, dx_cos = _check_tensor_parity(dx_tri, dx_ref)

            max_dw_rel = 0.0
            min_dw_cos = 1.0
            active_expert_params_checked = 0
            all_param_grads_ok = True
            zero_leaks = 0
            failed_params: list[str] = []

            for (pname, p_ref), (_, p_tri) in zip(block_ref.named_parameters(), block_tri.named_parameters()):
                if p_ref.grad is None:
                    if p_tri.grad is not None and not bool(torch.all(p_tri.grad == 0)):
                        all_param_grads_ok = False
                        failed_params.append(f"{pname}(unexpected_grad)")
                    continue
                if p_tri.grad is None:
                    all_param_grads_ok = False
                    failed_params.append(f"{pname}(missing_grad)")
                    continue

                is_empty_expert = pname.startswith("experts.") and int(pname.split(".")[1]) in empty_ref
                if is_empty_expert:
                    if not bool(torch.all(p_tri.grad == 0)):
                        zero_leaks += 1
                        all_param_grads_ok = False
                        failed_params.append(f"{pname}(zero_leak)")
                    continue

                p_ok, _, p_rel, p_cos = _check_tensor_parity(p_tri.grad, p_ref.grad)
                max_dw_rel = max(max_dw_rel, p_rel)
                min_dw_cos = min(min_dw_cos, p_cos)
                if pname.startswith("experts.") and float(p_ref.grad.float().norm().item()) > 0.0:
                    active_expert_params_checked += 1
                if not p_ok:
                    all_param_grads_ok = False
                    failed_params.append(f"{pname}(rel={p_rel:.3e},cos={p_cos:.5f})")

            ok = (
                y_ok
                and dx_ok
                and all_param_grads_ok
                and zero_leaks == 0
                and active_expert_params_checked > 0
            )
            status = "PASS" if ok else "FAIL"
            print(
                f"  [{status}] {name:26s} | empty_E={len(empty_ref):2d} | "
                f"y(rel={y_rel:.2e},cos={y_cos:.5f}) "
                f"dX(rel={dx_rel:.2e},cos={dx_cos:.5f}) "
                f"dW(max_rel={max_dw_rel:.2e},min_cos={min_dw_cos:.5f}) "
                f"zero_leaks={zero_leaks}"
            )
            if not ok:
                raise AssertionError(
                    f"Parity failed on {name}: y_ok={y_ok}(diff={y_diff:.3e}), "
                    f"dx_ok={dx_ok}(diff={dx_diff:.3e}), active_checked={active_expert_params_checked}, "
                    f"failed_params={failed_params[:5]}"
                )


def _bench_cuda(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def benchmark_scale(
    device: torch.device,
    name: str,
    hidden_size: int,
    intermediate_size: int,
    batch_size: int,
    seq_len: int,
    warmup: int,
    iters: int,
    include_cutlass_fallback: bool,
):
    torch.manual_seed(0)
    block = SparseMoeBlock(
        num_routed_experts=12,
        hidden_size=hidden_size,
        moe_intermediate_size=intermediate_size,
        shared_expert_intermediate_size=intermediate_size,
        top_k=1,
        use_shared_expert=True,
        use_uncond_expert=True,
        router_weight_mode="identity",
        routing_contrastive_lam=0.0,
    ).to(device).train()
    x = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, 1000, (batch_size,), device=device, dtype=torch.long)
    labels[::10] = 1000
    grad_out = torch.randn_like(x)

    def _fwd_only():
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            block(x, labels)

    def _fwd_bwd():
        block.zero_grad(set_to_none=True)
        x.grad = None
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            y, _ = block(x, labels)
            loss = (y.float() * grad_out.float()).sum() / max(batch_size * seq_len, 1)
        loss.backward()

    with mgg.moe_grouped_gemm_override(False):
        leg_fwd = _bench_cuda(_fwd_only, warmup, iters)
        leg_fb = _bench_cuda(_fwd_bwd, warmup, iters)

    results = [("legacy", leg_fwd, leg_fb)]

    backends = ["triton"]
    major, _ = torch.cuda.get_device_capability(device)
    if major in (9, 10) or include_cutlass_fallback:
        backends.append("cutlass")

    for backend in backends:
        allow_sm80 = "1" if (backend == "cutlass" and include_cutlass_fallback) else None
        with _temp_env(
            **{
                mgg.ENV_MOE_GROUPED_GEMM_BACKEND: backend,
                mgg.ENV_MOE_GROUPED_GEMM_ALLOW_SM80: allow_sm80,
            }
        ):
            mgg.clear_capability_cache()
            cap = mgg.probe_grouped_mm_support(device, force=True)
            if not (cap.supported and cap.backend == backend):
                print(f"  [{name}] backend={backend} skipped: {cap.reason}")
                continue
            with mgg.moe_grouped_gemm_override(True):
                b_fwd = _bench_cuda(_fwd_only, warmup, iters)
                b_fb = _bench_cuda(_fwd_bwd, warmup, iters)
            results.append((backend, b_fwd, b_fb))

    print(f"\n=== Benchmark {name} (H={hidden_size}, I={intermediate_size}, B={batch_size}, S={seq_len}) ===")
    for bname, fwd_ms, fb_ms in results:
        print(
            f"  {bname:10s} | fwd={fwd_ms:7.3f} ms ({leg_fwd / fwd_ms:5.2f}x) | "
            f"fwd+bwd={fb_ms:7.3f} ms ({leg_fb / fb_ms:5.2f}x)"
        )


def main():
    parser = argparse.ArgumentParser(description="Verify and benchmark MoE Grouped GEMM on CUDA.")
    parser.add_argument("--batch-size", type=int, default=64, help="Per-GPU batch size (default: 64)")
    parser.add_argument("--seq-len", type=int, default=256, help="Tokens per image (default: 256)")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=30, help="Timed iterations")
    parser.add_argument(
        "--include-sm80-fallback",
        action="store_true",
        help="Also benchmark PyTorch 2.9 CUTLASS SM80 fallback for comparison",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU is required to run scripts/bench_moe_grouped_gemm.py", file=sys.stderr)
        sys.exit(1)

    device = torch.device("cuda", 0)
    major, minor = torch.cuda.get_device_capability(device)
    print(
        f"GPU: {torch.cuda.get_device_name(device)} (SM{major}{minor}), "
        f"PyTorch={torch.__version__}, Triton_available={is_triton_available()}"
    )

    with _temp_env(
        **{
            mgg.ENV_MOE_GROUPED_GEMM_BACKEND: None,
            mgg.ENV_MOE_GROUPED_GEMM_ALLOW_SM80: None,
        }
    ):
        mgg.clear_capability_cache()
        auto_cap = mgg.probe_grouped_mm_support(device, force=True)
    print(
        f"Auto backend selected: supported={auto_cap.supported} "
        f"backend={auto_cap.backend!r} reason={auto_cap.reason}"
    )

    # Parity verification on B-scale (representative smaller batch for speed + full width).
    verify_parity(
        device,
        hidden_size=768,
        intermediate_size=1536,
        batch_size=min(args.batch_size, 16),
        seq_len=args.seq_len,
    )

    # Full-scale benchmarks for ProMoE-TC B, L, and XL SparseMoeBlock.
    for scale_name, h_dim, i_dim in [
        ("ProMoE-TC-B", 768, 1536),
        ("ProMoE-TC-L", 1024, 2048),
        ("ProMoE-TC-XL", 1152, 2304),
    ]:
        benchmark_scale(
            device,
            scale_name,
            h_dim,
            i_dim,
            args.batch_size,
            args.seq_len,
            args.warmup,
            args.iters,
            args.include_sm80_fallback,
        )


if __name__ == "__main__":
    main()
