# GEMINI.md — ProMoE-Plus Project Context & Operating Rules

> **Scope & Size Note**: This file is the concise, always-loaded source of truth for Gemini / Antigravity sessions (kept well under the 24 KB per-file rule cap so it is never truncated, unlike the larger historical `AGENTS.md` / `CLAUDE.md`). Synced to branch `repa` after `58cfbcb` (2026-12-06). For encyclopedic historical variant details, consult `CLAUDE.md` and `doc/roadmap/design-todo.md` on demand.

---

## 1. Project Overview & Active Research Line

**ProMoE-Plus** extends **ProMoE** (ICLR 2026), a Mixture-of-Experts Diffusion Transformer (DiT + Rectified Flow, SD3-style continuous `logit_normal(0, 1)` timestep sampling) for ImageNet 256×256 class-conditional generation.

- **Base ProMoE-TC** (`models/models_ProMoE_TC.py`): Interleaved dense/MoE DiT blocks (`B`: depth 12 / 6 MoE blocks; `L`: depth 24 / 12 MoE blocks; `XL`: depth 28 / 14 MoE blocks). Each `SparseMoeBlock` has 12 routed experts (`top_k=1`, `router_weight_mode="identity"`), 1 shared expert (`use_shared_expert=True`), and 1 dedicated unconditional expert (`use_uncond_expert=True`, `UNCOND_LABEL = 1000`). Conditional tokens route by cosine similarity to learnable `cluster_centers` and train with per-block `routing_contrastive_loss` (`lam=1`, `tau=0.07`).
- **Active Mainline (since 2026-10-21)**: Cross-step **Routing Correction (`corr_router`) + Clean/Estimated-Route KL Distillation (`clean_route`)** in `models/models_ProMoE_TC_corr_router.py` and `models/models_ProMoE_TC_clean_route_corr_router.py`.
- **Archived / Non-Active Lines**: REPA, MoS-REPA, Dynamic REPA, Cross-Attention REPA, H/R/O/P `capacity_combo`, `regcombo`, `adepth`, `image_shared`, `ecmix`, `dino_route`, `fdrr`, etc. Do **not** expand or revive archived lines unless explicitly requested by the user. Ignore root `model.py` (unused reference), uppercase `REPA/` (separate upstream subproject), and `ProMoE-Plus-Paper/` (separate gitignored paper subproject).

---

## 2. Hard Rules & Operational Constraints

0. **没有明确开始指令不可动手（No Edits / No Dispatch Without Explicit Go-Ahead）**：
   - **在讨论方案、实验设计、清单、优先级、排查分析或用户尚未给出明确开始指令前，严禁创建/修改/删除任何仓库文件，也严禁向 Codex 派发实施任务。**
   - 必须先给出清晰的方案/清单并等待用户明确说“开始 / 动手 / 按这个写 / 交给 codex 实现”等指令后，才可执行写入或派发；只读查询与分析不受此限。
1. **This machine is for authoring & CPU tests only**:
   - **Never launch real GPU training, sampling, or evaluation jobs** unless explicitly asked. Real runs execute on remote GPU servers.
   - Live experiment dashboard: `https://video-generation-wulanchabu.oss-cn-wulanchabu.aliyuncs.com/yujie/projects/promoe_plus/index.html` (sibling `top3.html`). WebFetch is blocked for this domain; fetch via `curl -sS -L` into scratch space when needed.
2. **Output storage & anti-collision**:
   - All outputs must stay inside the repo under `outputs/<model_name>/<custom_cfg_name>/` (`custom_cfg_name` = YAML filename stem). Never write outputs outside the repo (`/tmp`, `/home/dev`, etc.) and never use symlinks for experiment outputs.
   - Validate every new/rerun config with `python scripts/check_output_dir.py --config <yaml>`. Re-running after model-code changes must bump `{config, semantic script, run-time wrapper, describe.txt}` in lock-step to `_vN` (never reuse an occupied bucket).
   - **Never start an experiment from another experiment's checkpoint**: 接着别的实验的权重继续训一律不承认。Only same-run 300K → 500K continuation in the same bucket is valid.
3. **Real-world deployment generality**:
   - Methods must generalize to arbitrary user sampling steps (NFE) and inference schedules. **Never** hardcode a fixed sampling step gap (such as `skip_intervals: [4]`) or inference CFG into the deployed training method.
4. **Canonical Baselines & 300K Dual-CFG Gate (Fixed)**:
   - **ProMoE-TC B Canonical Baseline** (the old "fresh routing baseline" is **void**):
     - 300K: **FID `30.86` / IS `48.35`** (CFG 1.0), **FID `9.73` / IS `121.25`** (CFG 1.5)
     - 500K: **FID `24.44` / IS `60.38`** (CFG 1.0), **FID `6.39` / IS `154.21`** (CFG 1.5)
   - **L / XL Baselines (Dashboard Official Rows & ICLR 2026 Table 3)**:
     - **ProMoE-L**: 300K **FID `14.29` / IS `85.79`** (CFG 1.0), **FID `3.69` / IS `203.90`** (CFG 1.5); 500K **FID `11.61` / IS `100.82`** (CFG 1.0), **FID `2.79` / IS `244.21`** (CFG 1.5). (Own `L_baseline_v2`: 300K `14.73 / 3.64`, 500K `11.60 / 2.85`.)
     - **ProMoE-XL**: 300K **FID `11.54` / IS `98.62`** (CFG 1.0), **FID `3.15` / IS `230.02`** (CFG 1.5); 500K **FID `9.44` / IS `114.94`** (CFG 1.0), **FID `2.59` / IS `265.62`** (CFG 1.5).
     - **L/XL 300K gate**. The two 2026-12-19 L semantic scripts (`ref_token_only` and `ref_token_delta_sigma`) set `CFG1_300K_FID_GATE_LIMIT="14.29"` before sourcing `_L_corr_router_train_sample_eval.sh`. The shared script validates FID and IS at both CFGs and rechecks **CFG 1.0 FID < 14.29** before any later phase, including on resume. CFG 1.5 has no performance threshold. Legacy L/XL scripts leave the limit unset and continue after both evaluations are valid.
   - **Standard B-scale protocol**: Fresh from step 0, 4 GPUs, `global_seed: 0`, `total_train_batch_size: 256`, `lr: 1e-4`, `img_num_workers: 16`, 250-step sampling, 50K samples per CFG (1.0 & 1.5). Continue to 500K **only if BOTH 300K FIDs are strictly `< 30.86` and `< 9.73`** (equality or worse stops normally; missing/invalid metrics fail; `PROMOE_RESUME=1` rechecks the gate).
5. **Experiment Scaffolding & Script Conventions**:
   - Set `save_ckpt_interval: 10000` in all fresh training YAMLs, including copies. Preserve existing configs on resume and keep evaluation schedules unchanged.
   - **Default GPU allocation**: All fresh B and **L** runs default to single-host **1×4 GPUs** (`gpu_ids: [0, 1, 2, 3]`, `img_num_workers: 16`) unless explicitly requested otherwise by the user.
   - XL 2×4 on DLC uses the 2026-12-16 XL wrappers with `--peer ROLE` once or `--auto` on both hosts. No arguments retain 1×8. New two-host wrappers require `new_run.sh --nodes 2 --gpus 8` and the L/XL corr_router pipeline. Each node holds four local GPUs via a Bash claim holder or local override. YAML keeps eight IDs. Node 0 handles resume, evaluation and gating. See [NAS leases and manual launch](doc/guides/ProMoE-REPA.md#xl-2x4).
   - Required latent path for all new/rerun YAMLs and shell defaults: `/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz` (`use_encoded_latents: true`).
   - All new train+sample+eval wrappers must follow `scripts/template.sh`, source `scripts/_python_env.sh` and `scripts/_eval_metric_helpers.sh`, and preserve `PROMOE_GPU_IDS_OVERRIDE`, `PROMOE_RESUME`, and `log_code_version`.
   - All `corr_router` sampling configs must explicitly set `corr_reference_velocity: cfg`.
   - Generate dated wrappers with `scripts/_run_times/new_run.sh --script ... --gpus N --date YYYY_MM_DD` (`--dry-run` first; auto GPU claiming, no slot prefixes). Keep `<date>/commands.md` (table only, plain cells, no title/backticks) and adjacent `*-describe.txt` in sync.
6. **Git, Testing & Codex Collaboration**:
   - Never commit or push unless explicitly requested; a user "push" request authorizes committing the relevant WIP first. **Never use `git add -A` or `git add .`** — always stage explicit paths (keep unrelated local untracked files out of commits unless asked).
   - Local CPU unit-test runner:
     ```bash
     CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
       /home/bycao/miniforge3/envs/promoe/bin/python -B -m unittest test.<module> -v
     ```
     Permanent tests live in top-level `test/` (which has `__init__.py`). Clean up any temporary smoke artifacts immediately.
   - When delegating to Codex in `tmux`: **explicitly specify `$check 1`** (single clean round, avoiding default 2-round over-checking), forbid `git commit/push` unless authorized, and forbid launching GPU jobs. **After Codex finishes any experiment implementation and `$check 1`, always perform an independent fast verification pass** (core code diff, YAML single-variable purity, `check_output_dir.py`, `bash -n`, and CPU unit tests) before reporting ready or pushing.
7. **Response Formatting Preference**:
   - **打印表格时，不同行之间必须用横线隔开**（在回复/终端输出表格时使用带行分隔横线的网格表格，如 `---+---` 或 box-drawing 框线逐行分隔，避免多行连在一起难对齐；仓库内维护的标准 GFM 文件如 `commands.md` 仍保持原有标准 Markdown 表格语法不变）。

---

## 3. Codebase Map & Shared Infrastructure

- **Root entrypoints**:
  - `train.py` (60 registered models, hosts all `ProMoE_TC`, `clean_route`, `corr_router` families)
  - `train_with_repa.py` (58 models), `train_with_MoS_repa.py` (24 models), `train_with_mae.py` (6 models)
  - `sample.py` (merges all 4 `model_dict`s; loads `ema_model_state_dict`; `FlowMatchEulerDiscreteScheduler`, `t = 1000 * sigma`; supports `corr_reference_velocity: cfg` and `corr_skip_first_step_corrector`)
  - `config.py` (EasyDict defaults) & `utils.py` (`deep_update`, `load_vae`, `TrainingMonitor`, `KeepOpenSummaryWriter`)
- **Evaluation**: `evaluation/run_eval.py` (separate `fid_eval` TF env, `--eval-device auto`, requires 50,000 contiguous `img0..49999_class*.png`).
- **Unified Auxiliary Loss Backward (`models/auxiliary_loss.py`, commit `bfb6212`)**:
  - All 60 `models/models_*.py` files import `AddAuxiliaryLoss` (and `suppress_auxiliary_loss_backward` where needed) from `models/auxiliary_loss.py`; no duplicate `class AddAuxiliaryLoss` remains.
  - All 4 training entrypoints call `backward_with_auxiliary_loss(loss, scaler, cfg.grad_mix)`.
  - Scales injected auxiliary gradients by `(scaler.get_scale() if scaler.is_enabled() else 1.0) / grad_mix` via a lightweight `TorchDispatchMode` that propagates to C++ autograd worker threads; **short-circuits with zero overhead and exact bit-for-bit parity** when `grad_mix == 1` and `scaler` is disabled. Verified by `test/test_auxiliary_loss_backward.py`.
- **Important nuance on per-block loss summation**:
  - Both `routing_contrastive_loss` and `clean_route` KL are injected per MoE block via `AddAuxiliaryLoss` (summed across blocks, not divided by `N_MoE`: B=6, L=12, XL=14).
  - With `align_detach_base=True` and default `detach_inputs=True`, each corrector receives its own block's direct KL gradient. With `detach_inputs=False`, later KL terms can also reach preceding layers through the current token.

---

## 4. Mainline Architecture Reference (`corr_router` + `clean_route`)

Registered models in `train.py`:
- `ProMoE_TC_B_clean_route` (`models/models_ProMoE_TC_clean_route.py`)
- `ProMoE_TC_B_corr_router` (`models/models_ProMoE_TC_corr_router.py`)
- `ProMoE_TC_B_clean_route_corr_router`, `ProMoE_TC_L_clean_route_corr_router`, `ProMoE_TC_XL_clean_route_corr_router` (`models/models_ProMoE_TC_clean_route_corr_router.py`)
- Mechanism probes: `ProMoE_TC_B_clean_route_{dual_teacher,projector,token_corrector}`

### `RoutingCorrector` Exact Inputs & Computation (`models/models_ProMoE_TC_corr_router.py`)
Per-MoE-block single-hidden-layer MLP (`hidden_dim = 256`, `out` zero-initialized ⇒ step 0 is bit-identical to base ProMoE):

| Input | Exact Source | Shape | Detached? (`detach_inputs=True` default) |
|---|---|---|---|
| `reference_embed` | `x_embedder(reference_x0) + pos_embed` (if `use_reference_dwconv=True`: `patch_ref + zero_init_dwconv3(patch_ref) + pos_embed`) | `(tokens, D)` | Default (`dw_out` always trainable; `patch_ref` attached if `False`) |
| `scores` | Raw prototype cosine similarities `cos_sim` | `(tokens, E)` | Default (attached if `False`) |
| `condition` | DiT conditioning `c = t_embedder(σ * 1000) + y_embedder(label)` (`label`: ImageNet class index `0..999`, uncond `1000`) | `(N, D)` | Default (attached if `False`) |
| `reference_sigma_embed` | `sigma_ref` (default) uses `t_embedder(σ_ref * 1000)`. `log_gap` uses 64 sinusoidal features of `4 * log1p(1000 * Δσ)` and two scalars. `delta_sigma` uses D standard sinusoidal features of `1000 * Δσ`. Both relative modes bypass the backbone timestep MLP. | `(N, D)` for `sigma_ref` and `delta_sigma`, `(N, 66)` for `log_gap` | `sigma_ref`: default (attached if `False`); relative modes: fixed |
| `hidden_tokens` *(optional)* | Current MoE block's conditional input `hidden_states` (`use_token_input=True` only) | `(tokens, D)` | Default (attached if `False`) |

- **Hidden & output**:
  `hidden = reference_proj(ref) + score_proj(s) + condition_proj(c) + reference_sigma_proj(t_ref) [+ token_proj(h)]`
  `raw_delta = out(SiLU(hidden))`
- **Optional output constraints (computed in fp32; fp64 fallback for extreme bounds)**:
  1. `delta_bound = B`: `delta = B * tanh(raw_delta / B)`
  2. `delta_zero_mean = True`: `delta = delta - delta.mean(dim=-1, keepdim=True)` (theoretical post-centering bound `2B(1 - 1/E)`)
- **Routing & gate**: `topk_scores, topk_idx = topk(cos_sim + delta, k=1)` with `router_weight_mode: identity`. Default `gate_score_source: "corrected"` weights FFN by `topk_scores`; opt-in `gate_score_source: "base"` (combo-only) weights FFN by `cos_sim.gather(1, topk_idx)` so FM gradients do not flow through `delta` while KL on `sg(s) + delta` still trains the corrector.

### Key Config Flags (`clean_route_config` & `corr_router_config`)
- `clean_route_config`: `contrastive_source` (`student`), `teacher_sigma_ratio` (`0.0`), `align_lam` (`0.0005`), `align_loss_type` (`"kl"` default | `"mse"` raw squared L2 | `"centered_mse"` / `"centered_l1"` per-token expert-centered squared L2 / L1 | `"hard_ce"` top-1 CE; `dual_teacher`/`projector` reject non-`"kl"`), `align_temperature` (`0.07`), `align_start_step` / `align_warmup_steps` (`0`), `align_block_reduction` (`"sum"` default | `"mean"` divides per-block alignment weight by `len(moe_blocks)`), `teacher_input` (`clean` | `estimated` | `estimated_null`), `align_detach_base` (`True` in active mainline: alignment on `sg(s)+d`, routing/FM on `s+d`; mutually exclusive with `align_detach_correction`).
- `corr_router_config`: `hidden_dim` (`256`), `skip_intervals` (`[1, 4, 5, 10, 20, 50]` in thousandths of σ, uniform draw), `no_reference_prob`, `previous_state_mode` (`model_velocity` default; `same_noise` is a known-leakage ablation only), `reference_mode` (`previous` default | `current` | `current_history` | `current_refined`), `reference_dropout_mode` (`zero` | `null_class`), `zero_reference_at_t1000` (bool), `use_reference_embedding` / `use_score_input` / `use_condition_input` / `use_reference_sigma_input` (default `True`), `detach_inputs` (`True` default; `False` keeps active backbone corrector inputs attached to autograd while reference rollback stays `no_grad`), `delta_bound` (`None`), `delta_zero_mean` (`False`), `use_reference_dwconv` (`False`), `use_token_input` (`False`), `reference_velocity_use_corrector` (`True` default; `False` passes `reference=None` during training reference-velocity passes), `gate_score_source` (`"corrected"` default | `"base"` | `"decoupled"`, combo-only; `"decoupled"` adds a zero-init per-expert `gate_out` head with optional `gate_delta_bound` scaled-tanh clamping), `reference_time_mode` (`"sigma_ref"` default | `"log_gap"` | `"delta_sigma"`). Both relative modes use `Δσ = max(σ_ref - σ, 0)` and require `use_reference_sigma_input: true`.
- Sampling: `corr_reference_velocity: cfg` (required), `corr_skip_first_step_corrector` (default `False`).

---

## 5. Mainline Experiment Ledger & Current Batches

### 2026-12-22 B/L input-detach, centered MSE/L1 & B KL weight sweep

The [seven runs in priority order](scripts/_run_times/2026_12_22/commands.md) start fresh on 4 GPUs each with `{e, h, Δσ}` and null-class reference passes under `no_grad`.

1. B `align_centered_mse` changes only `align_loss_type` to `centered_mse` vs 12-21 B `align_mse` (weight `0.005`, uncentered `s + δ` routing, KL diagnostics at `0.07`).
2. B `align_centered_l1` uses `centered_l1` at `0.001` with row 1's centering and L1 summed over experts.
3. B `align_lam0p005` sets `align_lam: 0.005` (×10).
4. B `align_lam0p00005` sets `align_lam: 0.00005` (÷10).
5. B `no_align_no_input_detach` adds `detach_inputs: false` to 12-21 B `no_align` (`align_lam: 0.0`).
6. L `no_align` changes only `align_lam: 0.0` in the 12-19 L KL YAML. Omitted `detach_inputs` defaults to `true`.
7. L `no_align_no_input_detach` adds only `detach_inputs: false` to row 6.

Rows 3–4 change only `align_lam`. With 12-21 B `no_align` and 12-19 B KL, the four weights are `0`, `0.00005`, `0.0005` and `0.005`.

B (1–5) requires both 300K FIDs strictly `< 30.86 / < 9.73` to continue to 500K, rechecked on resume. L (6–7) continues to 500K without a FID threshold after valid 300K FID/IS at both CFGs, rechecked on resume. Evaluate CFG 1.0 and 1.5 (50K each) at both checkpoints.

### Key Verified Milestones (B-scale 4-GPU unless noted; FID CFG 1.0 / CFG 1.5, 250 steps, 50K)

| Batch | Experiment / Variant | 300K FID (1.0 / 1.5) | 500K FID (1.0 / 1.5) | Key Takeaway |
|---|---|---:|---:|---|
| Base | `ProMoE-TC B` (canonical baseline) | `30.86 / 9.73` | `24.44 / 6.39` | Fixed gate & baseline |
| `10_21` | `clean_route` only (`student_ratio0`) | `33.31 / 11.03` | — | Without corrector, KL hurts base router |
| `10_22` | `corr_router` only (`cfg_ref`, `zero 0.5`) | `29.38 / 8.81` | `22.94 / 5.87` | Corrector alone beats baseline (`cfg_ref` gives `-1.30` CFG 1.5 vs `cond_ref`) |
| `10_22` | `clean + corr_router` (`cfg_ref`, `detach_base=False`, `zero 0.5`) | `28.62 / 8.17` | `22.05 / 5.30` | First full combo baseline |
| `10_31` | `L` / `XL` (`detach_base=False`, unbounded `delta`, `zero 0.5`) | L `13.96 / 5.12`; XL `10.59 / 4.91` | L `12.32 / 4.61`; XL `343.2 / 400.0` | Failed scale-up: L collapsed (`t_ent=0.186`), XL blew up (`gate_m=20.0`, `KL_b0=94.6`) |
| `11_02` | `clean + detach_base` (`zero 0.5`) | `26.81 / 7.60` | `20.54 / 5.15` | **`align_detach_base=True` big jump**, but `s_max` rose to `0.473` |
| `11_15` | `est + detach_base` (`zero 0.5`) | `27.39 / 7.77` | `21.31 / 5.18` | `estimated` lowers `s_max` (`0.379`) vs `clean` (`0.473`) |
| `11_15` | `corr_router_previous_gap4` (`skip_intervals=[4]`, no KL) | `29.36 / 8.97` | `21.64 / 5.56` | Diagnostic upper bound for 250-step gap mismatch only; never deploy fixed gap |
| `11_19` | `est + detach_base + no_ref_drop` | `23.07 / 7.82` | `17.28 / 5.49` | Huge CFG 1.0 gain, CFG 1.5 slight regression (300K tested CFG min at `1.70`: `7.29`; `drop=0.5` not swept) |
| `11_25` | `clean + detach_base + no_ref_drop` | `22.73 / 8.02` | **`17.02`** `/ 5.57` | Best CFG 1.0 FID so far |
| `11_25` | `est + detach_base + null_class 0.25` | `25.32 / 7.67` | **`18.88 / 5.01`** | **Current overall / CFG 1.5 SOTA** (`s_max=0.281`, `gate_neg=8.06%`) |
| `12_03` | `skip_step0_500k` (paired re-eval of `11_25` SOTA) | — | `18.92 / 5.02` | Skipping step-0 corrector has negligible effect; step-0 zero-ref gap is non-issue at B |

### Active / Queued Batches

1. **`2026_12_03` (`scripts/_run_times/2026_12_03/commands.md`) — 8 training runs interrupted by GPU expiry (resumable via the 8 `*_resume.sh` wrappers in `scripts/_run_times/2026_12_06/commands.md`)**:
   - `clean + null_class` at `0.1 / 0.25 / 0.35 / 0.5 / 0.75` vs `estimated + null_class` at `0.35 / 0.5 / 0.75` (all `detach_base=True`). Six runs finished 300K training (`ckpt_step_300000.pth` saved) and stopped mid-sampling/pre-eval; two stopped before 300K (`clean drop0p35` at 298,090; `est drop0p75` at 286,110; latest ckpt `250,000`). All 8 resume wrappers export `PROMOE_RESUME=1` and `PROMOE_PIN_RESUME_CHECKPOINT=0`.
   - 300K training logs showed `gate_neg_frac` `8.3%–14.4%` and severe load skew on `clean + null` (`s_max = 0.408–0.480`) vs healthier `est + null` (`0.272–0.297`).
2. **`2026_12_06` (`scripts/_run_times/2026_12_06/commands.md`) — 8 new runs (anchored on `11_25` SOTA `18.88 / 5.01`) + 8 `2026_12_03` `*_resume.sh` wrappers, awaiting GPU launch** (merges former `2026_12_04` 4 runs + `2026_12_06` 4 runs + 8 resumes):
   - **Group A — 4 strict single-variable ablations** (each adds **exactly one** opt-in key relative to the parent YAML; never combined with each other or with Group B; sampling unchanged):
     1. `..._kl_block_mean` (`clean_route_config.align_block_reduction: mean`)
     2. `..._ref_vel_no_corr` (`corr_router_config.reference_velocity_use_corrector: false`)
     3. `..._base_gate` (`corr_router_config.gate_score_source: base`)
     4. `..._log_gap` (`corr_router_config.reference_time_mode: log_gap`)
   - **Group B — 4 output-constraint & input-capacity ablations** (originally designed 2026-12-03/04 specifically to address **negative top-1 gates / unbounded delta drift** via `α * tanh(delta / α)` + zero-mean centering and **corrector input capacity**):
     5. `..._delta_tanh1_zm` (`delta_bound: 1.0`, `delta_zero_mean: true`) — compares vs Parent
     6. `..._delta_tanh2_zm` (`delta_bound: 2.0`, `delta_zero_mean: true`) — compares vs Parent, and serves as direct control for #7 and #8
     7. `..._delta_tanh2_zm_ref_dwconv3` (#6 + `use_reference_dwconv: true`)
     8. `..._delta_tanh2_zm_token_input` (#6 + `use_token_input: true`)

---

## 6. Known Open Issues, Calibrated Priorities & Backlog

- **Fixed / Queued as `2026_12_06` Ablations**:
  - `AddAuxiliaryLoss` ignoring `grad_mix` & `GradScaler` → **fixed in `bfb6212`** (`models/auxiliary_loss.py` + 60 models + 4 training scripts + tests).
  - KL block-mean normalization, `_reference_velocity` pure base routing (`reference=None`), base-cosine FFN gating (`gate_score_source: base`), continuous 66-d `log_gap` step-gap encoding, and bounded zero-mean `delta` + corrector input ablations → **implemented & queued in `2026_12_06`** (8 new runs + 8 `2026_12_03` resumes).
  - P2-1 training diagnostics logging blind spots → **fixed** (`grad_norm_preclip`, detached `clean_route_total_loss`, `corr_router_{delta_mean,delta_abs_max,gate_min,gate_max,gate_neg_frac_s0..4,gate_neg_frac_b0..13,switch_cond_ref,switch_null_ref}`, `clean_route_{student_active_experts,student_min_active_experts,student_max_share_b0..13}`, global token-weighted `clean_route_gate_mean`).
- **Closed / Low-Priority**:
  - `zero_reference_at_t1000: true` is dead code under continuous `logit_normal(0, 1)` ($P \approx 1.9 \times 10^{-62}$, 0 hits across 14 runs), **but** `skip_step0_500k` confirmed step-0 zero-ref causes no practical B-scale gap → low harm, clean up opportunistically.
- **Remaining Open High-Value Items**:
  1. **`align_detach_base=True` load skew**: `clean + null` hits `s_max = 0.41–0.48` while `rc_loss` saturates at `0.0001` and skips zero-token experts (`compute_routing_contrastive_loss` in `models_ProMoE_TC.py:305`). Inspect `2026_12_03` / `2026_12_06` results and ablate decoupling `rc_loss` grouping back to `argmax(s)` or DeepSeek Loss-Free `expert_bias`.
  2. **`reference_embed` normalization**: `x_embedder(reference_x0) + pos_embed` enters `reference_proj` with no `LayerNorm`; single-variable `LayerNorm` ablation is low-cost and helpful for high-noise outliers / L/XL scale-up.
  3. **Negative top-1 gates & `identity` gate amplification**: Compare `2026_12_06` Group B (`delta_tanh1_zm / delta_tanh2_zm`) vs Group A (`base_gate`); if neither eliminates negative gates without hurting FID, explore bounded non-negative gates (`clamp_min(0)` / `sigmoid`) preserving FM gradient.
  4. **Prerequisites before rerunning L / XL scale-up**: Must use `align_detach_base: true` + `null_class` + winners from `2026_12_06` (bounded/decoupled gate + KL block mean + clean `_reference_velocity`).

---

## 7. Companion Documentation Pointers

- `doc/README.md` — Categorized index of `doc/` (`guides/`, `roadmap/`, `analysis/`, `templates/`, `archive/`).
- `doc/guides/ProMoE-REPA.md` — Concise GPU-server runbook (env setup, resume, acceleration, troubleshooting).
- `doc/roadmap/design-todo.md` & `doc/roadmap/todo.md` — Maintained Chinese roadmap, per-batch experiment contracts, and pending P1 ablation TODOs.
- `doc/analysis/ablation-summary-2026-11-11_to_2026-12-11.md` — 30-day finished ablation comparison table and mechanistic conclusions.
- `CLAUDE.md` — Full historical architecture encyclopedia (all ~25 variant families, REPA/MoS conventions, skills reference).
- `AGENTS.md` — Legacy repo rules & early experiment policies (78 KB; exceeds 24 KB rule limit so tail is truncated in Antigravity).
- `_previous_results/inspection-report.md` — Archived audit report of all 2026-10-01 to 2026-12-03 logs and mainline code.
- `.agents/skills/` — Active workflow skills (`check`, `new-experiment`, `rerun-experiment`, `describe-experiment`, `command-table`).
