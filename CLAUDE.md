# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ProMoE-Plus implements **ProMoE** (ICLR 2026), a Mixture-of-Experts framework for scaling Diffusion Transformers (DiTs) on ImageNet class-conditional generation. The key contribution is a two-step router with explicit routing guidance: conditional routing (separating cond/uncond tokens) followed by prototypical routing (learnable cluster centers for semantic expert assignment), plus a routing contrastive loss for expert specialization.

## Common Commands

### Environment Setup
```bash
conda create -n promoe_gemm python=3.10 -y && conda activate promoe_gemm
pip install -r requirements.txt
```

### Unit Tests
There are ~55 tracked `unittest` modules (no pytest config): ~35 under `analyses/`, 9 in
`test/`, 9 in `models/`, 2 in `evaluation/`, 1 in `preprocess/`. They cover the analysis
probes/gates, model equivalence/DDP contracts, the evaluator, and the DINO route table contract. Run them
from the **repo root** so package imports resolve, using an interpreter that has torch.
**New test modules that must be kept go in the top-level `test/` package** (user rule,
2026-10-22), e.g. `python -m unittest test.test_models_ProMoE_TC_clean_route -v`;
`test/__init__.py` makes it a regular package, so it wins over the standard library's `test`.
Smoke-test scripts are never kept there — delete them, with their outputs and caches, after the run.

```bash
# One module (works for any test home — plain namespace-package path)
python -m unittest analyses.routing_metric.test_phase_metric -v
# One package's suite — `discover -s` requires the start dir to have __init__.py
python -m unittest discover -s analyses/timestep_utility -t .
```
Test homes with `__init__.py` (so `discover -s <dir> -t .` works): `test/`,
`analyses/{denoising_regret,dino_utility_neighborhood,expert_function,expert_update_budget,phase_default,routing_metric,routing_translation,timestep_utility}/`.
`evaluation/`, `models/` and `preprocess/` hold `test_*.py` but have **no** `__init__.py`, so
`discover -s` there fails with "Start directory is not importable" — name those modules
directly instead (`python -m unittest models.test_models_ProMoE_TC_dino_route`).
`evaluation/test_evaluator_device.py` additionally imports TensorFlow, so it only runs in
the `fid_eval` env. New analysis helper subpackages are expected to ship their own `test_*.py`.

### Training
```bash
# Standard ProMoE training
python train.py --config configs/004_ProMoE_L.yaml

# REPA-enabled training (aligns with frozen DINOv2 teacher)
python train_with_repa.py --config configs/004_ProMoE_B_repa.yaml

# MoS REPA training (Mixture-of-Softmaxes routing with REPA)
python train_with_MoS_repa.py --config configs/004_ProMoE_B_repa_MoS.yaml

# MAE-alignment / noise-expert training
python train_with_mae.py --config configs/004_ProMoE_B_group_align.yaml

# Offline/local pretrained weights (all training scripts + sample.py support --vae-path;
# train_with_repa.py and train_with_MoS_repa.py also support --repa-enc-path)
python train_with_repa.py --config configs/004_ProMoE_B_repa.yaml \
  --vae-path /path/to/sd-vae-ft-mse --repa-enc-path /path/to/dinov2_state_dict.pth
```

### Sampling
```bash
# Single GPU, default settings (500k checkpoint, 50K images, CFG 1.0/1.5)
CUDA_VISIBLE_DEVICES=0 python sample.py --config configs/004_ProMoE_L.yaml

# Custom settings
CUDA_VISIBLE_DEVICES=0 python sample.py --config configs/004_ProMoE_L.yaml \
  --step_list_for_sample 200000,300000 --guide_scale_list 1.0,1.5,4.0 --num_fid_samples 10000
```

**User sampling rule (2026-10-30):** all future correction-router experiments
must explicitly set top-level `corr_reference_velocity: cfg`, including plain
corr_router, clean-route combinations, same-noise variants, continuation runs,
and every evaluated CFG scale. The routing reference uses the CFG-fused velocity;
keep any `--corr-reference-velocity` override consistent with `cfg`. When evaluating
existing weights this way, use a separate CFG-reference output identity to keep
historical conditional-reference results distinguishable.

Correction-router sampling accepts `--corr-reference-velocity conditional|cfg`
(or the YAML key `corr_reference_velocity`, legacy fallback `conditional`). `cfg` forms
the next step's reference from the current pre-update latent and CFG-fused
velocity; it adds no forward passes and by default appends `_corr_ref_cfg` to sample folder
names. CFG 1.0 is equivalent in both modes. For inference ablations, set
`sample_checkpoint_dir` to the original training bucket's checkpoint directory;
explicit `step_list_for_sample` is required and EMA weights are loaded strictly.
The 2026-10-30 inference-only wrappers reuse the two correction models' 300K/500K
checkpoints at CFG 1.0/1.5 / 50K per case on four automatically claimed GPUs.
The two unified `*_cfg_ref.sh` launchers replace the old `*_cfg_ref_300k.sh`
definitions and use fresh `*_cfg_ref` output buckets; do not add overlapping
per-step launchers. `PROMOE_RESUME` defaults to `0` and requires an empty bucket,
so all four cases per model are resampled, including CFG 1.0. Explicit
`PROMOE_RESUME=1` skips only valid FID/IS within this reevaluation. Each pending
case is sampled in a separate process, after checking all pending checkpoints.
Historical conditional-reference and `*_cfg_ref_300k` results stay untouched;
they are neither copied nor migrated. The weights remain in the training buckets.
Those inference configs set `corr_reference_separate_output: True`, so their
internal folders use the same standard names as conditional sampling. This flag
requires an explicit checkpoint source and a separate, non-overlapping experiment
output directory.

The `*_same_noise` pipelines in `scripts/_run_times/2026_10_27/` train each model
once to 300K on four GPUs. Two inference YAMLs (`*_same_noise_cond_ref` and
`*_same_noise_cfg_ref`) share that checkpoint and produce separate experiments
with identical internal directory layouts. Each starts its own sampler with the
same seed and CFG order [1.0, 1.5], generating 50K images per CFG. The shared
`scripts/corr_router/_dual_reference_eval.sh` validates all four metric files,
skips completed reference modes and resumes incomplete modes without retraining.

### End-to-End Scripts

#### XL 2×4 on DLC

The two 2026-12-16 XL wrappers still use eight GPUs on one host by default.
For two hosts use `--peer ROLE` once, `--auto` on both hosts or the explicit
`PROMOE_NNODES=2` launch environment in the [runbook](doc/guides/ProMoE-REPA.md#xl-2x4).
New two-host wrappers require `new_run.sh --nodes 2 --gpus 8` and the shared
L/XL corr_router pipeline. On each host a persistent Bash child calls
`promoe_claim_gpus 4` or the operator supplies four local IDs. Keep the global
eight-card YAML unchanged during training. Node 0 alone evaluates and plans
resume and gate actions. The output lease spans all phases and topologies.
The GPU allocation rules below describe the single-host path.
Scripts under `scripts/` run train + sample + eval in one go. Organized by experiment family:

| Directory | Variants |
|-----------|----------|
| `scripts/repa/` | REPA, REPA-Shared, REPA-Cond, Router, Router-Contra, Routed, Double-Share, Cross-Attention (global-pre/global-block/expert-local/proto), L/XL scale-up |
| `scripts/dynamic_repa/` | REPA-Dyna, Dyna-Select (r25/r75), Dyna-Scale, Dyna-Only |
| `scripts/MoS_repa/` | MoS, MoS Naive, MoS Naive Choice (block-range sweep, Sep, Blockwise, PerBlock, Fused, Shared-Align, RMSNorm, No-Coeff, proj_coeff sweep), Multi-Align (including TAR, SRSR, TCEG, and FDRR), Cross-Attention MoS, L/XL scale-up |
| `scripts/hierar/` | Hierarchical, Heterogeneous-Expert, NoPenalty, Expert-REPA-Dyna |
| `scripts/mae_align/` | MAE alignment, MAE alignment with projection |
| `scripts/noise_expert/` | Noise expert, Noise expert proj, EMA on noise/shared |
| `scripts/expert_contra/` | Expert contrastive output/param |
| `scripts/expert_choice/` | EC-BC batch-flatten Expert-Choice routing (Base) |
| `scripts/proto_t/` | Proto-T timestep-conditioned prototype: TC and EC-BC, each in residual / direct mode |
| `scripts/structured_batch/` | Structured batch sampling routing ablation: TC and EC-BC |
| `scripts/anchor/` | Anchor (R3-VAE reference-vector removal) routing: `routing` / `replace` modes |
| `scripts/proto_choice/` | Prototype-choice contrastive ratio sweep (`083` / `125`) |
| `scripts/lbcontra/` | Load-balance-aware routing contrastive loss: `reweight` (β), `logit_adjust` (τ), `balance_term` (λ), `soft_only` |
| `scripts/dagfuse/` | DAG-MoE shared↔conditional fusion: `cond_from_shared` / `shared_from_cond` / `bidirectional` |
| `scripts/adepth/` | Adaptive routed-FFN depth (MoD-style) `fixed_q` quota sweep (`q0p1`…`q0p4`) |
| `scripts/lossfree/` | Loss-Free Balancing bias, `bias_update_rate` sweep (`u1e4` / `u1e3` / `u1e2`) |
| `scripts/lsreg/` | Label-smoothing regularization on routing contrastive: `fixed` (ε sweep), `dyn{both,over,under}`, `diag_idea1`/`diag_inv` (diagonal correction, strength sweep) |
| `scripts/dagfuse_shared/` | Shared-expert augmentation: `dense` (prev-Dense-block source), `densenet` (all prev-MoE shared), `sharedroute` (router-selected prev-MoE, top1/top2), `region` (Block-AttnRes; `shared`/`resid` attach × `dag`/`softmax`) |
| `scripts/capacity_combo/` | Capacity-aware expert-responsibility study over **H** (hetero experts), **R** (token-count LS-Reg), **O** (expert-output regularizer), **P** (expert-param regularizer). Only the full combination `HROP` ran, and it failed the 300K gate; the nine never-launched arms (`H`, `HO`, `HP`, `HR`, `HOP`, `HRO`, `HRP`, `HO_norm`, `HROP_norm`) `run_capacity_combo_queue.sh` and the alternative loss variants that only those arms or unlaunched drafts used (normalized output view, cosine/joint signatures, capacity-aware LS-Reg) were deleted on 2026-09-14 pending a redesign. Also holds the `hrop_gate_then_q0p4.sh` supervisor and `capacity_combo_eval_helpers.sh` |
| `scripts/dino_route/` | DINO-assisted load-aware routing: `uncertainty` (s0 / s0p02) and `margin_gate` (v1 / v2-corrected) arms, plus their label-shuffled `permutation_seed` controls |
| `scripts/phase_metric/` | Phase-conditioned routing-metric arms: `base_s0` control, `phase_metric`, and a timestep-shuffled control |
| `scripts/fdrr/` | Teacher-free Base-FDRR (`ProMoE_TC_B_FDRR`) plus its seed-0 control |
| `scripts/ecmix/` | Expert-Choice mixed into TC training (`ProMoE_TC_B_ecmix`): series 1 blends the TC/EC routing-contrastive loss (`loss_w0p05` / `w0p10` / `w0p25` / `w0p50` / `w1p00`, `loss_cos0p50`), series 2 turns a share of training steps into complete EC-BC steps (`step_p0p05` / `p0p10` / `p0p25` / `p0p50`, `step_cos0p50`). 2 GPUs per arm, sampled and evaluated at 500K only; `PROMOE_RESUME=1` continues an interrupted run. Also holds `ecmix_eval_helpers.sh` |
| `scripts/global_center/` | Global-batch routing-contrastive class centers (`ProMoE_TC_B_global_center`), an engineering ablation: each expert's token sum and count are all-reduced so every GPU contrasts the prototypes with the same class centers. 4 GPUs, evaluated at 300K and 500K without an automatic stop; `PROMOE_RESUME=1` continues an interrupted run. Also holds `global_center_eval_helpers.sh` |
| `scripts/regcombo/` | The 2026-10-03 regularizer-combination study (`ProMoE_TC_B_regcombo`), ten template-derived scripts: the parameter arm (global center + LS-Reg 0.05 + expert parameter repulsion on DiT block index 3, `param_b4_tau{0p7,20,50,100}`), the output arm (global center + LS-Reg 0.05 + expert output repulsion on all six MoE blocks, `output_tau{0p5,1,2,5}`), all 2 GPUs; plus LS-Reg with global counts (`ls0p05_global`, 2 GPUs) and output repulsion with global pooling (`output_tau0p5_global`, 4 GPUs). Every run is evaluated at 300K and 500K without an automatic stop |
| `scripts/clean_route/` | Clean-Route routing distillation (`ProMoE_TC_B_clean_route`), the first batch (run-time wrappers in `scripts/_run_times/2026_10_21/`): a 2x2 of `contrastive_source` (`student` / `teacher`) x `teacher_sigma_ratio` (`0` = clean teacher at t = 0 / `0.5`), all with `align_lam` 5e-4 and `align_temperature` 0.07 (set by the smoke test run before the batch). 4 GPUs per arm, trained fresh to 300K and evaluated at CFG 1.0/1.5; an arm continues to 500K in its own bucket only if both FIDs beat 30.86 / 9.73 |
| `scripts/corr_router/` | Routing correction from the model's own clean-latent estimate (wrappers in `scripts/_run_times/2026_10_22/`): `corr_router` (`ProMoE_TC_B_corr_router`, the conference model plus the corrector) and `clean_route_student_ratio0_corr_router` (`ProMoE_TC_B_clean_route_corr_router`, clean_route student_ratio0 plus the corrector), both with `hidden_dim` 256, `skip_intervals` [1, 4, 5, 10, 20, 50] and `no_reference_prob` 0.5. With the baseline and clean_route student_ratio0 they form a 2x2 (corrector x clean teacher). 4 GPUs per arm, trained fresh to 300K and evaluated at CFG 1.0/1.5; 500K only if both FIDs beat 30.86 / 9.73 |
| `scripts/dualreg/` | LS-Reg diagonal offset + scale-free expert regularizer (`ProMoE_TC_B_dualreg`), wrappers in `scripts/_run_times/2026_09_21/`: series `ls0p05` and `lsoff`, each sweeping `expert_reg_lam` 0.1 / 0.3 / 1.0 / 3.0. Also holds `dualreg_eval_helpers.sh` |
| `scripts/image_shared/` | Image-wise experts: `image_shared_e4` (`ProMoE_TC_B_image_shared`, shared expert replaced by 4 image-routed experts) and the `shared_plus_cond_image` family (`ProMoE_TC_B_shared_plus_cond_image`: `e4`, `e4_ffn_thirds`, `e4_token_top2`, `e4_image_top2`, `t12_e10`, `t18_e4`); wrappers in `scripts/_run_times/2026_10_21/`, `2026_10_22/`, `2026_10_27/` |
| `scripts/base/` | Config-only ablations of the conference model: `run_B_top3` (`ProMoE_TC_B` with `top_k: 3`, the FFN-work-matched capacity control for `e4_token_top2` / `e4_image_top2`; wrapper in `scripts/_run_times/2026_10_30/`) |

```bash
# Example: run a MoS experiment end-to-end
bash scripts/MoS_repa/run_B_repa_mos_naive_choice_b3_5_train_sample_eval.sh
```

### VAE Latent Preprocessing (speeds up training)
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python preprocess/preprocess_vae.py \
  --latent_save_root "/path/to/ImageNet/sd-vae-ft-mse_Latents_256img_npz"
```
`preprocess_vae.py` now **skips images whose `.latent.npz` already exists** (`--skip-existing`, default on) and writes latents **atomically** (`.part` + rename), so an interrupted run only re-encodes the remainder.

### Dataset auto-preparation (run on a fresh server)
`preprocess/prepare_imagenet.py` (+ its `prepare_imagenet.sh` wrapper) makes an experiment runnable on a server that has no local ImageNet: it **downloads full-resolution ImageNet-1K** (HuggingFace first, ModelScope fallback — `ILSVRC/imagenet-1k`, 294 train shards), **materialises** it to `/lustre01/yujie/dataset/imagenet/train/<label:04d>/*.JPEG` (zero-padded label dirs so `CustomImageFolder`'s sorted-dir label == canonical ImageNet label), provisions the SD-VAE, then VAE-encodes everything to `/lustre01/yujie/dataset/imagenet/sd-vae-ft-mse_Latents_256img_npz/`. Idempotent + resume-safe (per-shard + per-file skip, stage sentinels under `/lustre01/yujie/dataset/imagenet/.state/`), cross-process `flock`-locked (two 4-GPU slots on one server won't race), and it **verifies every image has a matching latent** before finishing (a missing latent is silently zero-filled by the training loader, so this gate is mandatory). **Run it once manually (for the shared dataset location), before launching a batch** — it is intentionally NOT wired into the experiment scripts, because two co-scheduled 4-GPU slots (GPU 0-3 and 4-7) would otherwise both trigger download/encode; even with the `flock` (which the tool keeps as a safety net) the second slot would idle-block through the first slot's multi-hour download. Preparing once up front lets both slots find the data ready and start training immediately. It sets `PROMOE_DATA_PATH=/lustre01/yujie/dataset/imagenet/train` internally for its own preprocess step; training reads the same path via `config.py`'s default. Source repo ids are overridable via `PROMOE_HF_DATASET` / `PROMOE_MS_DATASET`, and the gated HF path needs `HF_TOKEN`. The dataset lives outside the repo (`/lustre01/...`), so there is nothing to commit; keep any `PROMOE_DATA_PATH` override `train`-once-safe (no path component but `train/` may contain the substring 'train').
```bash
bash preprocess/prepare_imagenet.sh   # python + 8 GPUs are hardcoded defaults; override with --python / --gpus
```

**Parquet-direct mode (already-downloaded data, no JPEG intermediate).** If the raw HF parquet shards are already present on the server (default `/lustre01/qianyuan/data/ILSVRC/imagenet-1k/data`, override with `PROMOE_PARQUET_DIR` or `--parquet-dir`), `prepare_imagenet.py` **auto-detects** them and encodes VAE latents **directly from parquet** via `preprocess/encode_latents_from_parquet.py` — skipping both the re-download and the ~140GB intermediate JPEG folder. Output is `<latent_root>/<label:04d>/<name>.latent.npz` in the **same** 8-channel `vae.encode(x).latent_dist.parameters` format as `preprocess_vae.py`. Training then reads these directly via the **`LatentFolder`** dataset (opt-in per config: `use_encoded_latents: True`; path from `cfg.latent_data_path` / `PROMOE_LATENT_PATH`) — no image folder and no `str.replace('train', ...)` derivation. Numeric class directories map with `int(<label:04d>)`; copied standard ImageNet synset directories map by the same sorted class order as `ImageFolder`. Latents-only mode is for the non-REPA `train.py` families (the 2026_07_01 batch sets the flag); REPA training still needs raw images, i.e. the JPEG path. The same `prepare_imagenet.sh` command runs whichever mode matches the server (parquet-direct if the shards are there, else download+materialise). `encode_latents_from_parquet.py` is shard-parallel across GPUs and per-file resume-safe.

### Evaluation (separate conda env with TensorFlow)
```bash
conda create -n fid_eval python=3.9 -y && conda activate fid_eval
cd evaluation && pip install -r requirements.txt
conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1.0

# The default auto mode uses GPU only when TensorFlow covers its architecture.
CUDA_VISIBLE_DEVICES=0 python run_eval.py /path/to/generated/images
# Pack PNGs to NPZ without running evaluator
python run_eval.py /path/to/generated/images --count 50000 --no-eval
```

`run_eval.py` requires contiguous `img<index>_class<label>.png` names starting
at zero, streams exactly `--count` images even when distributed sampling rounds
the directory up to a larger batch multiple, and propagates evaluator failures
as nonzero exits. Use `--save-npz` to retain the packed batch. Reference features,
statistics and radii are cached by default. Its paths are script-relative, so invoking it from the
repository root also works. The pinned historical TensorFlow build preserves
the prior metric stack and automatically falls back to CPU on newer
incompatible GPU architectures in `--eval-device auto`.

## Architecture

### Configuration System
- `config.py`: Global defaults using EasyDict. Defines base model configs (`DiT_S_config` through `DiT_XL_config`) and MoE-specific configs (`DiffMoE_DiT_*`, `TCDiT_*`, `ECDiT_*`).
- `configs/*.yaml`: Per-experiment overrides deep-merged onto `config.py` defaults at runtime via `deep_update()` in `utils.py`.
- **Config merging flow**: ProMoE models reuse base DiT configs (e.g., `ProMoE_TC_L` maps to `DiT_L_config` in `model_dict`). The YAML adds `MoE_config` as a nested dict under the base config key (e.g., `DiT_L_config.MoE_config`), which `deep_update()` merges in. This means MoE parameters are not in `config.py` for ProMoE — they come entirely from YAML.
- The YAML filename (minus extension) becomes `custom_cfg_name`, which determines the output subdirectory: `outputs/{model_name}/{custom_cfg_name}/` containing `checkpoints/`, `training.log`, `sample.log`, `tensorboard/`, and `sample/step{N}/`.

### Model Registry
`train.py`, `train_with_repa.py`, `train_with_MoS_repa.py`, and `train_with_mae.py` each define a `model_dict` mapping `model_name` strings to `(ModelClass, config_key)` pairs. `sample.py` merges all four dicts so it can sample from any model variant. Adding a new model requires an entry in the appropriate training script's `model_dict`. Note: `train.py` hosts most model families (base DiT, baselines, ProMoE-TC/EC, ProMoE_EC_BC batch-choice, ProMoE_EC_BC_hetero, proto_t timestep-conditioned-prototype (TC + EC-BC), anchor (R3-VAE), proto_choice (prototype-choice contrastive), lbcontra (load-balance-aware routing contrastive), dagfuse (DAG-MoE shared↔cond fusion), dagfuse_shared (shared-expert augmentation: dense/densenet/sharedroute/region), adepth (adaptive routed-FFN depth), lossfree (loss-free balancing bias), teacher-free Base-FDRR (`ProMoE_TC_B_FDRR`), lsreg (routing-contrastive label smoothing), capacity_combo (H/R/O/P), dino_route (DINO class-uncertainty load-aware routing), ecmix (Expert-Choice loss/steps mixed into TC training), global_center (global-batch routing-contrastive class centers), clean_route (routing distilled from a lower-noise teacher pass), corr_router (routing corrected from the model's own clean-latent estimate, alone and on clean_route), noise expert variants, expert contrastive); `train_with_MoS_repa.py` hosts MoS, MoS Naive, MoS Naive Choice (B/L/XL), MoS Naive Choice Sep, MoS Naive Choice Fused, MoS Naive Choice Blockwise, MoS Choice PerBlock, Multi-Align, Teacher-Affinity Multi-Align, SRSR Multi-Align, TCEG Multi-Align, FDRR Multi-Align (`ProMoE_TC_REPA_Multi_Align_FDRR_B`), and Cross-Attention variants (both standard REPA and MoS); `train_with_mae.py` only hosts group_align models.

### Model Hierarchy (in `models/`)
All model files follow the `models_*.py` naming convention. Key layers:

- **`modules.py`** — Shared building blocks: `Attention`, `PatchEmbed`, `TimestepEmbedder`, `LabelEmbedder`, `FinalLayer`, `MLP`/`Mlp`, `SwiGLU`, `MoeMLP`, `PrototypeMLP` (timestep-conditioned prototype generator for proto_t variants).
- **`models_DiT.py`** — Dense DiT baseline. `DiTBlock` uses AdaLN-Zero modulation (6-param per-sample conditioning from timestep+class). All ProMoE variants inherit this block structure.
- **Baselines**: `models_TCDiT.py` (Token-Choice MoE), `models_ECDiT.py` (Expert-Choice MoE), `models_DiffMoE.py` (capacity prediction).
- **`models_ProMoE_TC.py`** — Main proposed model. `SparseMoeBlock` implements two-step routing: (1) conditional routing separates uncond tokens (class=1000) to a dedicated expert, (2) prototypical routing assigns cond tokens via cosine similarity to learnable `cluster_centers`. Includes routing contrastive loss via `AddAuxiliaryLoss` autograd trick. `models_ProMoE_EC.py` is the Expert-Choice variant (recommended for DDPM).

**Variant families** (all extend ProMoE-TC):

| Family | Files | Training script | Key difference |
|--------|-------|----------------|----------------|
| Base FDRR | `_denoising_regret.py` | `train.py` | Teacher-free sparse first-order diffusion-MSE utility labels train one existing router's `cluster_centers`; no parameter/buffer or eval-path change. Training returns `(prediction, denoising_regret_loss)`, while eval returns the base tensor. |
| REPA | `_repa.py`, `_repa_shared.py`, `_repa_cond.py` | `train_with_repa.py` | MLP projectors align DiT features with frozen DINOv2 teacher |
| Dynamic REPA | `_repa_dyna.py`, `_repa_dyna_scale.py`, `_repa_dyna_select.py`, `_repa_dyna_only.py` | `train_with_repa.py` | Timestep-dependent REPA loss weighting/selection |
| Router REPA | `_repa_router.py`, `_repa_router_contra.py`, `_repa_routed.py`, `_repa_double_share.py` | `train_with_repa.py` | Alignment at router/prototype level instead of block output |
| MoS REPA | `_repa_MoS.py`, `_MoS_naive.py`, `_MoS_naive_choice.py`, `_MoS_naive_choice_.py` (sep), `_MoS_naive_choice_blockwise.py`, `_MoS_choice_per_block.py` | `train_with_MoS_repa.py` | `BlockRouter` selects which teacher blocks to align with per-token. Config ablation flags: `router_norm_type` (`"layernorm"` default / `"rmsnorm"`), `align_target` (`"block_output"` default / `"shared_expert"` — falls back to block output for dense blocks) |
| Fused MoS | `_MoS_naive_choice_fused.py` | `train_with_MoS_repa.py` | Fuses top-k teacher blocks via routing weights before alignment; shared Transformer+sigmoid `CoeffPredictor` (input: projected student features `z_proj` + conditioning) predicts per-token loss weight |
| Multi-Align | `_repa_multi_align.py`, `_repa_multi_align_affinity.py`, `_repa_multi_align_spectral.py`, `_repa_multi_align_expert_geometry.py`, `_repa_multi_align_denoising_regret.py` | `train_with_MoS_repa.py` | Per-token sigmoid coefficients from `AlignCoefficientPredictor`. Config ablation flag: `use_dynamic_coeff` (`True` default / `False` removes predictor, uses uniform weighting). TAR matches teacher/router affinities; SRSR assigns low/high teacher components to shared/routed branches; TCEG matches routed-expert/teacher centroid geometry; FDRR sparsely uses first-order diffusion-MSE utility labels to train one existing router's `cluster_centers`, with a within-image label roll as its control. |
| Hierarchical | `_hierar.py` | `train.py` | Sub-prototype hierarchical routing (`num_sub_prototype` sub-prototypes per expert, max-over-sub-prototype cos-sim, + sub-prototype diversity loss). Homogeneous experts. |
| Heterogeneous-Expert | `_hetero_expert.py`, `_hetero_expert_repa_dyna.py` | `train.py`, `train_with_repa.py` | Heterogeneous routed-expert widths (1x→3x linear ladder, mean 2x) + optional soft `cost_penalty` FLOPs regularizer. Token-choice routing unchanged. `_repa_dyna` sibling adds dynamic-REPA alignment. |
| Noise Expert | `_noise_expert.py`, `_noise_expert_proj.py`, `_noise_expert_ema.py` | `train.py` | Dedicated noise-level expert; EMA variant calls `update_noise_expert_ema()` after each optimizer step |
| Expert Contrastive | `_expert_contra.py` | `train.py` | Pairwise L2 repulsion on expert outputs or params |
| Group Align | `_group_align.py`, `_group_align_proj.py` | `train_with_mae.py` | Group alignment without REPA |
| Cross-Attention | `_repa_cross_global_pre.py`, `_repa_cross_global_block.py`, `_repa_cross_expert_local.py`, `_repa_cross_proto.py` | `train_with_MoS_repa.py` | Inter-token attention-weighted REPA alignment at different positions (pre-MoE, block, expert-local, prototype) |
| Cross-Attention MoS | `_repa_MoS_naive_choice_cross_global_pre.py`, `..._block.py`, `..._expert_local.py`, `..._proto.py` | `train_with_MoS_repa.py` | MoS + cross-attention alignment (combines block router teacher selection with cross-alignment) |
| Batch-Choice EC | `_EC_batch_choice.py`, `_EC_batch_choice_proto_t.py` | `train.py` | Expert-Choice over the batch-flattened cond-token pool: each expert picks top-k from `B_cond*S` tokens (capacity `k = B_cond*S/E * top_k`) rather than per-image (cf. `models_ProMoE_EC.py`). Dispatch via `torch.gather`/`index_add_`. Keys `ProMoE_EC_BC_B` / `ProMoE_EC_BC_B_proto_t`; forward() returns a plain tensor (`AddAuxiliaryLoss`). EC-family variants follow `models_ProMoE_EC_*.py` and inherit from `ProMoE_EC`, not `ProMoE_TC`. |
| Proto-T (timestep prototype) | `_proto_t.py` (TC), `_EC_batch_choice_proto_t.py` (EC-BC) | `train.py` | Replaces static `cluster_centers` with a per-sample timestep-conditioned prototype from `PrototypeMLP` (one per MoE block); the MoE block forward gains a `t_emb` arg so cos-sim routing runs in a noise-level-aligned space. Config flag `proto_t_update_mode` (default `"residual"` / `"direct"`). Keys `ProMoE_TC_B_proto_t` / `ProMoE_EC_BC_B_proto_t`; forward() returns a plain tensor. |
| Anchor (R3-VAE) | `_anchor.py` | `train.py` | Self-contained `ProMoE_TC` copy; each MoE block holds a learnable `anchor` vector `r`. Cond tokens are orthogonally projected off `r` (`x - ((x·r)/‖r‖²)·r`, R3-VAE Eq 1-2) before prototype cos-sim. Config flag `anchor_apply_mode`: `"routing"` (default; only the router sees `x_new`, experts/shared see `x`) or `"replace"` (router + routed + shared experts all see `x_new`; uncond untouched; the DiTBlock residual carries original `x`). **Not step-0-identical to base ProMoE** (anchor is randomly init'd with no zero-gate) → trained fresh, base checkpoints are non-strict-loadable. Key `ProMoE_TC_B_anchor`; forward() returns a plain tensor (`AddAuxiliaryLoss`). |
| Proto-Choice (contrastive) | `_proto_choice.py` | `train.py` | Self-contained `ProMoE_TC` copy; only the routing-contrastive loss changes (routing/experts/dispatch unchanged). Switches from token-choice to **prototype-choice InfoNCE**: each prototype selects its top-K (`K = ceil(contrastive_proto_choice_ratio · N_cond)`) most cos-similar cond tokens as the positive (their mean), remaining cond tokens as negatives; averaged over prototypes, no prototype-prototype term, no empty-cluster skipping. Sweep configs `_083`/`_125`. Key `ProMoE_TC_B_proto_choice`; forward() returns a plain tensor (`AddAuxiliaryLoss`). |
| LB-Contra (load-balance-aware) | `_lbcontra.py` | `train.py` | Self-contained `ProMoE_TC` copy; only the routing-contrastive loss changes (routing/experts/dispatch unchanged), injecting each codeword's token count to fight expert imbalance over a differentiable soft-assignment base (`q_t=softmax(cos/τ_route)` over all K prototypes; soft counts `ñ` **per-GPU local**). Config `lb_contra_mode`: `soft_only` (base only), `reweight` (per-row InfoNCE weighted by `(ñ_i)^(-lb_reweight_beta)`), `logit_adjust` (add `lb_logit_adj_tau·log(ñ_j)` to candidate logits, balanced-softmax), `balance_term` (add `lb_balance_lambda`·load term). Step-0-identical to base (no new params). Key `ProMoE_TC_B_lbcontra`; forward() plain tensor (`AddAuxiliaryLoss`). |
| DAG-Fuse (shared↔cond fusion) | `_dagfuse.py` | `train.py` | Self-contained `ProMoE_TC` copy; DAG-MoE structural fusion (arXiv 2606.01062, Eq 7-11) between role nodes {C = routed/conditional output, S = shared output} via a K=2 gated-edge `DAGFuseModule` (FusedRMSNorm → down_proj d→`d_g=64` → combined_proj → GELU gate + value sum over keys → **zero-init up_proj** → residual, `fusion_num_iter`=1). Only cond tokens; uncond untouched; shared always re-added. Config `fusion_arm`: `cond_from_shared` / `shared_from_cond` / `bidirectional` (iso-param — the module is identical, direction is the only variable). up_proj zero-init ⇒ step-0-identical (non-strict loadable). Key `ProMoE_TC_B_dagfuse`; forward() plain tensor. |
| Adaptive-Depth (MoD-style) | `_adepth.py` | `train.py` | Self-contained `ProMoE_TC` copy; per-block `depth_gate=Linear(d,1)` scores each cond token, **batch-flattened**, then a fixed quota routes bottom-q to **skip** (0 routed FFN, real compute saving), middle to **normal** (1, =base), top-q to **deepen** (2nd pass through the *same* top-1 expert). `#skip==#deepen` ⇒ routed passes = N_cond (**compute-conserving**). Config `alloc_mode=fixed_q`, `depth_q` (quota, annealed over `depth_warmup`). STE keep-gate (skip) + zero-init `deepen_gain` + zero-init `depth_gate` ⇒ step-0-identical (non-strict); `assert top_k==1`; DDP fake-grad touch avoids unused-param crash. Key `ProMoE_TC_B_adepth`; forward() plain tensor. |
| Loss-Free Balancing | `_lossfree.py` | `train.py` | Self-contained `ProMoE_TC` copy; DeepSeek loss-free balancing (arXiv 2408.15664): a per-prototype `expert_bias` **buffer (non-Parameter, no grad)** is added to the cond-token cos-sim for **top-1 selection only**; expert output weights use the **unbiased** cos-sim (zero interference gradient — orthogonal to the contrastive loss, which is unchanged). After each forward, no-grad update `b_i += bias_update_rate·sign(mean_c − c_i)` with cross-GPU `all_reduce`. Config `use_lossfree_bias`, `bias_update_rate` (u-sweep). Step-0-identical to base (bias init 0), non-strict loadable. Key `ProMoE_TC_B_lossfree`; forward() plain tensor. |
| LS-Reg (label smoothing) | `_lsreg.py` | `train.py` | Self-contained `ProMoE_TC` copy; only the routing-contrastive loss changes. Two `ls_apply` modes: `"label"` smooths the InfoNCE soft target by ε (per-codeword load-dependent when `ls_mode` is dynamic, constant when `fixed`); `"diag"` adds a `.detach()`ed load-proportional offset directly on the similarity-matrix diagonal (idea-1: overloaded codewords pushed +, `ls_diag_sign=-1` inverts). Step-0-identical to base ProMoE (no new params). Key `ProMoE_TC_B_lsreg`; forward() plain tensor (`AddAuxiliaryLoss`). |
| DAG-Fuse Shared (shared-expert augment) | `_dagfuse_dense.py`, `_dagfuse_densenet.py`, `_dagfuse_sharedroute.py`, `_dagfuse_region.py` | `train.py` | Self-contained `ProMoE_TC` copies that augment each MoE block's **shared-expert output** via a zero-init gated `SharedAugmentModule` (`fuse_mech` `dag`/`softmax`, `fuse_dim` d_g=64). Source differs per idea: `dense` = previous Dense block's output (MoE block-entry `x`); `densenet` = all previous MoE blocks' raw shared outputs (forward-local list, not detached); `sharedroute` = per-block router picks top-k (`fuse_top_k` 1/2) previous-MoE shared outputs; `region` = Block-AttnRes over previous fixed-size regions (`region_size`=3), `region_attach` `shared` (augment shared out) or `resid` (zero-init attn-residual on the main stream — structurally-but-not-behaviorally routing-preserving). `fuse_apply` `none`(=base)/`cond`/`all`. up_proj zero-init ⇒ step-0-identical (non-strict loadable). Keys `ProMoE_TC_B_dagfuse_{dense,densenet,sharedroute,region}`; forward() plain tensor. |
| Capacity-Combo (H/R/O/P) | `_capacity_combo.py` | `train.py` | Extends `_expert_contra.py` (kept intact for historical runs) with `CapacityAwareSparseMoeBlock`. Four training-only factors switched on per config: **H** heterogeneous routed widths at the original mean intermediate size, **R** token-count LS-Reg diagonal offset (`ls_balance_mode: token`), **O** expert-**output** exp(-L2/τ) repulsion, **P** width-invariant expert-**param** signature repulsion. A block listed for both O and P scores them separately (`dual_additive`) and weights them (`expert_contrastive_output_lam` / `_param_lam`, independent temperatures). **Inference compute is unchanged.** Only the full `HROP` arm was run, and it failed the 300K gate. Key `ProMoE_TC_B_capacity_combo`. |
| DINO-Route (load-aware) | `_dino_route.py` | `train.py` | DINOv2 is used **offline only** — `preprocess/build_dino_route_table.py` produces one per-ImageNet-class uncertainty scalar; no teacher feature enters the backbone and nothing is feature-aligned. At train time an uncertain class gets a small **detached** preference for experts whose recent conditional load is low; expert output weights keep the original cosine value. The table is contract-checked (`preprocess/dino_route_table_contract.py`: `table_version` + `table_method` + sha256), so a legacy config can never silently consume a corrected table. Arms: `uncertainty` / `margin_gate`, each with a `permutation_seed` label-shuffled control. Key `ProMoE_TC_B_dino_route`. |
| EC-Mix (TC + EC training) | `_ecmix.py` | `train.py` | Only the MoE block inherits from the untouched conference model (`SparseMoeBlock(models_ProMoE_TC.SparseMoeBlock)` reuses its construction, TC routing, TC forward and TC contrastive loss); the DiT and DiTBlock are written out in the file, and `ratio: 0` is bit-identical to `ProMoE_TC_B`. `ecmix_config.mode: loss` routes with TC every step and blends the routing-contrastive loss as (1−ratio)·TC + ratio·EC; `mode: step` makes a ratio share of training steps complete EC-BC steps (each expert takes the rank-local top `T/E` cond tokens; EC contrastive loss). Whether a step is an EC step is a pure function of the global step (train.py passes `training_step`); eval and sampling always run TC. Key `ProMoE_TC_B_ecmix`; forward() plain tensor (`AddAuxiliaryLoss`). |
| Global-Center (engineering) | `_global_center.py` | `train.py` | Only the MoE block inherits the untouched conference `SparseMoeBlock`, and it replaces just the routing-contrastive loss: the forward all-reduces each expert's token sum and count, so every rank contrasts the prototypes with the same global-batch class centers. Other ranks' sums enter as plain values (no gradient crosses processes); the gradient through the rank's own tokens is multiplied by the world size, so after DDP averages gradients the update equals one loss on the whole global batch. Token routing, forward, eval and sampling are unchanged, and a single process is bit-identical to `ProMoE_TC_B`. Key `ProMoE_TC_B_global_center`. |
| Regularizer combination | `_regcombo.py` | `train.py` | Only the MoE block inherits the untouched conference `SparseMoeBlock`. Three switchable knobs, each a line-for-line copy of a single-module model so a combination arm runs the code its single-module run did: **global class centers** (`global_center`, as `_global_center.py`), the **LS-Reg diagonal offset** (`ls_diag_*`, as `_lsreg.py`'s `diag` branch; `ls_count_scope: global` all-reduces the counts before the EMA), and **expert repulsion** `mean(exp(-L2/tau))` (`expert_contrastive_*`, as `_expert_contra.py`'s `param`/`output` modes; `expert_output_scope: global` all-reduces each expert's output sum and count and multiplies the local-token gradient by the world size). Unknown `MoE_config` keys are refused, and every collective runs on every rank before any early return. All knobs off is bit-identical to `ProMoE_TC_B` (`models/test_models_ProMoE_TC_regcombo.py` checks each equivalence). Key `ProMoE_TC_B_regcombo`; train.py logs `regcombo_*` diagnostics (LS offset, expert loss also as log10, pair distances, vector norm) and `regcombo/grad_norm_preclip`. |
| Clean-Route (routing distillation) | `_clean_route.py` | `train.py` | Only the MoE block inherits the untouched conference `SparseMoeBlock`. Every training step adds a no-grad teacher pass of the same model on the same latents at `sigma_a = teacher_sigma_ratio * sigma` with the student's own noise (ratio 0 = clean latents at t = 0); in every MoE block the student's cond-token routing `p = softmax(cos(h, cluster_centers) / align_temperature)` is pulled to the teacher's `q` by `align_lam * KL(q ‖ p)` (soft labels; the prototypes are shared and never detached, `q` is a fixed target). `contrastive_source: student` keeps the conference routing-contrastive loss; `teacher` computes it on the teacher's tokens and assignments, so it updates only the prototypes. Class dropout is drawn once for both passes and the teacher runs only on prototype-routed images. The training forward needs `clean_route_z` / `clean_route_noise` / `clean_route_sigma` (train.py passes them); eval and sampling run the conference forward. The teacher's weight casts are dropped from the autocast cache (`torch.clear_autocast_cache()`) before the student pass: autocast caches casts regardless of grad mode, so reused no-grad casts would leave the student's weights without gradient. `align_lam: 0` with `contrastive_source: student` is bit-identical to `ProMoE_TC_B`, also under bf16 autocast (`test/test_models_ProMoE_TC_clean_route.py`, which also runs two DDP steps). train.py logs `clean_route_*` diagnostics: summed align/contrastive losses, KL, top-1 agreement, entropies, gate mean, global max shares, per-image dominance, per-sigma-bin KL/agreement, per-block KL. Key `ProMoE_TC_B_clean_route`; forward() plain tensor (`AddAuxiliaryLoss`). |
| Corr-Router (routing correction) | `_corr_router.py`, `_clean_route_corr_router.py` | `train.py` | Every MoE block gets a corrector: four detached inputs (the patch embedding `x_embedder + pos_embed` of a reference clean-latent estimate `x0_hat`, the raw cosines `s`, `c = t_emb + y_emb`, the timestep embedding of the reference's noise level `sigma_ref`) projected to `hidden_dim` and summed, SiLU, then a zero-initialised linear map to a correction `delta` of the routed-expert scores. Experts are selected by the top-k of `s + delta` and weighted by `s_sel + delta_sel`; the routing-contrastive loss groups by that selection. Sampling: step 1 has no reference (`x0_hat = 0`, `sigma_ref = 1`), step i uses the previous step's conditional `x_{i-1} - sigma_{i-1} * v` (`sample.py`; the reference adds no forward). Training builds the reference per prototype-routed image: `no_reference_prob` selects student references for replacement (`zero` by default; see `null_class` below). It draws a gap `k` (thousandths of sigma) from `skip_intervals`; by default (`previous_state_mode: model_velocity`) two no-grad passes step back along the model's own velocity (`x_prev = x_t + (sigma_ref - sigma) * v(x_t)`, `x0_hat = x_prev - sigma_ref * v(x_prev)`), never from the clean latent (two same-noise points on the straight conditional path determine its clean end). The training-only `previous_state_mode: same_noise` ablation deliberately reintroduces that leak: it constructs `x_prev = (1 - sigma_ref) * z + sigma_ref * noise` from the exact current training pair, leaving one no-grad prediction at `x_prev` to form the reference. Gap/no-reference draws, stop-gradient, losses and sampling stay unchanged; the combo reuses its clean-route inputs and keeps its teacher pass. The coin and gaps come from `train._corr_router_generator`, seeded by (global seed, step, micro-step, rank) only, and the corrector is built under `fork_rng` after the conference init, so the first training step of a fresh model matches `ProMoE_TC_B` bit for bit (fp32 and bf16); from then on the corrector learns. `_clean_route_corr_router.py` puts the corrector on clean_route (`teacher_sigma_ratio` 0 only): the teacher routes uncorrected, the student's alignment uses `softmax((s + delta) / tau)`. A rank without prototype-routed tokens keeps the prototypes and the corrector in the graph with zero weight. `test/test_models_ProMoE_TC_corr_router.py` covers both (equivalence, both reference formulas and pass counts, default reference independence from the clean latent, gradient routing, two DDP steps in each mode). train.py logs `corr_router_*` global diagnostics: mean |delta|, switched-expert shares with / without a reference, gate mean and negative share, reference share, mean gap and null-reference share, per-sigma-bin and per-block values. Keys `ProMoE_TC_B_corr_router` / `ProMoE_TC_B_clean_route_corr_router`; forward() plain tensor (`AddAuxiliaryLoss`). |
| Dual-Reg (LS-Reg + expert regularizer) | `_dualreg.py` | `train.py` | Only the MoE block inherits the conference `SparseMoeBlock`. Two independent switches: the LS-Reg diagonal offset (`ls_diag_strength`, a line-for-line copy of `_lsreg.py`'s `diag` branch, EMA buffer included) and an expert representation regularizer (`expert_reg_lam`) that pushes apart each routed expert's mean output over its tokens. `expert_reg_form: cosine` (default) centres the pooled vectors and targets the regular simplex (`target = -1/(K-1)`); `l2` is the historical `exp(-L2/tau)` repulsion, kept only for reproduction because it decays to ~0 within the first steps. The regularizer's gradient never reaches the router. Both off = `ProMoE_TC_B`; `expert_reg_lam: 0` = `ProMoE_TC_B_lsreg` diag mode (tested in `models/test_models_ProMoE_TC_dualreg.py`). Key `ProMoE_TC_B_dualreg`. |
| Image-Shared (image-wise experts) | `_image_shared.py`, `_shared_plus_cond_image.py` | `train.py` | Each MoE layer pools every image with one learned cross-attention query + Linear, then routes the whole image by cosine similarity to learned image prototypes (`num_image_experts`, `image_top_k`), with an image-level routing-contrastive loss (`image_routing_contrastive_lam` / `_temperature`). `_image_shared.py` **replaces** the shared expert with this pool (cond and uncond images both use it). `_shared_plus_cond_image.py` **keeps** the shared expert and adds image experts for conditional images only, with independent widths (`image_expert_intermediate_size` etc.) so the FFN budget can be apportioned. `image_expert_backend` `bmm` (default) / `loop` give identical routing; FLOPs counting switches to `loop`. Keys `ProMoE_TC_B_image_shared` / `ProMoE_TC_B_shared_plus_cond_image`. |
| Phase-Metric (config flag on base) | `models/phase_metric.py` | `train.py` | **Not a separate model file** — `PhaseConditionedRoutingMetric` is imported by `models_ProMoE_TC.py` and enabled per-config via `MoE_config.phase_metric_config.enabled`. A bounded low-rank trilinear residual over the existing token↔prototype cosine affinity, conditioned on the scalar diffusion phase through Fourier bands. The phase projection is zero-init ⇒ step-0 routing and active-expert count are unchanged. `shuffle_timestep: True` is the built-in control arm. Model key stays `ProMoE_TC_B`. |
| Ablations | `_sigmoid.py`, `_symmetric.py` | `train.py` | Routing gating variants |

**REPA model forward() behavior**: Returns `(pred, zs_proj)` during training (eval returns only `pred`). The `_repa_shared.py` variant aligns shared expert output specifically — requires `encoder_depth` to point to a MoE block.

### Auxiliary Loss Convention

All four training entrypoints use `backward_with_auxiliary_loss` from `models/auxiliary_loss.py`.
It multiplies the gradients injected by `AddAuxiliaryLoss` by the current GradScaler scale
divided by `grad_mix`, using a scaler factor of 1 when the scaler is disabled.

Model `forward()` returns either a plain tensor (DiT) or a tuple for models with auxiliary losses:
- **DiffMoE**: Returns `(pred, "Capacity_Pred", layer_idx_list, ones_list, pred_c_list, loss_weight)`. Training loop computes BCEWithLogitsLoss for capacity prediction.
- **ProMoE**: Uses `AddAuxiliaryLoss` autograd function to inject contrastive loss gradients directly into the forward pass — returns a plain tensor but the auxiliary loss gradient flows through automatically.
- **ProMoE-REPA**: Returns `(pred, zs_proj)` during training. The training loop in `train_with_repa.py` computes `compute_repa_loss(teacher_z, zs_proj)` and adds it weighted by `proj_coeff`. Total loss = MSE + REPA loss * `proj_coeff` + routing contrastive loss (via autograd).
- **ProMoE-MoS-REPA**: Returns `(pred, mos_repa_loss)` during training, where `mos_repa_loss` is a scalar computed inside the model (weighted cosine similarity across selected teacher blocks). The training loop in `train_with_MoS_repa.py` multiplies by `proj_coeff` (default 0.5). Total loss = MSE + mos_repa_loss * `proj_coeff` + routing contrastive loss (via autograd). Note: `teacher_all_z` (all teacher block features) is passed to forward; the model selects which teacher blocks to align with via its router.
- **ProMoE-Multi-Align**: Returns `(pred, repa_loss)` during training. Similar to MoS-REPA but aligns with teacher last layer only; `AlignCoefficientPredictor` produces per-token sigmoid coefficients that weight the alignment loss. When `use_dynamic_coeff=False`, the predictor is removed and alignment uses uniform weighting (plain mean of negative cosine similarity). The TAR, SRSR, TCEG, and FDRR siblings return a third `teacher_affinity_loss`, `spectral_responsibility_loss`, `expert_geometry_loss`, or `denoising_regret_loss`. The outer loop dispatches that value by registered family and weights it with top-level `teacher_affinity_coeff`, `spectral_responsibility_coeff`, `expert_geometry_coeff`, or `denoising_regret_coeff`; at most one may be positive in an experiment arm. All are trained via `train_with_MoS_repa.py`. FDRR model-level controls are the `denoising_regret_*` fields for block, probe interval/token ratio, challenger mode, confidence quantile, temperature, warm-up/ramp, label roll, seed, and epsilon. FDRR suppresses `AddAuxiliaryLoss` only during its inner diffusion-MSE gradient query; normal outer backward keeps routing-contrastive gradients. Its official launch gate uses probe v4, the exact six-case `fdrr_gate_v1` manifest, a Base Multi-Align checkpoint at step >=10K, and matching loaded/canonical checkpoint steps; the separate Base-shape overhead/memory gate is still mandatory.
- **ProMoE-Fused-MoS-REPA**: Returns `(pred, mos_repa_loss)` during training. Like MoS-REPA but fuses top-k teacher block features (weighted sum using routing weights, no re-normalization) before computing cosine similarity. A shared `CoeffPredictor` (Transformer + sigmoid, input = projected student features `z_proj` + conditioning `c`) predicts per-token loss weight. Trained via `train_with_MoS_repa.py`.
- **ProMoE-Cross-Attention**: Returns `(pred, cross_align_loss)` during training. The cross-alignment loss uses attention weights (global, block-level, expert-local, or prototype-based) to weight the cosine similarity between student projections and teacher features. Computed inside the model via `compute_cross_align_loss()`. Trained via `train_with_MoS_repa.py` with same `proj_coeff` weighting.
- **ProMoE-EC-BC / proto_t**: Both keep the `AddAuxiliaryLoss` plain-tensor return convention. proto_t additionally threads the timestep embedding through every block (`block(x, c, labels, t)` → MoE `forward(..., t_emb)`) so prototypes are regenerated per-timestep; preserve this `t_emb` arg in any proto_t-derived variant.

### REPA Module (`repa/` vs `REPA/`)
- `repa/` (lowercase) — ProMoE's REPA integration: encoder loading, loss computation, used by `train_with_repa.py`.
- `REPA/` (uppercase) — Separate standalone REPA subproject (original codebase). Treat changes there as scoped work independent from ProMoE.
- `repa/encoder.py` — Loads frozen DINOv2 teacher encoders (`dinov2-vit-{b,l,g}` and `dinov2reg-vit-{b,l,g}`). Downloads via torch.hub on first use, caches to `pretrained_ckpt/encoder/`. Handles positional embedding resampling for target resolution.
- `repa/loss.py` — `compute_repa_loss(z_teacher, z_student_list)`: negative cosine similarity between teacher patch features and projected student features, averaged across alignment points.
- `repa/encoder.py` also provides `extract_all_teacher_block_features()` (returns features from all intermediate blocks, used by MoS training) and `get_num_teacher_blocks()` (returns block count for a given encoder type).
- `train_with_repa.py` — Extended training loop that loads raw images alongside VAE latents, extracts teacher features with `extract_teacher_features()`, and adds REPA projection loss to the total loss.

### REPA Parameters — Two-Level `repa_config` Gotcha
YAML files have **two** `repa_config` blocks with different scopes — this is the most common source of config bugs:
- **`DiT_B_config.repa_config`** (nested under the model config key) — read by the model at init time. Controls projectors (`encoder_depth`, `z_dims`, `projector_dim`), router REPA settings, and MoS-specific knobs (`align_blocks`, `num_teacher_blocks`, `mos_top_k`).
- **Top-level `repa_config`** — read by the training loop. Controls `enc_type` (teacher encoder to load) and `proj_coeff` (REPA loss weight). `enc_type` must match between both levels.

For MoS variants, `num_teacher_blocks` is auto-injected by `train_with_MoS_repa.py` if not specified. See existing YAML configs for the full parameter set.

### Cross-Alignment Stability Constraints
Cross-alignment variants (`cross_global_pre`, `cross_global_block`, `cross_expert_local`, `cross_proto`, and their MoS counterparts) have two constraints any new variant must preserve:

1. **Clamp `cos_sim` to `[-1, 1]` after `F.normalize + torch.bmm`.** Under bf16 autocast, `rsqrt` and `matmul` precision can produce cosine similarities slightly outside `[-1, 1]`, which accumulates into loss spikes and eventual MSE divergence (observed in plans 04, 08 crashes). Every `compute_cross_align_loss` / `compute_cross_mos_repa_loss` in the 8 cross-alignment models applies `.clamp(-1.0, 1.0)` after `torch.bmm(z_proj_norm, teacher_norm.T)`.

2. **Detach the block output before feeding it to a block-wise weight-prediction module.** For `cross_global_block` and `cross_expert_local` variants (both standard and MoS), the attention module that predicts cross-alignment weights consumes the aligned DiT block's output `x`. Without `x.detach()`, two gradient paths leak into the same block: the projection path (which pushes features toward teacher) and the attention path (which pushes features to differentiate same-expert tokens for sharp attention). This creates gradient conflict and manifests as early MSE spikes (plan 03: step ~9890) or late MSE divergence (plan 02: step ~371k). The fix: call the attention module with `x.detach()` (e.g. `self.expert_local_attn(x.detach(), mask)`), keep the projection call on the original `x`. The attention module's internal parameters still receive gradient via `cross_align_loss`; only the gradient flow back into the DiT block is cut. `cross_global_pre` variants are exempt because they apply attention to the initial patch embedding (before any DiT block), and `cross_proto` variants are exempt because their weights come from MoE routing (`_proto_sim`) rather than a dedicated weight-prediction module.

See `collapse_smoking_test/crash_diagnosis_report.md` for the full investigation.

### TrainingMonitor (Crash Diagnosis Utility)
`utils.py` exposes a `TrainingMonitor` class that captures the precursor signals relevant to the cross-alignment crashes above (attention-row collapse, exploding projector features, runaway per-group grad norms, routing collapse, loss jumps). It is designed to be wired into a crashed model's re-run with minimal changes:

```python
from utils import TrainingMonitor
monitor = TrainingMonitor(model, logger=logger, log_every=cfg.log_interval,
                          enabled=(rank == 0), writer=tb_writer)
# inside the training loop, AFTER backward() + clip_grad_norm_, BEFORE zero_grad():
monitor.on_step(step, losses=logged_loss_dict)
```

Pass the existing `SummaryWriter` as `writer=` to mirror every stat to TensorBoard under the `monitor/{grad,attn,proj,coeff,router,cc,cross}/...` namespaces alongside the periodic text log. Omit it to log only to the logger.

Mechanics — all non-invasive, no model code changes required:
- Installs `forward_hook`s by **class name** on `ExpertLocalAttention` / `BlockAlignAttention` / `GlobalPreAttention` (attention maps), `CoeffPredictor` / `AlignCoefficientPredictor` (per-token sigmoid coefficients), and `BlockRouter` / `PerBlockRouter` / `AdaLNRouter` (router outputs — dispatched per class because the three have different output shapes and softmax conventions).
- Auto-detects any top-level `nn.ModuleList` whose attribute name ends in `projectors` — covers `projectors`, `mos_projectors`, `align_projectors`, `router_projectors`.
- Iterates `named_parameters()` each step for grad-norm stats grouped by param-name substring (attn_modules / projectors / block_router / coeff_predictor / capacity_predictor / cluster_centers / shared_expert / moe_experts / backbone). Frozen params (`requires_grad=False`, e.g. `pos_embed`, `noise_expert_ema` params) are skipped.
- `cluster_centers` is a parameter inside each `SparseMoeBlock` (NOT on the top-level DiT), so stats are aggregated via `named_parameters()` traversal, not a top-level attribute lookup.
- `ExpertLocalAttention` uses masked softmax + `nan_to_num(0)`, which produces fully-zero rows for uncond tokens (labels==1000) by design (~10% under CFG). The attention hook filters to "active rows" (`row_sum > 1e-4`) before computing min/max, and reports `inactive_frac` as a benign diagnostic instead of an alert.
- Dense DiT / non-MoE / non-REPA models degrade gracefully — no hooks are installed, only backbone grad norms are reported.
- Every stat path is wrapped in try/except so a monitoring bug cannot take the training run down.

### Key MoE Parameters (in YAML `MoE_config`)
Core parameters: `num_routed_experts` (typically 12), `top_k` (experts per token, default 1), `use_shared_expert`/`use_uncond_expert`, `interleave` (alternate MoE/dense layers).

- `ProMoE_TC_B_shared_plus_cond_image` supports token `top_k` in
  `[1, num_routed_experts]` and `image_top_k` in `[1, num_image_experts]` (default 1).
  The `e4_token_top2` ablation uses 12 token experts and four image experts;
  token/image/shared/unconditional FFN widths are all 1536. Conditional FFN
  matrix work matches base Top-3 plus shared; unconditional images still use
  shared plus one dedicated expert. Pooling/router work and total parameters
  are additional. The existing Top-1 configs keep their original behavior.
  Its `e4_image_top2` counterpart selects one token expert and two image experts,
  preserving the expert pools, FFN widths and total trainable parameter count
  (367,743,008). Conditional/unconditional FFN width sums remain 6144/3072.
  Both image experts' outputs are weighted by raw cosine scores and summed;
  image contrastive guidance uses both assignments. Both image model families
  expose `image_top_k`, with the same parameter/state-dict layout across values.

- `proto_t_update_mode` (proto_t variants only): `"residual"` (default; `prototype_t = cc + MLP(concat(cc, t_emb))`, fc2 zero-init so step 0 == base ProMoE) or `"direct"` (`proto_proj(cc) + MLP(...)`, identity-init `proto_proj`, adds ~3.5M params). Both are step-0-identical to base ProMoE.
- `anchor_apply_mode` (anchor variant only): `"routing"` (default; anchor-removed tokens feed only the router) or `"replace"` (anchor-removed tokens feed router + routed + shared experts). The per-block `anchor` parameter is random-init'd (no zero-gate), so this variant is **not** step-0-identical to base ProMoE — train fresh, don't resume from base ProMoE checkpoints. `anchor_eps` (default `1e-6`) stabilizes the `‖r‖²` denominator.
- `contrastive_proto_choice_ratio` (proto_choice variant only, default `0.1`): fraction of cond tokens each prototype claims as its positive set, `K = ceil(ratio · N_cond)`. Sweep configs use `0.083`/`0.125` (filename suffixes `083`/`125`). Step-0-identical to base ProMoE (only the contrastive loss formulation differs).
- `lb_contra_mode` (lbcontra variant only): `soft_only` | `reweight` (param `lb_reweight_beta`, e.g. 0.25/0.5/1/2) | `logit_adjust` (param `lb_logit_adj_tau`, e.g. 0.5/1/2/4) | `balance_term` (param `lb_balance_lambda`, e.g. 0.001…1). Only the routing-contrastive loss changes; step-0-identical to base ProMoE.
- `fusion_arm` (dagfuse variant only): `cond_from_shared` (default) | `shared_from_cond` | `bidirectional`; `fusion_num_iter` (default `1`) is the number of gated-edge iterations. up_proj is zero-init so step-0-identical to base ProMoE (non-strict loadable, adds `DAGFuseModule` params).
- `alloc_mode` / `depth_q` / `depth_warmup` (adepth variant only): `alloc_mode=fixed_q`; `depth_q` is the skip=deepen quota fraction (e.g. 0.1…0.4, annealed from 0 over `depth_warmup` steps, default 5000). `depth_gate`+`deepen_gain` zero-init ⇒ step-0-identical (non-strict). Requires `top_k==1`. Eval uses the checkpoint's quota too, but a sampling forward shares one timestep, so the quota forces exactly q skipped / q deepened tokens at every step, while training batches mix timesteps and the learned split moves with t. `depth_infer_thresholds` (eval only, ignored in training) gives one calibrated `[skip, deepen]` score pair per MoE block, from `scripts/adepth/calibrate_depth_thresholds.py`, so each token is classified by its own score as in training.
- `use_lossfree_bias` / `bias_update_rate` (lossfree variant only): `use_lossfree_bias` (default `False`) enables the per-prototype `expert_bias` buffer on top-1 selection; `bias_update_rate` is the DeepSeek update step `u` (sweep `1e-4`/`1e-3`/`1e-2`, paper-best ≈`1e-3`). Buffer is non-trainable (no grad), step-0-identical to base ProMoE (non-strict loadable).
- `ls_mode` / `ls_apply` (lsreg variant only): `ls_apply` `"label"` (default; soft-target label smoothing on the InfoNCE) with `ls_mode` `off`/`fixed`(const ε=`ls_eps_base`)/`dyn_both`/`dyn_under`/`dyn_over` (load-dependent ε from `ls_slope`, `ls_eps_cap`, `ls_load_map` `linear`/`invsqrt`, `ls_warmup`), or `ls_apply` `"diag"` (idea-1: `.detach()`ed load-proportional offset on the similarity diagonal, `ls_diag_strength` sweep, `ls_diag_sign` `+1` original / `-1` inverse). `train.py` logs realized mean ε to TensorBoard (`lsreg/mean_eps`). Step-0-identical to base ProMoE (no new params).
- `fuse_apply` / `fuse_mech` / `fuse_dim` (dagfuse_shared variants only): `fuse_apply` `none`(=base)/`cond`/`all` gates which tokens the shared-output augmentation touches; `fuse_mech` `dag`/`softmax` picks the `SharedAugmentModule` combiner; `fuse_dim` (d_g, default 64) is the gating bottleneck. `sharedroute` adds `fuse_top_k` (1/2); `region` adds `region_size` (default 3) and `region_attach` (`shared`/`resid`). up_proj zero-init ⇒ step-0-identical to base ProMoE (non-strict loadable).
- `phase_metric_config` (any `ProMoE_TC`-derived model): `enabled` (default `False`), `rank` (8), `num_fourier_bands` (4), `num_train_timesteps` (1000), `scale` (0.25), `init_seed` (1729), plus `shuffle_timestep` (control arm: every image is routed with the phase of an unrelated timestep drawn from the training distribution, the same way in training and sampling; it replaced a within-batch roll on 2026-10-21, which was a no-op at sampling because a sampling batch shares one timestep). Zero-init phase projection ⇒ step-0-identical to base ProMoE.
- `dino_route_config` (dino_route variant only): `enabled`, `mapping` (`correct` vs the legacy arm), `table_path` + `table_version` + `table_method` (the three must satisfy `preprocess/dino_route_table_contract.SUPPORTED_TABLE_CONTRACTS`; declaring one of version/method without the other is an error, and omitting both pins the legacy contract), `num_classes`, `strength` (e.g. 0.08), `ema_decay` (0.99, recent conditional-load EMA), `permutation_seed` (label-shuffled control).
- `ecmix_config` (ecmix variant only): `mode` (`loss` / `step`), `schedule` (`constant` / `cosine`), `ratio` (EC loss weight or EC-step share; the start value of the cosine schedule), `anneal_steps` (cosine only; the ratio reaches 0 there). A constant share spaces EC steps exactly evenly (5% = one step in every 20). train.py logs `ecmix_ratio`, `ecmix_ec_step`, the TC-assignment load CV / max share / active experts, and both contrastive losses.
- capacity_combo factors (capacity_combo variant only): **H** `hetero_expert` + `hetero_min_ratio`/`hetero_max_ratio`; **R** `ls_balance_mode` (`"off"` or `"token"` = historical diagonal LS-Reg) + `ls_diag_sign`/`ls_diag_strength`/`ls_ema_beta`; **O/P** `expert_output_blocks`/`expert_param_blocks` choose the blocks for each view (a block in both lists runs `dual_additive`, a block only in the param list runs `param_signature`), with `expert_contrastive_output_lam`/`_param_lam` (0.5/0.5), independent `expert_contrastive_output_temperature`/`_param_temperature` (0.5/0.7), and `expert_contrastive_signature_bins` for the P signature length.

- `clean_route_config` (both clean_route models; under `DiT_*_config`, next to `MoE_config`): four keys are required -- `contrastive_source` (`student` / `teacher`), `teacher_sigma_ratio` (in [0, 1); 0 = clean teacher at t = 0), `align_lam` (>= 0) and `align_temperature` (> 0, used for KL, hard CE and KL diagnostics). Optional nonnegative integer `align_start_step` and `align_warmup_steps` default to zero, preserving the fixed coefficient. Before start the alignment weight is zero; with zero warmup it switches to `align_lam` at start, otherwise it rises linearly from zero at start to `align_lam` at start + warmup. `train.py` passes the absolute optimizer `training_step` (shared across accumulation micro-batches and restored on resume); scheduled training requires it, eval ignores it. The schedule scales the selected alignment objective. FM and student contrastive remain active, and teacher passes still provide diagnostics while the weight is zero. `clean_route_align_weight` logs the effective coefficient. Optional string `align_block_reduction` accepts `sum` (default) or `mean`; `mean` divides each block's alignment coefficient by the total number of MoE blocks, and the summed diagnostic is the actual injected loss. Optional string `align_loss_type` accepts `kl` (default), `mse` (squared L2 on raw scores), `centered_mse` (subtract the per-token expert mean separately from student and teacher scores before squared L2), `centered_l1` (same per-token centering followed by L1 distance), or `hard_ce` (cross-entropy against the teacher's top-1 expert index at `align_temperature`); `dual_teacher` and `projector` accept only `kl`, and diagnostic `clean_route_kl` remains logged across modes. No model parameters/buffers are added. The clean-route + corr_router model accepts two mutually exclusive flags, both False by default. Across all objectives, `align_detach_correction` uses `base_scores + correction.detach()` and `align_detach_base` uses `base_scores.detach() + correction` for alignment only. Routing and FM keep both terms differentiable. Standalone clean_route rejects both flags. Unknown keys are refused, as are `load_balance_loss_coef > 0`, `phase_metric_config.enabled` and `init_MoeMLP`.
  The [2026-12-22 batch](scripts/_run_times/2026_12_22/commands.md) lists seven fresh four-GPU runs on `{e, h, Δσ}` in priority order. Both auxiliary null-class passes stay under `no_grad`.

  1. B `align_centered_mse` changes only the December 21 B `align_mse` objective to `centered_mse` at weight `0.005`. Centering applies to alignment only. Routing and gates use `s + δ`, and KL diagnostics use temperature `0.07`.
  2. B `align_centered_l1` replaces row 1's squared L2 with a per-token sum of absolute differences after centering and uses `align_lam: 0.001`.
  3. B `align_lam0p005` sets `align_lam: 0.005` (×10).
  4. B `align_lam0p00005` sets `align_lam: 0.00005` (÷10).
  5. B `no_align_no_input_detach` adds only `detach_inputs: false` to the December 21 B `no_align` control (`align_lam: 0.0`). FM gradients through the corrector can reach `x_embedder` via `e` and preceding DiT blocks via `h`.
  6. L `no_align` changes only `align_lam: 0.0` in the December 19 L `ref_token_delta_sigma` YAML. Omitting `detach_inputs` keeps its default `true`.
  7. L `no_align_no_input_detach` adds only `detach_inputs: false` to row 6, matching the mechanism of row 5.

  Rows 3 and 4 change only `clean_route_config.align_lam` relative to the December 19 B `ref_token_delta_sigma` KL control. The two new weights, that control and December 21 B `no_align` give four points (`0`, `0.00005`, `0.0005`, `0.005`). The three positive KL weights differ by a factor of 10 between neighbors.

  Evaluate CFG 1.0 and 1.5 with 50K samples each. B runs 1–5 require both 300K FIDs strictly below 30.86 and 9.73 respectively to continue the same run to 500K. Recheck the gate on resume. L runs 6 and 7 continue from their own checkpoints to 500K after valid 300K FID and IS at both CFGs, without a FID threshold. Recheck the 300K results on resume and evaluate both CFGs again at 500K.
  The 2026-10-30 standalone clean-route student_ratio0 ablations use final `align_lam: 0.0005`: `align_delay100k` sets start=100000, warmup=0; `align_warmup200k` sets start=0, warmup=200000. Both train fresh on four GPUs to 300K, evaluate, resume to 500K, then evaluate again. Each checkpoint uses CFG 1.0/1.5 with 50K images each, against the existing fixed-weight control.

- `corr_router_config` (corr_router variants only; under `DiT_*_config`, next to `MoE_config`): three keys are required -- `hidden_dim` (int >= 1, the corrector's hidden width), `skip_intervals` (distinct ints in [1, 1000), the training gaps in thousandths of sigma: one Euler step of a `1000 / k`-step sampler) and `no_reference_prob` (in [0, 1), the per-image probability of replacing a prototype-routed student's reference). Optional `previous_state_mode` is `model_velocity` (default, two no-grad reference passes) or `same_noise` (reuse the current latent/noise pair at the selected higher noise level, then one no-grad reference pass; this leaks the clean end by construction and exists only as an ablation). The plain model receives `corr_router_z` / `corr_router_noise` from train.py; the combo reuses `clean_route_z` / `clean_route_noise`. Optional boolean `use_reference_embedding` and `use_score_input` default to True; setting either False feeds zeros into that projection in both training and sampling, preserving the projection graph and raw-plus-correction routing. Optional boolean `reference_velocity_use_corrector` defaults to True; setting it False makes the training reference-generation auxiliary passes use `reference=None` and pure base routing, while formal student and sampling forwards remain corrected. Optional string `gate_score_source` accepts `corrected` (default), `base`, or `decoupled`; `base` and `decoupled` are permitted only on the clean-route KL combination and leave top-k selection on `s + delta` while gating the FFN with `s[topk_idx]` (`base`) or `s[topk_idx] + gate_delta[topk_idx]` (`decoupled`, from a separate zero-initialized per-expert `gate_out` head sharing `SiLU(hidden)` with optional positive finite `gate_delta_bound` scaled-tanh clamping). Optional `reference_time_mode` accepts `sigma_ref` (default), `log_gap`, or `delta_sigma`. The default uses the backbone timestep MLP. Both relative modes require `use_reference_sigma_input: true` (the default) and bypass that MLP. `log_gap` uses the fixed 66-dimensional log-gap encoding. `delta_sigma` directly applies the standard sinusoidal embedding to `1000 * max(sigma_ref - sigma, 0)` at the backbone width D, preserving the `sigma_ref` projection shape. The independent `use_condition_input` flag (default True) controls only the corrector’s `t + y` input. Unknown keys are refused, as are `router_weight_mode` other than `identity`, `use_uncond_expert: False` (sampling gives the uncond pass no reference), `load_balance_loss_coef > 0`, `phase_metric_config.enabled` and `init_MoeMLP`.
  `reference_dropout_mode` is `zero` (default: an all-zero reference with `sigma_ref=1`) or `null_class`
  (`reference_mode: previous` only, with either previous-state construction; requires the null
  class embedding from `class_dropout_prob > 0`). The null mode retains the same previous state and
  reference sigma, predicts the endpoint velocity with the null label for the selected student
  references, and keeps the estimated teacher's estimates conditional. Only the training reference
  changes. If enabled, `zero_reference_at_t1000` overrides either mode at exactly the current
  timestep 1000 and does not mask the estimated teacher. Null estimates count as valid references;
  `corr_router_null_ref_frac` separately reports their fraction of prototype-routed student images.
  `delta_bound` is an optional positive finite scale for tanh on the correction logits.
  `delta_zero_mean` then optionally centers each token's correction across experts.
  `use_reference_dwconv` adds a shared zero-initialized depthwise residual before position embeddings and requires `use_reference_embedding`.
  `use_token_input` projects the current token into the corrector (detached unless `detach_inputs: false`). Optional boolean `detach_inputs` defaults to `True`; setting `False` removes `.detach()` from the active corrector backbone inputs (`e`, `s`, `c`, `r` in `sigma_ref` mode, and `h`) while keeping auxiliary reference passes under `no_grad`. The first four options default to off.

- regcombo knobs (regcombo variant only): `global_center` (bool); `ls_diag_strength` / `ls_diag_sign` / `ls_ema_beta` and `ls_count_scope` (`local` = source behaviour, `global` = all-reduced counts; needs a strength > 0); `expert_contrastive_mode` (`param` / `output`), `expert_contrastive_lam`, `expert_contrastive_temperature`, `expert_contrastive_include_bias`, `expert_contrastive_blocks` (0-based DiT block indices that must be MoE blocks; a weight without blocks, or blocks without a weight, is an error) and `expert_output_scope` (`local` / `global`, output mode only).

Constraints to know:
- For the `repa_router` model, `routing_contrastive_lam` defaults to **0** (a default kwarg, not an assert) — the model expects the contrastive term off since alignment happens at the router level. For `repa_router_contra`, it is the total budget shared between REPA alignment and contrastive via linear handoff over `router_loss_decay_steps`.
- `expert_contrastive_blocks` must all be MoE blocks (asserted at init).
- `noise_expert_ema` model: noise expert params are `requires_grad=False` and updated via EMA — excluded from optimizer.

### Training Pipeline (`train.py`)
- PyTorch DDP for multi-GPU distributed training via `mp.spawn`. The YAML `gpu_ids` field sets `CUDA_VISIBLE_DEVICES` and determines the DDP world size (`gpus_per_machine`).
- Training hyperparameters (`lr`, `total_train_batch_size`, `weight_decay`, `num_steps`) are per-YAML — `config.py` only has framework defaults like `max_grad_norm`, `betas`, `weighting_scheme`.
- Logit-normal timestep sampling (SD3-style) with Rectified Flow objective
- Mixed precision with bfloat16; gradient clipping at `max_grad_norm=0.5`
- EMA model maintained for stable generation
- Supports both raw image loading and pre-computed VAE latents (`use_pre_latents=True`)
- Optional structured batch sampling (opt-in, default off, `train.py` only): top-level `structured_batch_sampling: True` swaps `DistributedSampler` for `StructuredDistributedBatchSampler` (utils.py). Each batch is one of two cases, mixed by `structured_batch_case1_prob` (default 0.5): case 1 = random classes + a single broadcast timestep (varies class, fixed t); case 2 = a single random class + per-sample timesteps (fixed class, varies t). The loop detects case 1 via labels-not-all-equal and broadcasts the per-image t/sigma. Reuses the `ProMoE_TC_B` / `ProMoE_EC_BC_B` models (no new model class); default False keeps training bit-identical. Configs `004_ProMoE_B{,_EC_BC}_structbatch.yaml`, scripts under `scripts/structured_batch/`.
- Loss = MSE reconstruction + auxiliary losses (routing contrastive for ProMoE, capacity prediction for DiffMoE, expert contrastive for expert_contra)
- After each optimizer step, `train.py` calls `model.module.update_noise_expert_ema()` if the model exposes it (noise_expert_ema models). Noise expert parameters are excluded from the optimizer (`requires_grad=False`).
- Set top-level `save_ckpt_interval: 10000` in every new training YAML, including copies and fresh reruns. Save every 10K steps to `outputs/{model_name}/{custom_cfg_name}/checkpoints/` for analysis and recovery. Preserve existing configs on resume and keep evaluation schedules unchanged.
- Rank 0 writes TensorBoard scalars on `log_interval` steps (`write_loss_dict_to_tensorboard`, `write_hw_metrics_to_tensorboard`, `write_step_timing_to_tensorboard`) through `KeepOpenSummaryWriter`, which holds the event file open behind a 1 MiB buffer (avoiding both per-step GPU→CPU scalar synchronizations on non-log steps and per-record open/close stalls on network mounts like CubeFS). `train_with_repa.py`, `train_with_MoS_repa.py` and `train_with_mae.py` still use the stock writer.

### Sampling Pipeline (`sample.py`)
- FlowMatchEulerDiscreteScheduler from diffusers
- Classifier-free guidance: runs cond and uncond forward passes separately (not batched together), applies `guidance_scale * (cond - uncond) + uncond`
- corr_router models (`is_corr_router_model`) get, from the second step on, the previous step's conditional clean-latent estimate as `corr_reference_x0` / `corr_reference_sigma` (`models_ProMoE_TC_corr_router.sampling_reference`); the uncond pass gets none. Other models sample unchanged
- In `reference_mode: previous`, sampling can set `corr_skip_first_step_corrector: true` to use base routing on the first conditional pass. The flag defaults to false. Its sample folder gains `_skip_step0` unless the YAML selects a separate inference output bucket.
- Loads EMA weights (`ema_model_state_dict`) from checkpoints for sampling
- Checkpoint selection: if `step_list_for_sample` is set, loads only those checkpoints; otherwise scans `checkpoints/` for steps divisible by `sample_every_step`
- Supports resumable sampling — skips batches where output images already exist
- Extracts Inception features for FID computation alongside generated images (optional, `save_inception_features=True`)
- Output: `outputs/{model_name}/{custom_cfg_name}/sample/step{N}/`

### Pretrained Weights
- VAE loading uses `load_vae()` from `utils.py`: if `--vae-path`/`vae_path` is given it loads directly from that path; otherwise it checks `pretrained_ckpt/vae/{repo_id-with-/-replaced-by---}/` (e.g. `stabilityai/sd-vae-ft-mse` → `pretrained_ckpt/vae/stabilityai--sd-vae-ft-mse/`) for a local copy first, and if absent downloads from HuggingFace and `save_pretrained()`s it there for reuse.
- All training entry points (`train.py`, `train_with_repa.py`, `train_with_MoS_repa.py`, `train_with_mae.py`, `sample.py`, `preprocess/preprocess_vae.py`) use this cached loading path.
- REPA teacher encoders (DINOv2) are cached to `pretrained_ckpt/encoder/` after first download via torch.hub.

### Analysis Tools (`analyses/`)
~30 `run_*.py` entrypoints, each with a matching `analyses/<basename>.md` usage guide and
shared logic in an `analyses/<topic>/` subpackage (most of which ship `test_*.py`).
Consult `analyses/README.md` for the authoritative per-script list; the groups are:

- **Visualization / accounting** — `run_compute_flops.py` (FLOPs, activated params, expert frequency), `run_tokenwise_tsne.py` / `run_samplewise_pooled_tsne.py` / `run_imagewise_tsne.py` (routing t-SNE at three granularities), `run_repa_dyna_heatmap.py`, `run_token_choice_expert_heatmap.py`, `run_mos_routing_analysis.py` (MoS teacher-block selection: histograms, timestep evolution, token variance, routing entropy; auto-detects global/blockwise/per_block/mos router types). Helpers: `t_SNE/`, `heatmap/`, `flops/`, `mos_routing/`.
- **Causal routing probes** — `run_routing_translation_probe.py` / `run_routing_flip_probe.py` / `run_routing_translation_stratified_probe.py` (do top-1 routes follow transported content or absolute coordinates?), `run_expert_function_consistency_probe*.py`, `run_affinity_responsibility_probe.py`, `run_cfg_route_inversion_probe.py`, `run_phase_default_probe.py`, `run_phase_metric_checkpoint_probe.py`. Helpers: `routing_translation/`, `expert_function/`, `phase_default/`, `routing_metric/`.
- **Exact-counterfactual utility probes** — `run_timestep_utility_probe*.py`, `run_count_preserving_cycle_probe_batch.py`, `run_compute_exchange_probe_batch.py` / `run_compute_exchange_deployability_gate.py`, `run_denoising_regret_probe*.py` (FDRR evidence), `run_dino_utility_neighborhood.py`. Helpers: `timestep_utility/`, `denoising_regret/`, `dino_utility_neighborhood/`.
- **Checkpoint / longitudinal audits and gates** — `run_expert_update_budget_audit.py`, `run_learning_credit_balance_probe_batch.py` / `run_learning_credit_balance_cross_checkpoint.py`. Helpers: `expert_update_budget/`.

Many of these are written as **pre-registered / sealed gates**: they lock a checkpoint, a
case manifest, a discovery/confirmation split, and a bootstrap decision rule up front.
When extending one, preserve the lock — do not loosen a gate to make a result pass.

## Coding Conventions
- 4-space indentation, `snake_case` for functions/variables, `PascalCase` for classes.
- Model files follow `models_*.py` naming pattern. Preserve numeric experiment prefixes in config names (e.g., `004_ProMoE_L.yaml`).
- **1-indexed naming convention**: Script and config filenames use 1-indexed block numbers (e.g., `b3_5` means blocks 3-5 human-readable), while YAML `align_blocks` uses 0-indexed Python indices (e.g., `[2, 3, 4]`). Always maintain this distinction.
- No formatter or linter is configured — match surrounding style in the file you edit.
- Validate changes with `python -m py_compile <file>` for syntax, the relevant `unittest` module(s) (see "Unit Tests"), then a targeted smoke test (short training run, sample pass). Analysis-helper subpackages carry their own `test_*.py` — extend them rather than adding an ad-hoc script.

### Teacher/corrector mechanism ablations (2026-11-02)
The six 2026-11-02 teacher/corrector mechanism ablations use four GPUs and
300K-eval-gate-500K-eval: BOTH 300K FIDs must be strictly below the canonical
30.86 (CFG 1.0) and 9.73 (CFG 1.5). Equality or worse stops; missing, invalid,
or ambiguous metrics fail. PROMOE_RESUME rechecks the gate before any later
phase. The eight B-scale October 31 arms use the same gate. L/XL always
continue to 500K after valid 300K evaluation, without a FID performance gate.
Definitions and gradient
contracts are in `AGENTS.md` and `doc/roadmap/design-todo.md`; launch table:
`scripts/_run_times/2026_11_02/commands.md`.

- `models_ProMoE_TC_clean_route_dual_teacher.py`: real/estimated clean teachers
  at t=0, KL weights `align_lam: 0.00025` and `estimated_align_lam: 0.00025`,
  raw student router, no corrector/dropout. All conditional images get valid
  two-pass model-velocity estimates; `reference_config.skip_intervals` fixes
  the gaps. It belongs to CLEAN_ROUTE_MODELS and CORR_REFERENCE_MODELS, not
  CORR_ROUTER_MODELS. Real/estimated KL values are logged separately.
- `models_ProMoE_TC_clean_route_projector.py`: training-only MLP + Sigmoid
  followed by the existing temperature softmax; `alignment_projector_config.hidden_dim=256`.
  Raw selection/gates/contrastive remain unchanged. KL flows through the head.
- `models_ProMoE_TC_clean_route_token_corrector.py`: `d=MLP(sg(token),sg(s))`,
  `token_corrector_config.hidden_dim=256`, zero output initialization. Actual
  routing and KL both use s+d; teacher stays uncorrected. No external reference.
- corr_router adds `reference_mode: current` (default `previous`). Current
  training uses one no-grad prediction per referenced image, keeping 50%
  dropout. Sampling requires CFG-fused current-point preliminary velocity,
  then corrected conditional prediction; reuse unconditional prediction.
  CFG 1.0/1.5 use 2/3 forwards per step. Drawn gaps do not affect current mode;
  `same_noise` is incompatible with current mode.
- `reference_mode: current_history` builds a simulated previous reference with
  the original two no-grad passes, then predicts current velocity conditioned
  on it to form the final current reference (three auxiliary training passes).
  Sampling seeds the preliminary current prediction with the previous formal
  CFG estimate, so CFG 1.0/1.5 still use 2/3 forwards per step.
  `reference_mode: current_refined` instead uses two no-grad current-point
  reference passes, seeding the second with the first estimate; sampling uses
  3/4 forwards at CFG 1.0/1.5 and starts from an empty seed each step.
  Both modes require `previous_state_mode: model_velocity`, preserve reference
  dropout, stop all reference-generation gradients, and set the final reference
  noise level to the current sigma. They preserve the original current mode's
  first-step behavior: an empty seed is used to build a current reference for
  the formal prediction. The unconditional prediction is reused in every CFG
  fusion at the unchanged x,t. The current-reference attribution batch in
  `scripts/_run_times/2026_11_15/commands.md` contains these two fresh plain
  corr_router runs and a `previous_gap4` control (`skip_intervals: [4]`), all
  with 50% reference dropout, no KL teacher, and the B-scale 300K dual-FID gate.
- The combo adds `teacher_input: estimated` (default `clean`): generate valid
  estimates for ALL conditional images, mask only the student's reference,
  and feed the unmasked estimate to the uncorrected t=0 teacher. Missing
  student references retain sigma_ref=1 and their KL supervision.
- The combo adds boolean `align_detach_base` (default False): KL on sg(s)+d,
  routing/FM on s+d. Mutually exclusive with `align_detach_correction`.
  Standalone clean_route rejects both flags. All single-teacher new KL runs
  use 5e-4, temperature 0.07, no delay/warmup; all external-reference sampling
  explicitly uses `corr_reference_velocity: cfg`.
- The 2026-12-06 batch adds two independent corr_router controls. `gate_score_source: base`
  is accepted only by the clean-route KL combination and keeps corrected top-k selection
  while gating with the selected raw cosine. `reference_time_mode: log_gap` replaces only
  the reference sigma MLP input with a fixed 66-dimensional continuous log-gap encoding.

### Shell Script Convention

- **Latent deployment path (2026-10-26):** `scripts/template.sh` defaults `PROMOE_LATENT_PATH` to `/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz` and writes it into the temporary training YAML's `latent_data_path`, overriding stale source-YAML paths. An explicit environment override is preserved. The three 2026-10-26 continuation configs record the same path.
- **Future latent path (user rule, 2026-11-15):** every new or rerun experiment must explicitly set YAML `latent_data_path` and its shell default to `/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz`. Keep source and temporary YAML paths consistent with the template; copied historical paths must not become new defaults. Use this path until the user specifies a different one.
- **All new three-in-one (train + sample + eval) `.sh` experiment scripts must follow the `scripts/template.sh` pattern** — otherwise the other experiment server cannot run them. (Legacy split-purpose scripts under `scripts/repa/` such as `train_repa_B.sh` / `sample_and_eval_repa_B.sh` predate the template and are exempt; new work should not introduce more of them.)
- **Sequential pipeline pattern**: The template implements a train→stop→sample+eval→resume loop. For each step in `step_list_for_sample`: (1) generate a temp config with `num_steps` set to the checkpoint step + 1 and `resume_checkpoint: True` (every phase; the script's empty-bucket check is what guarantees a launch starts from step 0, and a constant value keeps the strict-provenance config hash identical across phases), (2) train until that step then exit, (3) sample + eval with GPUs fully free, (4) resume for the next step. The final step uses the original `num_steps` from config. This avoids concurrent training + sampling, which can exceed GPU memory for XL-scale models.
- Key template patterns: `set -euo pipefail`, locate repo root via `SCRIPT_DIR`/`REPO_ROOT`, parse `model_name`/`gpu_ids`/`num_fid_samples`/`step_list_for_sample`/`orig_num_steps` from YAML using inline Python, call training/sampling/evaluation with absolute python paths, and `find ... -name images | sort -V` for evaluation directory traversal. Never use `conda activate`.
- **The template honours the run-time wrapper's GPU claim.** When `PROMOE_GPU_IDS_OVERRIDE` is set it replaces the YAML `gpu_ids` for training (also written into the temp config, because `train.py` sets `CUDA_VISIBLE_DEVICES` and the world size from the config's `gpu_ids`), sampling and evaluation (first claimed GPU), and it must name the same number of GPUs as the YAML `gpu_ids` (the script refuses otherwise, so a hand-set override cannot silently change the world size). A script that drops this silently runs every arm on the placeholder ids. A launch trains from step 0 and refuses a non-empty output bucket; `PROMOE_RESUME=1` continues from the run's own checkpoints, refuses a bucket without any, and skips the training call of a phase whose `ckpt_step_<step>.pth` already exists (going straight to sample + eval), or the whole step when every CFG in `guide_scale_list` already has a valid `images_eval_openai.txt` (`promoe_eval_file_metrics_valid`). Every phase also writes the sha256 of every root-level `*.py` (entrypoints, `config.py`, `utils.py`, ...), the YAML, and combined hashes of `models/*.py` and `repa/*.py` into the combined log, plus the git commit and modified-file count where git can read the repo (`unavailable` otherwise, e.g. under a dubious-ownership refusal), because without strict provenance nothing else records which code a phase ran.
- **Interpreters come from `scripts/_python_env.sh`.** `template.sh` and newer scripts `source "${REPO_ROOT}/scripts/_python_env.sh"` and use `$PROMOE_TRAIN_PYTHON` / `$PROMOE_EVAL_PYTHON`. That helper pins the experiment-server paths and **fails the script before any output bucket is touched** when they are absent, unless the caller explicitly sets `PROMOE_ALLOW_LOCAL_FALLBACK=1`. Prefer sourcing it over re-hardcoding paths.
- **Combined run logs go to `logs/`.** Write `LOG="${REPO_ROOT}/logs/log_<name>.log"` and `mkdir -p "$(dirname "$LOG")"`. Per-experiment `training.log` / `sample.log` stay under the experiment's own output dir. No ANSI colour codes in files; retired logs move to `logs/archived/<date>/`. `*.log` is gitignored; `logs/README.md` is tracked.
- **Gate/metric predicates live in `scripts/_eval_metric_helpers.sh`** (`promoe_eval_file_metrics_valid`, `promoe_eval_file_fid`, …). They parse the evaluator's `FID:` / `Inception Score:` lines strictly so a malformed value can never be coerced to `0` and read as a passing gate. Reuse them instead of writing a fresh `awk` one-liner.
- **Queue / supervisor scripts** (e.g. `scripts/capacity_combo/hrop_gate_then_q0p4.sh`) chain arms across GPU groups: they require an attached tmux session, hold a kernel-owned `flock` so only one supervisor runs per repo, open one tmux window per experiment, and advance only when the preceding wrappers exit. They never background with `&`.
- **When creating a new script**, only two things need changing from template.sh: the `CONFIG` path and `LOG` filename. Also change the training entrypoint in the train step (`train_with_repa.py`, `train_with_MoS_repa.py`, or `train.py`) to match the model family.
- End-to-end scripts under `scripts/` use **absolute python paths** (`/mnt/data2/yujie/.conda/envs/promoe_gemm/bin/python`, pinned in `scripts/_python_env.sh`) instead of `conda activate` for company server compatibility.
- Training/sampling uses the `promoe_gemm` env; evaluation uses the `fid_eval` env.
- **Run-time wrappers (`scripts/_run_times/<date>/`)**: experiments are launched through thin per-date wrapper scripts that **claim their GPUs at launch time**, so the same script runs on a 4-GPU machine and an 8-GPU machine without editing anything. Two-step flow whenever you "write an experiment script":
  1. Create the semantic script `scripts/<family>/run_<...>.sh` as usual (template.sh-based) — unchanged from before.
  2. Write the run-time wrapper with `scripts/_run_times/new_run.sh --script scripts/<family>/run_<...>.sh --gpus N [--date YYYY_MM_DD] [--desc <name>] [--dry-run]`. `--gpus N` is how many GPUs this experiment uses for DDP (any positive integer). It writes a placeholder `gpu_ids` of the first N ids into that experiment's YAML and creates `scripts/_run_times/<date>/<desc>.sh`, a wrapper that claims N idle GPUs at launch and `exec`s the semantic script.
  - **No fixed GPU ids, no slot numbers** (rule changed 2026-09-23, when 4-GPU machines entered the pool). The old scheme bound `X.1` to GPU `0-3`, `X.2` to `4-7` and so on, which assumed every machine had 8 GPUs. Wrappers are now named `<desc>.sh` with no slot prefix, and at launch they source `scripts/_run_times/claim_gpus.sh` to take the first N idle GPUs in id order, handing them to the semantic script through `PROMOE_GPU_IDS_OVERRIDE`.
  - **What "idle" means**: used memory below `PROMOE_GPU_IDLE_MAX_MIB` (default 100, which ignores the few MiB of driver residue an unused card reports) and no live claim from another launch. Claims are PID files under `/tmp/promoe_gpu_claims`, taken under one `flock` and released on exit; a claim whose PID is gone is stale and gets reused. They cover the minute between choosing a GPU and the trainer actually allocating on it, when a second launch would otherwise see the same zeros. **Not enough idle GPUs is a hard failure** -- the wrapper prints every GPU's state and exits rather than queueing.
  - **`gpu_ids` in the YAML is a placeholder**: `new_run.sh --gpus N` writes the first N ids, which fixes the DDP world size and keeps the semantic script runnable on its own; the wrapper overrides the actual ids every launch. `PROMOE_GPU_IDS_OVERRIDE` set by hand still wins over the claim, which is how you pin an experiment to particular cards.
  - **Every arm of one comparison must use the same `--gpus`.** Per-rank quantities -- routing-contrastive class centers, pooled expert representations, EC-BC selection -- change with the world size, so arms at different GPU counts are not comparable, and neither is a 2-GPU arm against the 4-GPU canonical baseline.
  - **Scope = one date dir only**: `--date` (default today, `YYYY_MM_DD`) just groups a batch; it no longer carries GPU meaning. `--desc` defaults to the semantic script's distinguishing name (`run_B_xxx_train_sample_eval.sh` -> `B_xxx`), and an existing wrapper of that name is an error rather than an overwrite. Use `--dry-run` to preview without writing.
  - **Wrappers written before 2026-09-23 keep their slot names and hard-coded `gpu_ids`** and are left alone; only new experiments use the claiming wrappers.
  - **Every date dir carries a `commands.md` command table** (user rule, 2026-09-14). The file holds **only the table** — no title, intro paragraphs or notes. It has the header `| 实验描述 | git分支 | 启动命令 | 输出位置 |` and one row per `<desc>.sh` wrapper, ordered as in the date dir, for example `| <中文实验描述>（N 卡） | repa | bash scripts/_run_times/<date>/<desc>.sh | outputs/<model_name>/<custom_cfg_name>/ |`. Date dirs from before 2026-09-23 instead lead each row with `Slot X.Y · GPU a-b ·`, since their wrappers still carry slot names. Every cell is plain text with no quotes or backticks, so it can be copied directly. `scripts/_run_times/2026_09_14/commands.md` shows the row format; copy its table, not its intro paragraphs. Update the table whenever a wrapper in that dir is added, renamed or removed. This is separate from the `/command-table` skill's `commands.csv`.

## Experiment Discipline & Provenance Gates
The project enforces a scientific protocol in code, not just in docs. `doc/roadmap/design-todo.md`
is the live roadmap and states the current rules; the mechanisms below implement them.

**The B-scale baseline is fixed (user rule, 2026-09-21).** B-scale comparisons use one ProMoE-TC B
baseline, the one on the archived results page — 300K FID/IS `30.86 / 48.35` (CFG 1.0) and
`9.73 / 121.25` (CFG 1.5); 500K `24.44 / 60.38` and `6.39 / 154.21`. The separately trained
"fresh routing baseline" under `outputs/archived_outputs/2026-09-03/` (300K `30.58 / 9.59`)
is **void**: never quote it, never gate on it, never call it the baseline. A baseline that
moves between sessions makes every reported delta unreadable. Note also that three
Base-equivalent runs (`param`, `param_b4`, `param_shared` — their regularizer is identically
zero) scored 500K 25.51 and 23.80 and 300K 30.58 against this baseline, i.e. the measured
run-to-run spread is ≈1.7 FID at 500K; a claimed gain smaller than that is not evidence.

**The 300K dual-CFG FID gate for B-scale candidates.** Every candidate trains **from scratch (step 0, empty output
dir)** to 300K, then samples 50K images at CFG 1.0 **and** 1.5 and scores them with the
OpenAI evaluator. It must beat the canonical ProMoE-TC baseline's 300K FID (30.86 at CFG 1.0, 9.73 at
CFG 1.5) at **both** CFG values; a candidate that fails is abandoned on the spot and never continued to 500K. Only a
gate-passing arm earns 500K plus routing/expert-specialization analysis. Corollaries that
matter when writing scripts:
- L/XL require valid 300K FID and IS at CFG 1.0 and 1.5. The two
  2026-12-19 L semantic scripts and the [2026-12-24 L `estimated_null` arm](scripts/_run_times/2026_12_24/commands.md)
  set `CFG1_300K_FID_GATE_LIMIT="14.29"`.
  They require CFG 1.0 FID < 14.29 before any later phase, including on
  resume with saved checkpoints. CFG 1.5 has no performance threshold.
  Legacy L/XL scripts leave the limit unset and continue to 500K after
  both evaluations are valid. Do not apply B thresholds or
  a 500K baseline to their 300K FIDs. For 500K comparisons, the
  [ICLR 2026 conference paper, Table 3](https://proceedings.iclr.cc/paper_files/paper/2026/file/2847043899e1171183ceadf86bdbb280-Paper-Conference.pdf#page=7)
  gives L FIDs `11.61 / 2.79` and XL FIDs `9.44 / 2.59` (CFG 1.0 / 1.5).
- A mid-training checkpoint continuation is **not** a substitute for an independent
  experiment, and cannot be reported as a method result.
- Arms in a factorial study are **independent hypotheses**: a full-combination failure does
  not disprove a partial-combination or single-point arm, so each arm runs its own gate.
- Comparable arms must match on seed, init, data order, global batch 256, lr 1e-4, and
  training length. Only the factor under test may differ.
- The 2026-09-14 `ecmix` batch is exempt by the user's decision: it trains straight to 500K
  and is sampled and evaluated only there, because its annealed arms are still mid-schedule
  at 300K. It runs on 2 GPUs per arm, so it is not comparable with the 4-GPU baseline.
- The 2026-09-14 `global_center` arm is evaluated at 300K and 500K and, by the user's decision, is
  not stopped by its 300K result. It uses 4 GPUs like the baseline, so its 300K FIDs
  compare directly with 30.86 / 9.73.
- The 2026-10-03 `regcombo` batch (`scripts/_run_times/2026_10_03/`) is exempt by the user's decision:
  every arm is evaluated at 300K and 500K and none is stopped by its 300K result. The two
  combination arms (parameter, output) and the LS-Reg global-count run use 2 GPUs per arm,
  so they compare with each other, not with the 4-GPU baseline; the output global-pooling run
  uses 4 GPUs like its single-module counterpart `expert_contra_output`. The anchors keep
  their single-module coefficients and the arms sweep the L2 temperature only, by the
  user's decision.

- On 2026-10-26 the user selected `B_adepth_q0p3_p_only`,
  `B_clean_route_student_ratio0_corr_router`, and `B_corr_router` to extend their own
  300K runs to 500K on four GPUs each. The two correction-router arms are explicit
  exploratory exceptions to the dual-CFG gate. `configs/resume_500k/` keeps each
  original YAML basename and model name, preserving its output/checkpoint directory;
  the dated resume-only launchers select and pin the greatest saved step from 300K
  through 500K, and fail when no qualifying checkpoint exists.
- The 2026-10-30 user decision sets `B_clean_route_student_ratio0_align_delay100k`,
  `B_clean_route_student_ratio0_align_warmup200k`, and `B_top3` to the sequential
  pipeline: train fresh to 300K, evaluate, resume to 500K, evaluate again.
  Both checkpoints use CFG 1.0/1.5 with 50K samples each on four GPUs. These
  three arms continue after successful 300K evaluation without a FID threshold gate.

**A run that starts from another experiment's weights is not an experiment.** Project rule,
no exceptions: 接着别的实验的权重继续往下训练的实验一律不承认，因为因素混杂，这种实验根本不算是干净的
消融。A continuation cannot separate the method's effect from the borrowed checkpoint's, so it
is not evidence of anything and must not enter the repo — delete its config, its launcher, and
any model file exclusive to it rather than archiving them. **The exception is the same
trajectory extended**: one model trained to 300K and then continued to 500K in its *own*
output bucket is the normal gate-passing path, not a continuation. The mechanical enforcement
is `train.py`'s `_validate_strict_output_bucket()` (a fresh run demands an empty bucket) plus
the absence of any "start from this checkpoint" parameter — `load_latest_checkpoint()` reads
only the run's own `checkpoints/` dir, and the former `initial_checkpoint_path` seeding path
was removed. Do not add one back.

**Never write experiment results outside the repository.** `output_dir` must stay inside the
working tree — the `config.py` default `outputs/` is the intended value, and a config should
normally not set it at all. Checkpoints, `training.log` / `sample.log`, samples, evaluator
outputs, TensorBoard data, metrics, manifests and analysis artifacts all belong under
`outputs/{model_name}/{custom_cfg_name}/` (or another repo-tracked experiment dir). A result
written to an absolute path outside the repo (`/home/dev/promoe-runs`, `/mnt/cubefs/...`,
`/tmp`, …) is invisible to this repo's tooling, cannot be traced back from the config, and is
orphaned as soon as that server is recycled. **Inputs are the exception and are not affected**:
the ImageNet latents / images (`data_path`, `latent_data_path`), the VAE and the DINOv2 teacher
caches are large shared read-only dependencies that legitimately live outside the repo — being
allowed to *read* from `/home/dev` or `/lustre01` never authorizes *writing* results there.
No config sets an out-of-repo `output_dir` any more: the former `/home/dev/promoe-runs` and
`/home/dev/promoe-probes` contents were moved into `outputs/`, `outputs/archived_outputs/` and
`analyses/archvied_analyses/`, and the last two configs that pointed outside
(`004_ProMoE_B_dino_route_margin_gate_v2_{correct,shuffled}_s0.yaml`) dropped the line, so they
resolve to the in-repo buckets that now hold their data. Never add an absolute `output_dir`.
Analysis runners enforce the same rule for `--output-dir` through the argparse type
`analyses/timestep_utility/repository_output.repository_output_dir`, which also requires the
directory to be git-ignored so the sealed runners' clean-tree checks keep passing; use it in new runners.

**Archived configs hard-fail.** `train.py:main()` raises immediately when a config carries
`archived_experiment: True`. No config carries it today (the three
`004_ProMoE_B_credit_rate_*_301k_20k.yaml` continuations that did were deleted under the rule
above); the guard stays as the trip-wire for any future one. Do not strip the flag or retarget
`num_steps` to pass an archived continuation off as a fresh run.

**Removed research line.** `research_on_expert_learning_signal_balance/` once held the MoE
"learning-credit redistribution" hypothesis (per-expert suffix-gradient credit rate rather
than token count). Its only experiments were 301K→321K continuations, so the whole study —
configs, the scripts/credit_redistribution/ launchers, the run_credit_redistribution_gate
entrypoint, and the controller / protocol / evaluator / orchestration modules — was deleted. The directory now
holds **only `git_provenance.py`**, which is unrelated to the hypothesis and pinned by path +
sha256 in both `train.py`'s `STRICT_PROVENANCE_SOURCE_PATHS` and
`analyses/expert_update_budget/audit.py`'s `LOCKED_TRAINING_SOURCE_PATHS` — so do not move or
rename it. Its README records the hypothesis and the step-0 protocol a clean revival would
need; the read-only `run_learning_credit_balance_*` probes under `analyses/` are unaffected and
still valid.

**Strict training provenance** (`PROMOE_STRICT_PROVENANCE=1`, exactly `0` or `1`) makes a run
self-certifying. **No script enables it today** — the audited `expert_contra` arm that did was
removed unrun; set the env var yourself when a run must be self-certifying. It
requires CUDA, a **clean working tree**, `HEAD == origin/repa` with zero divergence, and
sha256 verification of a per-model source manifest (`STRICT_PROVENANCE_SOURCE_PATHS` in
`train.py`, registered today for `ProMoE_TC_B`, `ProMoE_TC_B_expert_contra`,
`ProMoE_TC_B_capacity_combo`). Adding a strict-provenance model means adding its manifest
entry. `PROMOE_RUN_ID` (16-128 chars of `[A-Za-z0-9_-]`) tags the run. On resume, a
strict-provenance checkpoint's recorded provenance must equal this invocation's exactly
(`_training_provenance_matches`) — there is no escape hatch, so a changed pinned source
file means a fresh run, not a patched constant.

## Adding a New Experiment

### Config-driven ablation (no new model file)
If the ablation is controlled by an existing config flag (e.g., `router_norm_type`, `align_target`, `use_dynamic_coeff`), only a new YAML config and shell script are needed — the `model_name` stays the same. Add the flag with a default that preserves backward compatibility. Create its run-time wrapper with `scripts/_run_times/new_run.sh` as well (see "Run-time wrappers").

### New model variant
1. **Model**: Create `models/models_ProMoE_TC_<variant>.py` (EC-family variants follow `models_ProMoE_EC_<variant>.py` and inherit from `ProMoE_EC` instead). Inherit from the closest existing variant. Follow `forward()` return conventions (see Auxiliary Loss Convention above).
2. **Register**: Add a `(ModelClass, config_key)` entry to `model_dict` in the appropriate training script (`train.py`, `train_with_repa.py`, `train_with_MoS_repa.py`, or `train_with_mae.py`). `sample.py` merges all dicts automatically.
3. **Config**: Create `configs/004_ProMoE_<size>_<variant>.yaml`. Set `model_name` to match the registered key. Add `MoE_config` and/or `repa_config` under the model config key as needed.
4. **Shell script**: Copy `scripts/template.sh` to `scripts/<family>/run_<size>_<variant>_train_sample_eval.sh`. Update `CONFIG` and `LOG` variables. Choose the correct training entrypoint in the train step.
5. **Validate**: `python -m py_compile models/models_ProMoE_TC_<variant>.py` then a short training run. Also run `python scripts/check_output_dir.py --config configs/004_ProMoE_<size>_<variant>.yaml` — the output dir is `outputs/{model_name}/{custom_cfg_name}` (config filename), and the guard fails if that dir already exists or is claimed; on a hit, bump the config (and its script/wrapper) to the suggested `_vN` name. **Re-running an experiment whose model code changed**: do not reuse the old config name — use `/rerun-experiment` (or follow it manually) to `_vN`-bucket the {config, script, wrapper} so the new run gets a clean output dir.
6. **Run-time wrapper**: write it with `scripts/_run_times/new_run.sh --script scripts/<family>/run_<size>_<variant>_train_sample_eval.sh --gpus N` instead of hand-setting `gpu_ids`; the wrapper claims N idle GPUs at launch (see "Run-time wrappers" above).

## Important Notes
- **Experiments run on other servers; this server is primarily for writing code.** Training/sampling/evaluation are launched elsewhere — on this machine expect to author models, configs, scripts, and run-time wrappers, not to run real training. Experiment results (per-experiment FID/IS at 300K/500K, cfg 1.0/1.5) live on a dashboard at `https://video-generation-wulanchabu.oss-cn-wulanchabu.aliyuncs.com/yujie/projects/promoe_plus/index.html`. The **WebFetch tool is blocked** for this domain, but plain `curl` from the server reaches it fine — pull and parse locally: `curl -sS -L "<url>" -o /tmp/promoe_dashboard.html` then read `/tmp/promoe_dashboard.html` (the results are one HTML `<table class="cmp">`).
- All paper results use `qk_norm=False`. Enable `qk_norm=True` for training beyond 2M steps.
- Token-Choice routing is default; use Expert-Choice for DDPM training. Two EC variants exist: per-image (`models_ProMoE_EC.py`) and batch-flatten (`models_ProMoE_EC_batch_choice.py`, key `ProMoE_EC_BC_B`).
- Evaluation requires a separate TensorFlow environment and the reference batch `VIRTUAL_imagenet256_labeled.npz` from OpenAI's guided-diffusion. `evaluation/download_ref_batches.py` can auto-download these.
- `cfg.data_path` in `config.py` is the ImageNet train directory. It defaults to the shared `/lustre01/yujie/dataset/imagenet/train` (where `prepare_imagenet.sh` materialises the data) and is overridable via the `PROMOE_DATA_PATH` env var; train.py has no `--data-path` CLI flag. This absolute default is `train`-once-safe — none of `/lustre01`, `yujie`, `dataset`, `imagenet` contains the substring 'train', only the `train/` dir does — which train.py's `str.replace('train', ...)` latent derivation requires (keep any override the same way). See "Dataset auto-preparation".
- Multi-GPU sampling produces different random sequences than single-GPU (different class label ordering).
- REPA training requires raw images (not just pre-computed latents) since the teacher encoder operates on pixel space. The dataset returns `(path, label, latent, raw_image)` when `load_raw_image=True`.
- Offline/air-gapped training: all training scripts and `sample.py` accept `--vae-path`; `train_with_repa.py` and `train_with_MoS_repa.py` also accept `--repa-enc-path`. See `doc/guides/ProMoE-REPA.md` for details.
- `preprocess/image_paths_cache.txt` caches the dataset file list (shared by `train.py` and `preprocess_vae.py`); delete and rebuild it after switching datasets or reorganizing files. `prepare_imagenet.py` rebuilds it deterministically (sorted, atomic) so DDP ranks don't race to regenerate it.
- When `use_pre_latents=True`, the latent directory must be a sibling of `train/` named `sd-vae-ft-mse_Latents_256img_npz` — the code derives latent paths by replacing `train` in image paths.
- `model.py` at the repo root is an unrelated reference file (not imported anywhere in the project). Ignore it when navigating the codebase — the project's models live in `models/`.
- `ProMoE-Plus-Paper/` is a separate gitignored paper subproject (nested Git repository). Ignore it and treat it as out of scope unless explicitly requested.
- **`output_dir` is a per-config top-level key** (default `outputs/`), so an output bucket is `{output_dir}/{model_name}/{custom_cfg_name}/`. It must stay inside the repo — see "Never write experiment results outside the repository" above. **Input paths are separate**: an experiment-server config may read latents from `/home/dev/imagenet-1k/sd-vae-ft-mse_Latents_256img_npz` with `use_encoded_latents: True`, so do not assume the `/lustre01/...` layout when reading a config. `scripts/check_output_dir.py` reads only **top-level** (zero-indent) `model_name`/`output_dir` scalars on purpose.
- `_previous_results/` holds the archived experiment table (`results_all_experiments_2026_06_21_to_08_05.md` + an HTML render). No script reads it any more (its only reader, the capacity-combo queue, was deleted), but keep it as archived data rather than a scratch note.
- `sample.py` loads checkpoints through a restricted unpickler where the installed torch supports it (`weights_only=True` plus `safe_globals([EasyDict, TorchVersion])`), falling back only when the runtime lacks `safe_globals`. Keep new checkpoint metadata inside that allowlist rather than widening the fallback.
- Two skill directories mirror each other and must be edited together: `.claude/skills/` (Claude Code) and `.agents/skills/` (the active Codex definitions — `check-cc`/`inspect-cc` are the Codex-side names of `check-codex`/`inspect-codex`). `.codex/skills/` holds only `clear` and `init`, which have no counterpart in the other two, so it is not part of that mirroring.

## Workflow Rules
- **Clean up smoke-test artifacts immediately.** After a smoke test or sanity run finishes (success or failure), delete the temporary scripts, generated configs, output directories (e.g., `tb_smoke_*/`, `collapse_smoking_test*/`, `outputs/<model>/<smoke_cfg>/`), and any caches that exist only because of the smoke test. Do not let debug-only artifacts accumulate in the working tree. Long-lived artifacts — real training outputs under `outputs/`, `pretrained_ckpt/`, `training_logs/`, and project-level `__pycache__/` — are out of scope and must not be touched.
- **Run all background processes in a new tmux window of the current session.** Never use `command &`, `nohup`, or `Bash`'s `run_in_background=true` for anything that doesn't return promptly (training, sampling, long evals, watch loops, dev servers). Use:
  ```
  test -n "${TMUX:-}" || { echo "not inside tmux — attach first"; exit 1; }
  tmux new-window -t "$(tmux display-message -p '#S')" -n <name> '<command>'
  ```
  If `$TMUX` is unset, **abort and ask the user to attach to a tmux session first** — do not silently fall back to backgrounding. Short synchronous commands (`ls`, `grep`, `py_compile`, `git status`, …) continue to run in the foreground.
- **A push request implicitly authorizes a commit of the current WIP.** When the user asks to push (any phrasing — `push`, `推送`, `最后 push 所有改动`, etc.), treat it as one combined instruction: commit any uncommitted WIP relevant to the conversation first, then push. Do not ask for a separate commit confirmation. All other git-safety rules still apply: no `--no-verify`, no force-push to `main`/`master`, never stage secrets or `*.local.json` files, never `git add -A`/`.` (stage explicit paths only).

## Companion Documentation

**Current experiment decisions (2026-10-31):** see the maintained confirmed list
at the start of `doc/roadmap/design-todo.md`. The anchor is the complete
`B_clean_route_student_ratio0_corr_router_cfg_ref` method. L/XL scale-up first
uses its current B hyperparameters with no delay/warmup. Distillation delay
(100K), warmup (to 200K), and KL coefficient ablations all belong to the
**B-scale complete clean-route + corr_router model**. The coefficient sweep
changes only `align_lam`, starting at step 0 with no warmup
(`align_start_step: 0`, `align_warmup_steps: 0`). New values are 1e-4, 1e-3,
and 5e-3; reuse the existing 5e-4 and zero-KL controls. Three more complete-B
ablations are confirmed: mask the corrector's reference image embedding;
mask its raw cosine-score input while retaining raw-plus-correction routing;
and detach the current layer's correction only in the student KL scores.
These three train fresh with fixed 5e-4 from step 0, no delay/warmup, and
consistent training/inference input masks. The gradient ablation keeps KL
aligned to the corrected student distribution using
`base_scores + correction.detach()`; actual routing and the FM path retain
differentiable `base_scores + correction`. Only the local direct KL gradient
through the correction is removed; downstream indirect KL effects can remain.
The confirmed list now has ten new experiments: L, XL, B delay, B warmup,
three B coefficients, and three mechanism ablations. All correction-router
evaluation uses CFG-fused reference velocity.
Do not combine timing and magnitude changes in that sweep or treat the existing
standalone clean-route schedule runs as these combination-model ablations.
The ten definitions are implemented under `scripts/_run_times/2026_10_31/`;
`commands.md` lists their independent output buckets and four-GPU launchers.
Each trains fresh to 300K and evaluates CFG 1.0/1.5 (50K samples each).
The eight B-scale arms resume their own weights to 500K and evaluate again
only when BOTH FIDs are strictly below 30.86 (CFG 1.0) and 9.73 (CFG 1.5);
equality or worse stops normally. Their gate rejects missing/invalid/ambiguous
metrics and is rechecked before every later phase, including resume/skip.
L/XL always continue to 500K after valid 300K evaluation, regardless of FID,
because same-scale 300K baselines are unavailable. Missing/invalid evaluator
metrics remain errors for every arm. Defining these
experiments does not launch them. Input flags are `corr_router_config.use_reference_embedding`
and `use_score_input` (default True); the gradient flag is combination-only
`clean_route_config.align_detach_correction` (default False). Masked projections
remain in the DDP graph with zero weight gradients; reference masking includes
positional information. L/XL use `ProMoE_TC_L_clean_route_corr_router` and
`ProMoE_TC_XL_clean_route_corr_router`, with diagnostics through the 14th MoE block.

- `doc/README.md` — Categorized index of `doc/` (`guides/`, `roadmap/`, `analysis/`, `templates/`, `archive/`).
- `doc/guides/ProMoE-REPA.md` — GPU-server runbook (env setup, resume, acceleration, troubleshooting) and legacy REPA quick reference.
- `AGENTS.md` — Full project structure reference, output layout, testing guidelines, and commit conventions.
- `analyses/README.md` — Overview of analysis entrypoints; per-script usage in `analyses/<basename>.md` files.
- `plans/` — Implementation plans for Cross-Attention variants (`plan_01` through `plan_08`), covering both standard REPA and MoS cross-alignment designs.
- `doc/archive/implementation-plan.md` — Archived draft plan (Chinese) for a future "attention-weighted same-expert same-image alignment" experiment family. Not yet implemented; reference only, not current code.
- `doc/roadmap/design-todo.md` — **The live MoE-mainline roadmap (Chinese).** Per-improvement-group status (implemented / verified / pushed / abandoned), the decision logs, and the 300K dual-CFG gate ordering rule. Read this first to learn what the current priority is; keep it updated when an arm's status changes.
- `doc/roadmap/todo.md` — Pending P1 ablation TODOs (merged from the former root-level and doc-level todo files, with the 2026-08-05 launch queue archived at the bottom).
- `doc/archive/load-balance-design.md`, `doc/archive/contrastive-label-smoothing.md`, `doc/archive/shared-expert-augmentation-plan.md` — Archived design notes behind the lbcontra / lossfree, lsreg, and dagfuse_shared families.
- `doc/templates/output-table-template.md`, `command-tables/command-table-template.csv` — Templates for result tables and for the `/command-table` CSV output.
- `research_on_expert_learning_signal_balance/README.md` — Why the learning-credit-redistribution line was deleted (its only experiments were checkpoint continuations), what a clean revival must satisfy, and why `git_provenance.py` must stay put.
- `logs/README.md` — The `logs/` logging convention (Chinese).
- `collapse_smoking_test/crash_diagnosis_report.md` — The cross-alignment crash investigation behind the stability constraints above.

## Project-Local Skills (`.claude/skills/`)
Eight project-specific slash commands live under `.claude/skills/`. They encode the project-aware checks (model_dict ↔ models/ ↔ configs/ ↔ scripts/ four-way consistency, cross-alignment stability invariants, TrainingMonitor hook integrity, output-dir collision avoidance) so future Claude instances don't have to re-derive them.

- `/inspect [n]` — Carpet-style code-quality loop on **the entire codebase**: scan → fix → commit (per iteration) → smoke test. Terminates after `n` consecutive iterations with zero findings, or hard caps at 20 iterations; `n` is an optional argument (integer 1–20, default 2), e.g. `/inspect 3` or `/inspect n=3`. Smoke test is `py_compile` + import check only — never starts real training/sampling. Each iteration produces its own commit (`chore(inspect): iter N — ...`); never amends, force-pushes, or pushes.
- `/check [n]` — Same loop shape and `n` argument as `/inspect`, but the scan is **scoped to the current uncommitted diff** (modified + staged + untracked relative to HEAD). Does **not** commit during the loop — leaves the validated WIP dirty for the user to commit themselves. Stops immediately if the working tree is already clean.
- `/inspect-codex [n]` — Codex-augmented `/inspect`: each iteration also briefs an **independent Codex reviewer** (headless **`codex exec`**, xhigh reasoning, launched **yolo / no sandbox** via `--dangerously-bypass-approvals-and-sandbox` in a new tmux window that **closes itself when the review finishes** — `codex exec` exits on completion, so nothing lingers and no decision is needed; findings read from the `-o` capture, with the session rollout `last_agent_message` as fallback) run **in parallel** with Claude's own scan, then aggregates both finding sets, adjudicates the real problems, fixes them, smoke-tests, and commits. Codex only reviews — kept review-only by instruction **plus** a snapshot/checksum-revert guard (any file Codex writes is reverted to the pre-Codex snapshot, since it runs unsandboxed); Claude is the sole fixer. Same `n`-consecutive-clean (default 2) / 20-iteration termination. Billed (Codex xhigh quota); requires being inside tmux.
- `/check-codex [n]` — Codex-augmented `/check`: the same diff-scoped loop and `n` argument with the parallel yolo Codex reviewer (same headless `codex exec` launch in a tmux window that closes itself when the review finishes + dirty-set backup / checksum-revert guard), but **never commits** (leaves the vetted WIP dirty). Stops immediately if the working tree is clean.
- `/new-experiment` — Scaffolds a complete experiment end-to-end and creates its run-time wrapper: (new variant) model file + `model_dict` registration + config, or (ablation) config only → `template.sh`-based train+sample+eval run script → `py_compile` + four-way-consistency validation → `scripts/_run_times/new_run.sh` (writes the per-date `<desc>.sh` wrapper, which claims its GPUs at launch). **Auto-fires** on "write/add an experiment" requests; always previews with `--dry-run` before writing. Validation now includes a **mandatory output-dir collision guard** (`python scripts/check_output_dir.py --config <cfg>`) so a new experiment never targets an existing run's `outputs/{model_name}/{custom_cfg_name}` dir. Unlike the four review loops it is a one-shot scaffolder, not an iterate-to-clean loop — and it never launches the run (hands off a tmux command instead). After writing the wrapper it auto-invokes `/describe-experiment` to drop a `<desc>-describe.txt` beside it. See "Run-time wrappers" and "Adding a New Experiment".
- `/rerun-experiment` — Re-buckets an **existing** experiment to a fresh `_vN` output dir before re-running it after a model-code change (crash fix, init/normalization/architecture edit). Output dirs are `outputs/{model_name}/{custom_cfg_name}`, so a naive re-run with the same config name silently collides with — or resumes from — the prior (crashed/stale) run's checkpoints. Traces the experiment's full {config, semantic run script, run-time wrapper} set, `git mv`s all three in lock-step to a `_vN` name (default via `scripts/check_output_dir.py --suggest-version`), updates every in-file reference (`CONFIG=`/`LOG=`/`exec`), and validates the chain — **keeping the experiment's existing GPU count and wrapper (no `new_run.sh` call)**. The old run's on-disk data is preserved under the old name. It `git mv`s the companion `<desc>-describe.txt` to the `_vN` name and auto-invokes `/describe-experiment` to regenerate it. A one-shot rename helper, not an iterate-to-clean loop; never launches a run. Distinct from `/new-experiment` (first-time creation) — use this for "改完代码重跑 / 重新跑" an experiment.
- `/command-table` — Organizes the launch wrappers in one `scripts/_run_times/<date>/` directory into a CSV command table (Notion/Excel-importable). Reads each `<desc>.sh` wrapper, traces it (wrapper → semantic run script → config) to fill the columns (`实验描述,git分支,启动命令,输出位置`), renders using `command-tables/command-table-template.csv` (RFC 4180 quoting, plain-text cells — no backticks), and writes `commands.csv` into that same date dir. **Auto-fires** on requests to organize/summarize the run-time commands into a table — e.g. "把 `scripts/_run_times/<date>` 中的指令整理为命令表格" / "整理/生成命令表格". A one-shot generator (like `/new-experiment`), not an iterate-to-clean loop; reads/writes only `commands.csv` and never launches a run.
- `/describe-experiment` — Writes a plain-text description for a run-time wrapper. Traces it (wrapper → semantic run script → config → model file / CLAUDE.md variant table) and writes `<desc>-describe.txt` (the wrapper basename minus `.sh`, plus `-describe.txt`) **in the same date dir**: a numbered 1/2/3 list of the experiment's core changes relative to the baseline, **most-important change first**, bilingual (中文为主 + English terms). "Baseline" is written against **both** the base ProMoE model (TC/EC) **and** the immediate parent variant (inheritance parent or sibling flag value). **Auto-fires** right after a wrapper is created/re-bucketed — `/new-experiment` and `/rerun-experiment` invoke it at the end — and on requests like "为 `scripts/_run_times/<date>/<desc>.sh` 写实验描述" / "describe this experiment". A one-shot generator (like `/command-table`), not an iterate-to-clean loop; reads source files and writes only the `*-describe.txt` and never launches a run.

All eight skills explicitly refuse to: push/force-push/amend, run real training/sampling, edit runtime artifact dirs (`outputs/`, `pretrained_ckpt/`, `training_logs/`, `tb_smoke_*/`, `collapse_smoking_test*/`), or touch the vendored `REPA/` (uppercase) subproject. The two `-codex` variants additionally run Codex **yolo / unsandboxed** headless via `codex exec` (`--dangerously-bypass-approvals-and-sandbox`), review-only, inside a new tmux window that **closes itself when the review finishes** (no manual step), with a snapshot/checksum-revert guard that reverts anything Codex writes to the pre-Codex snapshot — Claude remains the sole writer.
