# Repository Guidelines

## Project Overview
ProMoE-Plus implements ProMoE, a Mixture-of-Experts framework for scaling Diffusion Transformers on ImageNet class-conditional generation. The core routing design combines conditional routing for cond/uncond token separation with prototypical routing through learnable cluster centers, plus routing contrastive guidance for expert specialization.

The current research focus is **ProMoE-TC routing correction** (`corr_router`)
with clean-state routing supervision (`clean_route`). The December experiments
isolate the reference signal, corrector inputs, gradient paths and alignment loss.
See [current experiments and evaluation rules](#current-research-scope-and-storage-policy)
and the [design roadmap](doc/roadmap/design-todo.md).

- For an experiment definition, follow [Adding or Rerunning Experiments](#adding-or-rerunning-experiments).
  Preparing a definition ends with validation and documentation. Launch jobs only when requested.
- For an existing run, trace its row in `scripts/_run_times/<date>/commands.md`
  through the dated wrapper, family script and YAML. Check the shared pipeline
  for the actual stop and resume rules. A table row alone says nothing about run status.
- For local checks, start with the focused [tests](#testing-guidelines) under `test/`.
  For server work, see the [runbook](doc/guides/ProMoE-REPA.md) and
  [tmux rules](#workflow-rules). Preserve existing checkpoints and user changes.

## Project Structure & Module Organization

Root-level training scripts own the model registries. `sample.py` merges all
four registries for inference.

| Entry point | Scope |
|---|---|
| `train.py` | ProMoE-TC, including `ProMoE_TC_{B,L,XL}_clean_route_corr_router`, standalone B teacher and corrector models, ProMoE-EC, DiT and DiffMoE |
| `train_with_repa.py` | REPA, shared, conditional, dynamic and router variants |
| `train_with_MoS_repa.py` | MoS-REPA, teacher-block routing, multi-align and cross-alignment variants |
| `train_with_mae.py` | MAE `group_align` and `group_align_proj` |

- `config.py` defines `cfg` and the `DiT_*_config` templates. `utils.py` provides
  `deep_update`, `load_vae`, `TrainingMonitor` and common CLI helpers.
- `latent_ram_cache.py` manages cached input latents. `hw_monitor.py` measures
  throughput, MFU and step timings. `sample_expert_load.py` records conditional
  routing counts during sampling.
- `models/`: architecture implementations; keep the `models_*.py` naming convention.
- `models/models_ProMoE_TC_corr_router.py` builds references and applies the corrector. `models/models_ProMoE_TC_clean_route.py` defines the teacher targets and losses. `models/models_ProMoE_TC_clean_route_corr_router.py` combines them.
- `models/auxiliary_loss.py` controls auxiliary gradients. `models/moe_grouped_gemm.py` dispatches expert computation and `models/triton_grouped_gemm.py` provides the Triton backend.
- `model.py`: root-level reference file that is not imported by the main training/sampling entrypoints; project model implementations live under `models/`.
- `repa/`: REPA helper package used by `train_with_repa.py` and `train_with_MoS_repa.py` (`encoder.py`, `loss.py`).
- `preprocess/`: VAE latent preprocessing, parquet-direct latent encoding, ImageNet preparation helpers, and shared cache files such as `preprocess/image_paths_cache.txt` and `preprocess/latent_paths_cache.txt`.
- `evaluation/`: OpenAI-style evaluation pipeline (`run_eval.py`, `evaluator.py`, `download_ref_batches.py`).
- `analyses/` contains top-level entrypoints. Keep shared logic in subpackages,
  [analyses/README.md](analyses/README.md) brief and detailed usage beside
  each script in `analyses/<basename>.md`.
- `scripts/clean_route/` holds standalone teacher and schedule experiments.
  `scripts/corr_router/` holds the correction-router and combination scripts.
  Each family under `scripts/` has its own wrappers. The dated launchers in
  `scripts/_run_times/` select GPUs and call those wrappers.
- For earlier families, start from the corresponding dated `commands.md`,
  its adjacent `*-describe.txt` files and the model registry. Examples include
  `scripts/repa/`, `scripts/MoS_repa/`, `scripts/dynamic_repa/`,
  `scripts/mae_align/`, `scripts/image_shared/` and `scripts/regcombo/`.
- `scripts/capacity_combo/` retains only the `HROP` wrapper, evaluation helper
  and `hrop_gate_then_q0p4.sh`. The nine unlaunched arms (`H`, `HO`, `HP`,
  `HR`, `HOP`, `HRO`, `HRP`, `HO_norm`, `HROP_norm`) and old queue were
  deleted on 2026-09-14. See [earlier studies and exceptions](#earlier-studies-and-exceptions).
- `command-tables/` contains the optional CSV export template.
- `collapse_smoking_test/`, `collapse_smoking_test_10k/`: crash-diagnosis smoke configs, logs, summaries, and rerun helpers for cross-alignment stability work.
- `tb_smoke_200/`, `tb_smoke_500/`: TensorBoard/`TrainingMonitor` smoke harnesses for selected cross-alignment configs.
- `research_on_expert_learning_signal_balance/`: retained research note and the shared `git_provenance.py` utility. The former credit-rate continuation implementation, configs, launchers, and tests were removed; do not treat archived continuation outputs as experiments or paper evidence.
- `REPA/` (uppercase): separate upstream-style subproject with its own docs and `AGENTS.md`.
- `ProMoE-Plus-Paper/`: separate gitignored paper subproject (nested Git repository); ignore and treat as out of scope unless explicitly requested.

- `bash scripts/run_backfill_dec_expert_load_4gpu.sh --dry-run` previews the December
  3–13 sampling statistics queue without claiming GPUs.
- [doc/README.md](doc/README.md) indexes the guides, roadmap and archives.
  `ablation-conclusions-knowledge-base.md` is a dated snapshot. Check results
  against the matching scale, checkpoint, CFG and evaluator output.
  `_previous_results/`, `doc/archive/` and `plans/` are historical references.
- `.agents/skills/` holds the Codex experiment workflows, `check` and
  `check-cc` for change reviews, `inspect` and `inspect-cc` for repository
  audits, `clear-ml-writing` for manuscripts and `ppt-master` for presentations.
  Keep corresponding workflows in `.claude/skills/` in sync when editing
  shared conventions. `.codex/skills/` holds the separate `init` and `clear`
  helpers.

The default output layout is `outputs/<model_name>/<config_stem>/`.
A top-level `output_dir` overrides only the root. The config basename
determines `custom_cfg_name`.

- `checkpoints/ckpt_step_*.pth`
- `training.log`, `sample.log`
- `tensorboard/`
- `sample/step<step>/img<...>/images`
- `sample/step<step>/img<...>/images_eval_openai.txt` and, when recorded, `expert_load_stats.npz` and `expert_load_summary.json` alongside `images/`
- `sample/step<step>/<analysis_name>/` for analysis artifacts such as `flops_eval/` and t-SNE outputs

## Current Research Scope and Storage Policy

### December routing experiments

The [2026-12-13](scripts/_run_times/2026_12_13/commands.md) and
[2026-12-16](scripts/_run_times/2026_12_16/commands.md) batches vary the teacher
input and the classes used to generate the student's reference. The
[2026-12-17](scripts/_run_times/2026_12_17/commands.md) batch varies the
corrector inputs. Keep same-run resumes in their original output directories.

The [2026-12-19 B/L controls](scripts/_run_times/2026_12_19/commands.md) use
`ProMoE_TC_{B,L}_clean_route_corr_router` with a real clean teacher at `t=0`,
`align_detach_base: true` and KL weight `0.0005` at temperature `0.07` from step 0.
Both scales compare `ref_token_only` (`e, h`) with `ref_token_delta_sigma`
(`e, h, Δσ`). The latter is the parent for the December 21, 22 and 24 ablations.

- `s1_null + drop1p0 + ref_vel_no_corr` uses null-class velocity for both
  rollback (`previous_state_null_class: true`) and clean estimation
  (`reference_dropout_mode: null_class`, `no_reference_prob: 1.0`).
  Non-endpoint conditional students receive an estimated reference.
  `zero_reference_at_t1000: true` clears the student reference at the endpoint.
  Both auxiliary passes use base routing under `no_grad`.
- The corrector receives the reference patch embedding `e`, current MoE
  token `h` and, for `reference_time_mode: delta_sigma`, a fixed sinusoidal
  encoding of `1000 * max(sigma_ref - sigma, 0)`. It has width 256 and uses
  `skip_intervals: [1, 4, 5, 10, 20, 50]`. Raw cosine scores `s` and condition
  `c` are masked as inputs. Student Top-1 selection and gating still use `s + δ`.
- The [2026-12-21 B controls](scripts/_run_times/2026_12_21/commands.md) use
  raw-score MSE (`align_mse`, weight `0.005`) or `no_align` (weight `0.0`).
  Zero weight keeps flow matching (FM), student routing contrastive loss
  and clean-teacher diagnostics active.

### 2026-12-22 ablations

The [launch table](scripts/_run_times/2026_12_22/commands.md) lists five B
runs and two L runs in priority order. All start fresh on four GPUs. Suffixes
below follow `ref_token_delta_sigma_`. Omitted `detach_inputs` defaults to `true`.

| Priority | Scale | Suffix | Direct comparison and change |
|---|---|---|---|
| 1 | B | `align_centered_mse` | December 21 `align_mse` with `align_loss_type: centered_mse`, still at `0.005` |
| 2 | B | `align_centered_l1` | Row 1 with `align_loss_type: centered_l1` and gradient-calibrated `align_lam: 0.001` |
| 3 | B | `align_lam0p005` | December 19 B KL weight ×10, giving `0.005` |
| 4 | B | `align_lam0p00005` | December 19 B KL weight ÷10, giving `0.00005` |
| 5 | B | `no_align_no_input_detach` | December 21 `no_align` with `detach_inputs: false` |
| 6 | L | `no_align` | Only `align_lam: 0.0` changes in the December 19 L YAML. Input detach stays on by default. |
| 7 | L | `no_align_no_input_detach` | Row 6 with only `detach_inputs: false` |

Rows 3 and 4 change only `clean_route_config.align_lam`. With the December 21
`no_align` and December 19 KL controls the four weights are `0`, `0.00005`,
`0.0005` and `0.005`. Row 3 uses KL and row 1 uses centered MSE at the same
coefficient.

Compare rows 6 and 7 at both 300K and 500K to isolate input detach on L.
Row 6 matches the December 21 B `ref_token_delta_sigma_no_align` settings
for the corrector and alignment. Row 7 matches row 5.

Rows 5 and 7 allow FM gradients through `δ` into `x_embedder` via `e` and
earlier DiT blocks via `h`. December 24 P7 tests the B counterpart with KL.
By explicit user request,
`scripts/_run_times/2026_12_22/commands.md` appends a second standalone Markdown
table listing currently running L-scale experiments that can be stopped to free
GPUs.

### 2026-12-24 paper experiments

The [first three launchers](scripts/_run_times/2026_12_24/commands.md) resume
the original L runs. P4 is a fresh four-GPU B ablation of the December 19
three-input KL control. `previous_state_mode: same_noise` reuses the sample's
clean latent and noise in place of the S1 velocity prediction. Set the S1-only
`previous_state_null_class` flag to `false`. Keep the null-class S2 estimate
under `no_grad`, detached corrector inputs and CFG-fused sampling unchanged.

Keep P5–P7 in a separate four-column table in the same `commands.md` for
copying. Each starts fresh on four GPUs and changes one field in the
same-scale December 19 `ref_token_delta_sigma` control (KL weight 0.0005).

- P5 (B) and P6 (L) set only `clean_route_config.teacher_input: estimated_null`.
  The class-conditioned teacher at t=0 consumes the same null-class S2 estimate
  as the student, before the student's endpoint mask. No XL arm is scheduled.
- P7 (B) sets only `corr_router_config.detach_inputs: false`. Keep the clean
  teacher and `align_detach_base: true`. KL and FM can reach the backbone
  through the corrector's inputs. Both reference passes stay under `no_grad`.

### Evaluation and resume rules

For every new training run, set top-level `save_ckpt_interval: 10000` in
the YAML, including fresh copies of older configs and new `_vN` runs.
This keeps checkpoints every 10K steps for analysis and recovery. Preserve
existing YAMLs on same-run resumes. Keep sampling, evaluation and FID gates
on their own schedules.

Fresh B/L runs use four GPUs and new XL runs default to eight. Preserve
the declared GPU count on resume and the documented exceptions for older
batches. Use `global_seed: 0`, `total_train_batch_size: 256`, `lr: 0.0001`
and `img_num_workers: 16`. The December controls above use 250 sampling
steps with `corr_reference_velocity: cfg`. Evaluate CFG 1.0 and 1.5 with
50K images each at every requested checkpoint.

| Experiment | Action after valid 300K FID and IS at both CFGs |
|---|---|
| B unless explicitly exempted | Continue to 500K only if CFG 1.0 FID < 30.86 **and** CFG 1.5 FID < 9.73. |
| December 19 L `ref_token_only` and `ref_token_delta_sigma`, December 24 L `estimated_null` (P6) | Continue only if CFG 1.0 FID < 14.29. Set `CFG1_300K_FID_GATE_LIMIT="14.29"`. |
| L `ref_token_delta_sigma_no_align` and `ref_token_delta_sigma_no_align_no_input_detach` | Continue the same run to 500K without a FID threshold and evaluate both CFGs again. Use `num_steps: 500001` and `step_list_for_sample: [300000, 500000]`. |
| Earlier L/XL runs with a 500K phase and no configured limit | Continue the same run to 500K and evaluate both CFGs again. |

Use [the B pipeline](scripts/corr_router/_reference_dropout_train_sample_eval.sh)
or [the L/XL pipeline](scripts/corr_router/_L_corr_router_train_sample_eval.sh)
for these experiments. Both use [shared metric checks](scripts/_eval_metric_helpers.sh).
Equality or worse at a threshold stops normally. Missing, invalid or ambiguous
gate metrics are errors. Recheck 300K results before any later phase, even
if a 500K checkpoint exists. On a 300K-only resume, finish incomplete
evaluations even with `PROMOE_PIN_RESUME_CHECKPOINT=1`. Never infer success
or failure from 50K/200K checkpoints, training loss or auxiliary loss alone.

The canonical ProMoE-TC B baseline is fixed by the user (2026-09-21).

| Checkpoint | CFG 1.0 FID / IS | CFG 1.5 FID / IS |
|---|---|---|
| 300K | 30.86 / 48.35 | 9.73 / 121.25 |
| 500K | 24.44 / 60.38 | 6.39 / 154.21 |

The separately trained "fresh routing baseline" is void. Never use it for
comparisons or gates. B baselines apply only to B. The
[ICLR 2026 conference paper, Table 3](https://proceedings.iclr.cc/paper_files/paper/2026/file/2847043899e1171183ceadf86bdbb280-Paper-Conference.pdf#page=7)
reports Rectified Flow 500K FIDs (CFG 1.0 / 1.5) of `11.61 / 2.79` for L
and `9.44 / 2.59` for XL. Never use the 500K values as 300K thresholds.

### Storage and reproducibility

The output bucket must be a real directory under `outputs/`. Never use
symlinks for experiment results. `/home/dev` must not contain any
`promoe*` directory. Research papers and source packages belong in the
repository-level `literature/` directory. Keep only the checkpoints and
analysis artifacts needed for reproducibility; regenerable PNG samples may be
discarded after evaluator artifacts are verified.

Never write experiment results outside this repository. Checkpoints, logs,
samples, evaluator outputs, TensorBoard data, metrics, manifests, and analysis
artifacts must use paths under the repository's `outputs/` or other
repository-tracked experiment directories. External dataset, VAE, and teacher
checkpoint caches are input dependencies and do not authorize placing outputs
under `/home/dev`, `/tmp`, or any other path outside the repository.

Do not revive deleted continuation studies by loading a checkpoint from another
experiment. Any future credit-redistribution or similar optimization study
must be implemented as a fresh, step-0-controlled experiment with matched
seeds, data order, optimizer settings, and the canonical B 300K dual-CFG gate.

Use the [earlier studies and exceptions](#earlier-studies-and-exceptions)
when working on historical runs. Keep deleted experiments retired. New
adaptive-depth variants or a revival of the H/R/O/P matrix require an
explicit user decision. DINO is limited to routing, load or specialization
signals.

## Build, Test, and Development Commands

On a new GPU server, preview `bash scripts/setup_env.sh --dry-run`.
`bash scripts/setup_env.sh` provisions `promoe_gemm` for training and sampling
(Python 3.10, PyTorch 2.9.1) and `fid_eval` for evaluation (Python 3.9).
Use `--train-only` or `--eval-only` to update a single environment. The
[runbook](doc/guides/ProMoE-REPA.md) covers deployment paths and overrides.

For a scheduled experiment, use the command in its dated `commands.md`.
The examples below exercise individual entrypoints and older families.
Direct Python commands bypass the wrapper's GPU claims, output checks
and continuation gates.

Use the entrypoint for the family you are working on. All training scripts
and `sample.py` accept `--vae-path` for a local VAE. Both REPA training
scripts also accept `--repa-enc-path` for local teacher weights.

```bash
python train.py --config configs/004_ProMoE_L.yaml
python train_with_repa.py --config configs/004_ProMoE_B_repa.yaml
python train_with_MoS_repa.py --config configs/004_ProMoE_B_repa_MoS.yaml
python train_with_mae.py --config configs/004_ProMoE_B_mae_align.yaml
```

Precompute VAE latents:

```bash
python preprocess/preprocess_vae.py \
  --latent_save_root /path/to/ImageNet/sd-vae-ft-mse_Latents_256img_npz
```

Sampling (explicit step/CFG/num samples):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python sample.py \
  --config configs/004_ProMoE_B_repa.yaml \
  --step_list_for_sample 300000,500000 \
  --guide_scale_list 1.0,1.5 \
  --num_fid_samples 50000
```

Run FLOPs / activated-parameter / expert-frequency analysis:

```bash
python analyses/run_compute_flops.py \
  --ckpt outputs/ProMoE_TC_REPA_B/004_ProMoE_B_repa/checkpoints/ckpt_step_500000.pth \
  --num-samples-per-class 5 \
  --guide-scale 1.0 \
  --save-every-steps 50
```

Run MoS routing analysis:

```bash
python analyses/run_mos_routing_analysis.py \
  --ckpt outputs/ProMoE_TC_REPA_MoS_Naive_Choice_B/004_ProMoE_B_repa_MoS_naive_choice_b3_5/checkpoints/ckpt_step_500000.pth
```

Find earlier train, sample and evaluation wrappers with
`rg --files scripts -g 'run_*_train_sample_eval.sh'`. The
[server runbook](doc/guides/ProMoE-REPA.md) includes REPA and MoS-REPA
examples. Use the corresponding dated launch table for GPU allocation.

### Shell Script Convention

Start each new train + sample + eval wrapper from `scripts/template.sh`.
Read the matching convention in `CLAUDE.md`. For correction-router runs
reuse the template-based shared pipeline for the correct scale. Keep
`CONFIG` and `LOG` in the family script. Change the training entrypoint
only as the model family requires. Do not add new split-purpose launchers.

- Source `scripts/_python_env.sh` for `/mnt/data2/yujie/.conda/envs/promoe_gemm/bin/python`
  and `/mnt/data2/yujie/.conda/envs/fid_eval/bin/python`. Never hardcode these
  in wrappers or use `conda activate` at runtime. Fail before touching outputs
  if unavailable. Local fallback requires explicit `PROMOE_ALLOW_LOCAL_FALLBACK=1`.
- All new and rerun YAMLs must set `latent_data_path` to
  `/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz`
  (user rule, 2026-11-15). Use the same shell default. Write any explicit
  `PROMOE_LATENT_PATH` override into the temporary training YAML.
- Preserve `set -euo pipefail`, `SCRIPT_DIR` / `REPO_ROOT` discovery, inline
  Python YAML parsing, the parsed-field count check and the
  `find ... -name images | sort -V` evaluation traversal.
- On a single host validate that `PROMOE_GPU_IDS_OVERRIDE` contains distinct IDs matching the
  YAML GPU count. Write them into the temporary training YAML, use them for
  sampling and use the first for evaluation.
- For each `step_list_for_sample` checkpoint, stop training for sampling and
  evaluation before resuming. Preserve the YAML basename and set
  `resume_checkpoint: true` in every phase. Use `num_steps = step + 1` for
  intermediate phases and the original `num_steps` for the last phase.
- `PROMOE_RESUME=0` requires an empty, real output directory and a fresh
  start. `PROMOE_RESUME=1` requires this run's own checkpoint. Skip training
  for a saved phase, then skip evaluation only if every requested CFG has
  valid metrics. Never substitute another run's weights.
- The template itself has no FID gate. Enforce the [continuation rules](#evaluation-and-resume-rules)
  in the family pipeline or supervisor using `scripts/_eval_metric_helpers.sh`
  (`promoe_eval_file_metrics_valid`, `promoe_300k_fid_gate` or
  `promoe_300k_cfg1_fid_gate`). Avoid ad hoc parsing of evaluator output.
- Set `LOG="${REPO_ROOT}/logs/log_<name>.log"` and run `mkdir -p "$(dirname "$LOG")"`
  before writing the combined log.
  Keep `training.log` and `sample.log` under the experiment output directory.
  Omit ANSI colours. Archive retired logs under `logs/archived/<date>/`
  per [logs/README.md](logs/README.md).
- Preserve `log_code_version` for each executed phase. Record the Git commit,
  modified tracked-file count, root Python and config hashes and combined
  `models/*.py` and `repa/*.py` hashes.

### Run-Time GPU Allocation

#### XL on two four-GPU DLC nodes

The two 2026-12-16 XL wrappers default to one eight-GPU host. Use `--peer ROLE`
once or `--auto` on both hosts for 2×4. Manual launches require
`PROMOE_NNODES=2 NODE_RANK=0|1 MASTER_ADDR=... MASTER_PORT=...` on each host.
For a new two-host wrapper use `new_run.sh --nodes 2 --gpus 8` with the L/XL
corr_router pipeline and specify the launch mode in the command table.

In this mode every controller holds a separate Bash process that calls
`promoe_claim_gpus 4` until the last local task exits. A manual override lists
four local IDs. The temporary YAML keeps the eight global IDs. Only local
`CUDA_VISIBLE_DEVICES` changes. Node 0 evaluates on its first claimed GPU and
decides all resume and gate actions through the shared shell functions.
Single-host and two-host XL share the same output lease outside the bucket.
See [the runbook](doc/guides/ProMoE-REPA.md#xl-2x4) for NAS locks and recovery.

#### Standard single-host wrappers

- After creating a semantic script under `scripts/<family>/`, create its launch wrapper with `scripts/_run_times/new_run.sh --script scripts/<family>/run_<...>.sh --gpus N [--date YYYY_MM_DD] [--desc <name>] [--dry-run]`. Use `--dry-run` first, inspect the plan, then write. The allocator accepts any positive integer; experiment defaults are 4 GPUs, or 8 for XL.
- `new_run.sh` writes placeholder YAML `gpu_ids: [0, ..., N-1]` to fix DDP world size, and creates `scripts/_run_times/<date>/<desc>.sh` with no slot prefix. `--date` only groups files; `--desc` defaults to the distinguishing semantic-script name. It refuses to overwrite an existing wrapper.
- At launch, the wrapper sources `scripts/_run_times/claim_gpus.sh`, calls `promoe_claim_gpus N` directly (never through command substitution), and exports `PROMOE_GPU_IDS_OVERRIDE` before `exec bash` of the semantic script. A manual override takes precedence; the semantic script still validates its count.
- Idle GPUs have memory use at or below `PROMOE_GPU_IDLE_MAX_MIB` (default 100 MiB) and no live PID claim. Selection uses a shared `flock` and claims under `/tmp/promoe_gpu_claims`; stale claims are reusable. Too few idle GPUs is a hard failure, not a queue. Do not reimplement this logic in experiment scripts.
- All arms of one comparison must use the same GPU count and valid global-batch divisibility: per-rank routing statistics change with world size. A 2-GPU arm is not directly comparable with the 4-GPU canonical baseline.
- Pre-2026-09-23 wrappers retain their legacy slot prefixes and fixed GPU assignments. The `2026_08_05` batch's `.1`/`.2`/`.3`/`.4` prefixes represent historical manual 2-GPU packing; neither legacy layout governs new wrappers.
- Queue or supervisor scripts that chain experiments must run inside an attached tmux session, hold a repository-local `flock`, and advance only after the preceding wrapper exits. They must not use shell backgrounding (`&`, `nohup`, or detached execution).

### Run-Time Command Tables and Descriptions

Every affected `scripts/_run_times/<date>/` directory must carry `commands.md`. Create or refresh it whenever a wrapper is added, renamed, or removed; `new_run.sh` does not generate it, so the calling workflow must. The file contains only a Markdown table with this exact header, a separator row, and one row per launch wrapper:

```text
| 实验描述 | git分支 | 启动命令 | 输出位置 |
|---|---|---|---|
| <中文实验描述>（N 卡） | <branch> | bash scripts/_run_times/<date>/<desc>.sh | outputs/<model_name>/<custom_cfg_name>/ |
```

Use plain-text cells with no wrapping quotes or backticks, no title, introduction, or notes. Preserve an explicit batch priority order, including the December 19, 21 and 22 tables. Otherwise sort current wrappers by filename. Sort legacy slot prefixes naturally, preserving their `Slot X.Y · GPU a-b ·` description prefix. Resolve each row through wrapper → semantic script → YAML, use the current branch unless a per-experiment branch is specified, and derive output paths from the effective output root. Exclude helpers. Put unresolved-row notes in chat.

After creating or re-bucketing a wrapper, generate its adjacent `<wrapper-stem>-describe.txt` with `describe-experiment`. The Markdown table is the maintained launch index; the `command-table` skill separately exports RFC 4180 `commands.csv` for Notion/Excel and does not replace or retire `commands.md`. Report an existing CSV as stale when its wrapper set changes, unless CSV regeneration was also requested.

### Evaluation Environment

Use the TensorFlow environment `fid_eval` installed by `scripts/setup_env.sh`.
From the repository root, point the evaluator at the generated PNG directory.

```bash
python evaluation/run_eval.py /path/to/generated/images --count 50000
```

The pinned environment preserves the historical OpenAI evaluation stack. The
`run_eval.py` default `--eval-device auto` uses a visible GPU only when this
TensorFlow build covers its compute capability; on newer architectures such as
Hopper it falls back to CPU rather than emitting invalid activations.

Pack PNGs to NPZ without running evaluator:

```bash
python evaluation/run_eval.py /path/to/generated/images --count 50000 --no-eval
```

## Coding Style & Naming Conventions
- Follow existing style in touched files: 4-space indentation, `snake_case` functions/variables, `PascalCase` classes.
- Preserve existing import grouping and logging-heavy style.
- Keep config filenames in the numeric-prefixed style (for example `004_*.yaml`).
- Wrapper/config names like `b3_5` are human-readable 1-indexed block ranges; YAML `align_blocks` stays 0-indexed Python-style (for example `b3_5` pairs with `align_blocks: [2, 3, 4]`).
- Add overrides in YAML and rely on `deep_update` to only replace intended keys.

## Adding or Rerunning Experiments
For config-only ablations, create a new YAML and a template-based shell wrapper while keeping `model_name` unchanged. Add config flags with defaults that preserve existing behavior, and create a run-time wrapper through `scripts/_run_times/new_run.sh`. If the user asks for only one stage (for example Python only or YAML only), complete that stage without creating later artifacts or launching anything.

For new model variants:

1. Add the model under `models/models_ProMoE_TC_<variant>.py` or, for Expert-Choice family work, `models/models_ProMoE_EC_<variant>.py`.
2. Register the `model_name` in the appropriate `model_dict` in `train.py`, `train_with_repa.py`, `train_with_MoS_repa.py`, or `train_with_mae.py`; `sample.py` merges all registries automatically.
   For routing variants also check `CLEAN_ROUTE_MODELS` (teacher supervision),
   `CORR_REFERENCE_MODELS` (training reference inputs) and `CORR_ROUTER_MODELS`
   (sampling corrector). The dual-teacher model needs training references only.
3. Add `configs/004_ProMoE_<size>_<variant>.yaml`, keeping `model_name`, config filename, and wrapper name aligned.
4. Create a `scripts/<family>/run_<size>_<variant>_train_sample_eval.sh` wrapper from `scripts/template.sh`.
5. Validate with `python -m py_compile <modified_python_files>` and `python scripts/check_output_dir.py --config <config>`.
6. Preview `scripts/_run_times/new_run.sh --script <wrapper> --gpus N --dry-run`.
   Check the date, scripts, config and placeholder GPU IDs before repeating without `--dry-run`.
7. Generate the adjacent `*-describe.txt` and update the date directory's `commands.md`.

Before rerunning an experiment after model-code changes, do not reuse the old config name if an output directory already exists. Use `python scripts/check_output_dir.py --suggest-version <config>` and move the config, semantic script, and run-time wrapper together to a fresh `_vN` name so the new run writes to a clean `outputs/<model_name>/<custom_cfg_name>/` directory.

### Codex Experiment Workflow Skills

Use the corresponding `.agents/skills/<name>/SKILL.md`. These four workflows
prepare definitions only. Never launch jobs, preprocess, download data,
modify runtime artifacts or change Git state (including staging, committing,
pushing, amending, resetting or stashing). Preserve unrelated work. For Codex
procedures follow `.agents/skills/`. For project rules use this file, verify
behavior in code and YAML, and treat `CLAUDE.md` as supplemental.

- [new-experiment](.agents/skills/new-experiment/SKILL.md) covers new models,
  config ablations and missing launchers. Inventory existing files first.
  Reuse compatible work, fill gaps and avoid duplicate launchers or output
  directories. Use this workflow for independent copies and parallel seeds.
- [rerun-experiment](.agents/skills/rerun-experiment/SKILL.md) versions a
  complete existing definition. Check prior versions, then rename the YAML,
  family script and dated wrapper together with `apply_patch` add/delete
  operations. Update `CONFIG=`, `LOG=` and `exec bash` references. Preserve
  executable modes, GPU count, claim logic and YAML IDs. Never call
  `new_run.sh` during a rename or touch old outputs. Rebuild descriptions
  and the launch table. If the dated wrapper is missing or both versions
  must coexist, use `new-experiment`.
- [describe-experiment](.agents/skills/describe-experiment/SKILL.md) writes
  only the adjacent `*-describe.txt`. Verify the wrapper, YAML, registry and
  implementation. Give two to four numbered changes in Chinese-first bilingual
  plain text. Compare with base TC/EC and the direct parent or control.
  Support equivalence, parameter and checkpoint claims with evidence.
  Repair descriptions in place without advancing `_vN` or changing GPUs.
- [command-table](.agents/skills/command-table/SKILL.md) exports only
  `scripts/_run_times/<date>/commands.csv`. Use
  `command-tables/command-table-template.csv`, plain text, RFC 4180 quoting
  and the exact columns `实验描述,git分支,启动命令,输出位置`. Sort by filename
  or natural legacy slot order. Follow the branch and output rules above.
  Report unresolved rows or mismatches and leave `commands.md` intact.

## Testing Guidelines

Run `unittest` from the repository root. Put new permanent regression tests
in `test/test_*.py`. Existing tests also live under `analyses/`, `models/`,
`preprocess/` and `evaluation/`. Use module names when a directory lacks
`__init__.py`. Use `promoe_gemm` for model tests and `fid_eval` for tests
that import TensorFlow.

Choose checks that cover the change. The following commands exercise gate
boundaries, the December ablations and sampling statistics independently.

```bash
python -m unittest -v test.test_300k_fid_gate
python -m unittest discover -s test -t . -p 'test_*_2026_12_22.py'
python -m unittest -v test.test_sample_expert_load test.test_backfill_sample_expert_load
```

- For Python edits run `python -m py_compile <modified_python_files>`.
  For wrappers run `bash -n <script>` per file and check the YAML with
  `python scripts/check_output_dir.py --config <config>` for a fresh run.
- For routing or loss changes, check forward and gradient behavior with
  the relevant model tests and `test.test_auxiliary_loss_backward`. For
  resume changes include `test.test_optimizer_resume_compat` and pipeline tests.
- For dataset traversal, latent mapping or preprocessing changes, rebuild
  the affected generated index (`preprocess/image_paths_cache.txt` for images,
  `preprocess/latent_paths_cache.txt` for encoded latents) before data checks.
- For new analysis entrypoints, include `analyses/<basename>.md`, keep
  shared logic in a subpackage and check the CLI with `--help`.

When a GPU smoke run is requested, use the relevant entrypoint or family
wrapper and inspect the training, sampling and evaluation logs. For
cross-alignment monitoring use `bash tb_smoke_200/run_all.sh` or
`bash tb_smoke_500/run_all.sh` and check `monitor/` TensorBoard scalars.
Follow the workflow and cleanup rules below.

## Workflow Rules
- Clean up smoke-test artifacts immediately after a smoke or sanity run finishes, whether it succeeds or fails. Remove temporary configs, temporary scripts, and smoke-only output directories such as `outputs/<model>/<smoke_cfg>/`; do not delete long-lived real outputs, `pretrained_ckpt/`, `training_logs/`, or project-level caches unless explicitly requested.
- Run long-lived background processes in a new tmux window of the current session. Do not use `command &`, `nohup`, or detached shell backgrounding for training, sampling, long evals, watch loops, or dev servers.
- Before launching a long-lived tmux command, require an attached tmux session:

```bash
test -n "${TMUX:-}" || { echo "not inside tmux - attach first"; exit 1; }
tmux new-window -t "$(tmux display-message -p '#S')" -n <name> '<command>'
```

- If `$TMUX` is unset, abort and ask the user to attach to tmux first. Short synchronous commands such as `ls`, `rg`, `py_compile`, and `git status` should still run in the foreground.
- Treat the vendored `REPA/` uppercase subproject as separate scope. Do not edit it unless the user explicitly asks for that subproject.

## Commit & Pull Request Guidelines
Use concise, imperative, single-scope commit subjects. In PR descriptions, include:

- Affected model family/config(s).
- Whether the path is `train.py`, `train_with_repa.py`, `train_with_MoS_repa.py`, or `train_with_mae.py`.
- Dataset layout assumptions (especially `train/` path and latent sibling path).
- GPU assumptions (`gpu_ids`, world size, sampling GPUs).
- Evidence of behavior change (logs, sample folders, metric outputs).

When the user asks to push, treat that as permission to commit relevant current WIP first, then push. Still stage explicit paths only; do not use `git add -A` or `git add .`, do not stage secrets or `*.local.json`, do not bypass hooks with `--no-verify`, and do not force-push to `main` or `master`.

## Configuration Notes

### Data, devices and runtime

- The December configs set both `use_pre_latents: true` and `use_encoded_latents: true`.
  `train.py` reads `<latent_data_path>/<label>/*.latent.npz` directly through
  `LatentFolder`. Numeric directories encode class IDs. Synsets follow sorted
  `ImageFolder` order. The generated index is `preprocess/latent_paths_cache.txt`.
  No JPEG tree is required for these runs.
- In image mode, `cfg.data_path` defaults to `/lustre01/yujie/dataset/imagenet/train`
  and supports `PROMOE_DATA_PATH` or a YAML override. When only `use_pre_latents`
  is true, paths come from `preprocess/image_paths_cache.txt`. The loader replaces
  `train` with `sd-vae-ft-mse_Latents_256img_npz` and changes the extension to
  `.latent.npz`. Only the final `train` component may contain that substring.
  REPA and MoS-REPA still need raw images for teacher features.
- If latents are missing, prepare them once manually with
  `bash preprocess/prepare_imagenet.sh` on the data server. Keep this out of
  concurrent launchers. The script resumes encoding and rebuilds sorted
  indexes. With existing parquet shards it uses
  `preprocess/encode_latents_from_parquet.py` directly. The default shard
  directory is `/lustre01/qianyuan/data/ILSVRC/imagenet-1k/data`
  (`PROMOE_PARQUET_DIR` or `--parquet-dir` overrides it). Set `PROMOE_LATENT_PATH`
  to the prepared directory if it differs from the deployment default.
- `PROMOE_LATENT_RAM_CACHE` controls the shared input cache for encoded latents.
  It defaults to enabled. `PROMOE_LATENT_RAM_CACHE_DIR` overrides the cache
  location. `PROMOE_HW_MONITOR` controls performance logging.
- For eligible BF16 expert layers, `PROMOE_MOE_GROUPED_GEMM_BACKEND=auto`
  probes CUTLASS or Triton. Preserve the per-expert fallback and checkpoint
  layout. `PROMOE_MOE_GROUPED_GEMM=0` disables grouped dispatch.
- `custom_cfg_name` is auto-injected from `--config` filename stem and used in output path construction.
- Training uses `gpu_ids` from YAML to set `CUDA_VISIBLE_DEVICES` when provided.
- `total_train_batch_size` is global; `train.py` derives `train_batch_size = total_train_batch_size // world_size`. Changing a run from four to two GPUs therefore changes the per-GPU batch but not the configured global batch (verify divisibility before launching).
- Sampling uses `sample_gpu_ids` only if provided; otherwise it uses all visible GPUs.

### Clean-route and correction-router models

Keep `clean_route_config`, `corr_router_config` and `MoE_config` as siblings
under `DiT_<size>_config`. Sampling controls live at the top level.

- The combination requires `teacher_sigma_ratio: 0.0`. Its no-grad teacher uses
  the true class and uncorrected scores. `teacher_input: clean` uses the real
  latent and can share the final reference forward. `estimated` uses an unmasked
  conditional estimate. `estimated_null` shares the null-class estimate before
  student endpoint masking and requires `reference_dropout_mode: null_class`
  with `no_reference_prob: 1.0`.
- The combination's `align_detach_base` and `align_detach_correction` flags
  default to false and are mutually exclusive. They change only the alignment
  scores to `sg(s) + δ` or `s + sg(δ)`, respectively. `sg` stops the gradient
  of its argument. `corr_router_config.detach_inputs` separately controls
  gradients through the corrector inputs.
- `align_block_reduction` defaults to `sum`. With `mean`, each block divides
  its alignment weight by the number of MoE blocks (B/L/XL use 6/12/14).
  `clean_route_align_loss` sums the weighted losses. `clean_route_kl` is a
  diagnostic across objectives.
- Clean-route scheduling applies to the selected `align_loss_type` (`kl` by default,
  `mse`, `centered_mse`, `centered_l1` or `hard_ce`). Dual-teacher and projector
  models support only `kl`. For `centered_mse` and `centered_l1`, subtract each
  token's mean over experts separately from student and teacher scores, sum
  squared or absolute differences over experts, then average over tokens. All
  score-regression objectives ignore temperature and retain KL diagnostics.
  Centering applies only to alignment. Routing and expert gates keep their original scores.
  The optional `align_start_step` and `align_warmup_steps` settings live
  under `DiT_*_config.clean_route_config`, both nonnegative integers defaulting to
  zero (the original fixed coefficient). Before the start the alignment weight is zero.
  With zero warmup it reaches `align_lam` at the start, otherwise it rises linearly
  to `align_lam` at start + warmup. `train.py` supplies the absolute optimizer
  `training_step`, shared by gradient-accumulation micro-batches and restored on
  resume. Scheduled training requires that argument; eval ignores the schedule.
  This changes only the alignment weight, leaves FM/student contrastive active, and adds
  no checkpoint parameters or buffers. Teacher passes still run for diagnostics
  while the weight is zero; logs/TensorBoard include `clean_route_align_weight`.
  Both clean-route model classes support the fields. The 2026-10-30 standalone
  `student_ratio0_align_delay100k` and `student_ratio0_align_warmup200k` configs
  use (start, warmup) = (100000, 0) and (0, 200000), respectively, with final weight
  5e-4. Each trains fresh to 300K, evaluates, resumes to 500K, then evaluates
  again on four GPUs, with CFG 1.0/1.5 and 50K samples per CFG at both steps;
  the original fixed-weight experiment is the control.
- Correction-router training supports optional `DiT_*_config.corr_router_config.detach_inputs`
  (boolean, default `True`). When `False`, active backbone inputs entering the
  corrector (`e`, `h`, and when enabled `s`, `c`, `r` in `sigma_ref` mode) keep
  their autograd graphs so corrector gradients flow back into the backbone,
  while auxiliary reference-generation passes remain under `no_grad` and
  autocast reference prestaging is skipped when `reference_embed.requires_grad`.
- `reference_dropout_mode: zero` accepts `0 <= no_reference_prob < 1`.
  `null_class` also accepts `1.0` and requires `reference_mode: previous`.
  `previous_state_null_class` also requires `previous_state_mode: model_velocity`.
  `reference_velocity_use_corrector: false` disables the corrector for
  auxiliary velocity predictions only.
- `use_token_input` enables `h`. The separate `use_reference_embedding`,
  `use_score_input`, `use_condition_input` and `use_reference_sigma_input`
  flags default to true. Setting one to false masks the corresponding
  projection's input in training and sampling.
  `reference_time_mode` defaults to `sigma_ref`. Both fixed encodings,
  `log_gap` (66 features) and `delta_sigma` (backbone width), bypass the
  timestep MLP and require `use_reference_sigma_input: true`.
- `gate_score_source` defaults to `corrected`. The combination also supports
  `base` and `decoupled`, which change the FFN weight while retaining Top-k
  selection on `s + δ`. `delta_zero_mean` centers the correction itself and
  can change the gate. Leave it off for the centered alignment experiments.
- Correction-router training supports optional `DiT_*_config.corr_router_config.previous_state_mode`:
  `model_velocity` (default) keeps the original two auxiliary no-grad forwards;
  `same_noise` constructs the previous state as `(1 - sigma_ref) * z + sigma_ref * noise`
  using the current training sample's exact clean latent and noise. This deliberately
  reintroduces the leak the default avoids: two same-noise points on the straight
  conditional path determine its clean end. Only one auxiliary
  forward remains, to predict velocity at that state and extrapolate the clean reference.
  Gap/no-reference draws, stop-gradient, losses and sampling are unchanged. `train.py`
  supplies `corr_router_z` / `corr_router_noise` to the plain model; the clean-route
  combination reuses `clean_route_z` / `clean_route_noise`, with its teacher unchanged.

### Sampling and reference velocity

- By user decision (2026-10-30), all new correction-router experiment definitions
  must explicitly set top-level `corr_reference_velocity: cfg` for sampling and
  evaluation. This includes plain corr_router, clean-route combinations,
  same-noise variants, continuation scripts, and every evaluated CFG scale.
  Generate the next step's routing reference with the CFG-fused velocity.
  Keep any `--corr-reference-velocity` CLI override consistent with `cfg`.
  New evaluation definitions for existing weights use a separate CFG-reference
  output identity so historical conditional-reference results stay distinguishable.
- Correction-router inference supports `corr_reference_velocity: conditional` (legacy fallback)
  or `cfg`, also selectable with `sample.py --corr-reference-velocity`. The latter
  uses the CFG-fused velocity at the pre-update latent to form the next step's
  reference, and by default adds `_corr_ref_cfg` to sample directory names. CFG 1.0 is
  equivalent in both modes. `sample_checkpoint_dir` lets an inference config read
  an original checkpoint into a separate output bucket; it requires explicit
  steps and exact EMA state-dict loading. The inference-only wrappers under
  `scripts/_run_times/2026_10_30/` use the two 2026-10-22 correction models' own
  300K/500K checkpoints on the training server, four GPUs, and CFG 1.0/1.5 with
  50K samples per case. The two unified `*_cfg_ref.sh` launchers replace the old
  `*_cfg_ref_300k.sh` definitions, with fresh `*_cfg_ref` output buckets; do not
  create overlapping per-step launchers. They do not call training.
  `PROMOE_RESUME` defaults to `0` and requires an empty output bucket, so all four
  cases per model are resampled, including CFG 1.0. Explicit `PROMOE_RESUME=1`
  skips valid FID/IS only within this reevaluation. Each pending case uses a
  separate sampler process, after checking all pending checkpoints.
  Original conditional-reference and historical `*_cfg_ref_300k` results are
  neither copied nor migrated. Required weights stay in the original training buckets.
  `corr_reference_separate_output: True` instead uses standard internal sample
  names for both modes. It requires an explicit `sample_checkpoint_dir` and an
  experiment output directory that does not overlap the training bucket.
  The two unified `*_cfg_ref` configs use this standard layout.
- The two `*_same_noise` pipelines under `scripts/_run_times/2026_10_27/` each
  train once to 300K on four GPUs, then run both reference modes as separate
  evaluation experiments (`*_same_noise_cond_ref` and `*_same_noise_cfg_ref`).
  Each evaluation YAML reads the same training bucket's checkpoint, uses standard
  internal names, and samples CFG 1.0 then 1.5 with 50K images each. No weights are
  copied. The shared `scripts/corr_router/_dual_reference_eval.sh` checks all four
  mode/CFG metrics and resumes the two experiments independently.
- With `reference_mode: previous`, sampling reuses the last step's estimate.
  Only this mode supports `corr_skip_first_step_corrector: true`. The
  `current`, `current_history` and `current_refined` modes require CFG-fused
  velocity and make additional preliminary predictions.
- `sample.py` records final conditional Top-k assignments for supported TC
  models by default. Disable with `record_sample_expert_load: false` or
  `--no-record-sample-expert-load`. Counts include padded sampling batches.
  Check `is_complete` and `recorded_images` in `expert_load_summary.json`
  before comparing runs. Only compatible, disjoint batches can merge.
  The [backfill](analyses/run_backfill_sample_expert_load.md) skips decoding
  and leaves PNGs and evaluator results intact.

### Other model families

- `train_with_repa.py` and `train_with_MoS_repa.py` read REPA behavior from top-level `repa_config`; model-level REPA knobs live under `DiT_*_config.repa_config` in YAML.
- MoS-REPA configs (for example `004_ProMoE_B_repa_MoS.yaml`) additionally set `DiT_*_config.repa_config.num_teacher_blocks`; keep it aligned with the chosen teacher encoder depth.
- Dynamic-select configs (`004_ProMoE_B_repa_dyna_select*.yaml`) control token selection via `DiT_B_config.repa_config.repa_select_ratio`.
- Router configs use model-level REPA knobs such as `router_repa_coeff` (`004_ProMoE_B_repa_router.yaml`) or `router_loss_decay_steps` (`004_ProMoE_B_repa_router_contra.yaml`).
- `004_ProMoE_B_repa_dyna_only.yaml` also carries a model-level `DiT_B_config.repa_config.proj_coeff` for the capped dynamic-weight ablation.
- Cross-alignment configs use model names such as `ProMoE_TC_REPA_CROSS_GLOBAL_PRE_B`, `ProMoE_TC_REPA_CROSS_GLOBAL_BLOCK_B`, `ProMoE_TC_REPA_CROSS_EXPERT_LOCAL_B`, `ProMoE_TC_REPA_CROSS_PROTO_B`, and their `ProMoE_TC_REPA_MoS_*` counterparts.
- MoS-REPA block-range configs may vary `align_blocks`, projector sharing, router norm, fused routing, dynamic coefficients, or `proj_coeff`; keep wrapper names and YAML values aligned.
- `proto_t` configs choose `proto_t_update_mode` (`direct` or `residual`) under `DiT_B_config`; the `EC_BC` proto-t configs use the expert-choice batch-choice model registry key.
- Anchor configs set `anchor_apply_mode` (`routing` or `replace`) under `DiT_B_config`.
- Proto-choice ratio configs set `contrastive_proto_choice_ratio`; wrapper/config suffixes such as `083` and `125` refer to the ratio sweep values.
- Load-balance-contrastive (lbcontra) configs set `lb_contra_mode` (`reweight`/`logit_adjust`/`balance_term`/`soft_only`) and the mode's scalar (`lb_reweight_beta` / `lb_logit_adj_tau` / `lb_balance_lambda`); only the routing-contrastive loss changes, so step-0-identical to base ProMoE.
- DAG-Fuse (dagfuse) configs set `fusion_arm` (`cond_from_shared`/`shared_from_cond`/`bidirectional`) and `fusion_num_iter`; the fusion module's up_proj is zero-init, so step-0-identical (non-strict checkpoint load).
- LS-Reg configs (`004_ProMoE_B_lsreg_*.yaml`) keep `model_name: ProMoE_TC_B_lsreg` and change only the routing-contrastive objective. `ls_apply: label` supports `ls_mode: fixed`, `dyn_both`, `dyn_under`, or `dyn_over` (with `ls_eps_base`, `ls_slope`, `ls_eps_cap`, `ls_load_map`, and optional `ls_warmup`); `ls_apply: diag` applies a detached load-proportional similarity-diagonal offset controlled by `ls_diag_strength` and `ls_diag_sign` (`+1` idea-1, `-1` inverse). The variant has no new parameters and is step-0-identical to base ProMoE; rank-0 logs realized `lsreg/mean_eps`.
- Shared-expert DAG-Fuse configs (`004_ProMoE_B_dagfuse_{dense,densenet,sharedroute,region}_*.yaml`) use `fuse_apply: none|cond|all`, `fuse_mech: dag|softmax`, and `fuse_dim` (default 64). `sharedroute` adds `fuse_top_k: 1|2`; `region` adds `region_size` (default 3) and `region_attach: shared|resid`. The augmentation is zero-initialized, so these variants are step-0-identical and can load base checkpoints non-strictly. The four sources differ in whether they consume prior dense output, prior shared outputs, router-selected shared outputs, or fixed-size region representations.
- Expert-Contra parameter ablations retain `model_name: ProMoE_TC_B_expert_contra`. `expert_contrastive_mode` is `output`, `param` (L2 RBF repulsion), or `param_cos` (magnitude-invariant cosine repulsion); parameter variants can set `expert_contrastive_include_bias`, `expert_contrastive_include_shared`, and `expert_contrastive_include_uncond`. Keep `expert_contrastive_blocks` restricted to MoE blocks. The v2 configs (`nobias`, `cos`, `shared`, `shared_uncond`, `tau0p07`, `tau7`) are one-factor-at-a-time ablations and remain backward-compatible with the baseline defaults.
- Adaptive-depth (adepth) configs set `alloc_mode=fixed_q`, `depth_q`, and `depth_warmup`; requires `top_k==1`, and zero-init gates keep it step-0-identical (non-strict).
- Image-wise shared-expert configs use `ProMoE_TC_B_image_shared` with `num_image_experts` (default 3), `image_expert_backend` (`bmm` by default, or `loop`), `image_pool_num_heads` (default 1), `image_routing_contrastive_lam`, and `image_routing_contrastive_temperature` under `DiT_B_config.MoE_config`. Only the shared branch changes: conditional and unconditional images both use the same learned-query pooling and select one image expert independently by default. Token-wise routing stays inherited from base TC; train this variant fresh.
- `ProMoE_TC_B_shared_plus_cond_image` retains the fixed shared expert and adds the same image pool only for images whose post-dropout label is conditional. Its original `e4` B config keeps shared/unconditional widths at 1536 (dense FFN width / 2), and conditional token/image widths at 768 (dense width / 4), via `moe_intermediate_size`, `shared_expert_intermediate_size`, `uncond_expert_intermediate_size`, and `image_expert_intermediate_size`. The `e4_ffn_thirds` config reuses the same model with shared/conditional-token/conditional-image widths of 1024 (dense width / 3) and an unconditional width of 2048 (2 * dense width / 3). Both schemes match FFN matrix work on conditional and unconditional branches; pooling/router overhead is extra. The token router and attention-pooling design are inherited.
- The two image-expert launch configs in `scripts/_run_times/2026_10_21/` explicitly use `num_image_experts: 4` and the `e4` filename suffix. The configurable model constructors retain their default of 3; use the launch YAML to reproduce the selected experiment.
- The additive image model accepts integer token `top_k` from 1 through
  `num_routed_experts`; image routing uses `image_top_k` (default 1). The `e4_token_top2` config
  uses 12 conditional token experts, four conditional image experts, and widths
  of 1536 for token/image/shared/unconditional FFNs. Conditional tokens activate
  two token experts, one image expert, and shared (width sum 6144), matching
  base token Top-3 plus shared in FFN matrix work. Unconditional tokens still
  execute only shared and the dedicated unconditional expert (width sum 3072).
  Image pooling/router overhead and total parameter count are additional; this
  is not an equality of complete-model FLOPs or total parameters.
- Both image expert pools support integer `image_top_k` in `[1, num_image_experts]`.
  Each image shares its selected experts across all tokens; raw selected cosine
  scores weight their summed outputs. Image contrastive guidance includes every
  selected assignment. Default Top-1 retains its original max/tie behavior.
  The `e4_image_top2` config is the counterpart of `e4_token_top2`: token Top-1
  plus image Top-2, with the same 12 token experts, four image experts, widths 1536,
  367,743,008 trainable parameters and conditional/unconditional FFN width sums
  6144/3072. It retains shared and bypasses the image branch for unconditional images.
- Loss-free (lossfree) configs set `use_lossfree_bias` and `bias_update_rate` (`u`); the per-prototype bias is a non-trainable buffer added only to top-1 selection, step-0-identical (non-strict).
- Most provided YAMLs set `resume_checkpoint: True`; when no checkpoint exists the loader logs an error and training starts from step 0.
- `sample.py` behavior:
  - if `step_list_for_sample` is set, it loads only those checkpoints;
  - otherwise it scans `checkpoints/` and loads steps divisible by `sample_every_step`;
  - `--num_fid_samples` also updates `save_img_num`.

Model registry and forward conventions:

- `train.py`, `train_with_repa.py`, `train_with_MoS_repa.py`, and `train_with_mae.py` each define a `model_dict` from `model_name` to `(ModelClass, config_key)`. Add new registrations in the training script that owns the family.
- The current `train.py` registrations include teacher-free Base-FDRR as `ProMoE_TC_B_FDRR` (`models/models_ProMoE_TC_denoising_regret.py`), `ProMoE_TC_B_lsreg` (`models/models_ProMoE_TC_lsreg.py`), and the shared-expert DAG-Fuse keys `ProMoE_TC_B_dagfuse_{dense,densenet,sharedroute,region}` (`models/models_ProMoE_TC_dagfuse_*.py`). The LS-Reg files are config-only sweeps within that registered class; each shared-expert source has its own registered class.
- `train.py` hosts base DiT/baselines, ProMoE TC/EC, EC batch-choice, proto-t, anchor, proto-choice, lbcontra (load-balance-aware routing contrastive), dagfuse (DAG-MoE shared↔cond fusion), dagfuse_shared (shared-expert augmentation), adepth (adaptive routed-FFN depth), lossfree (loss-free balancing bias), teacher-free Base-FDRR, lsreg (routing-contrastive label smoothing), structured-batch, noise-expert, and expert-contrastive families.
- `train_with_repa.py` hosts standard REPA, REPA shared/cond, dynamic REPA, router/routed/double-share REPA, and heterogeneous-expert REPA-DYNA families.
- `train_with_MoS_repa.py` hosts MoS, naive/choice/separate/blockwise/per-block/fused variants, multi-align, teacher-affinity multi-align, shared-routed spectral-responsibility multi-align, teacher-conditioned expert-geometry multi-align, first-order denoising-regret routing (`ProMoE_TC_REPA_Multi_Align_FDRR_B`), and standard REPA + MoS cross-alignment families.
- `train_with_mae.py` hosts `group_align` and `group_align_proj` families.
- Plain DiT and most ProMoE variants return a tensor. Teacher-free Base-FDRR returns `(prediction, denoising_regret_loss)` only during training and a tensor during eval; `train.py` owns this contract. REPA variants return `(pred, zs_proj)` during training. MoS-REPA, multi-align, fused MoS, and cross-alignment variants return `(pred, alignment_loss)` during training. Teacher-affinity, spectral-responsibility, teacher-conditioned expert-geometry, and first-order denoising-regret multi-align return `(pred, alignment_loss, auxiliary_loss)`; `train_with_MoS_repa.py` dispatches the third value by registered family and weights it with `teacher_affinity_coeff`, `spectral_responsibility_coeff`, `expert_geometry_coeff`, or `denoising_regret_coeff`, respectively.
- ProMoE injects routing contrastive and alignment gradients through
  `AddAuxiliaryLoss` even when `forward()` returns a tensor. In `train.py`
  keep `backward_with_auxiliary_loss` so AMP scaling and `grad_mix` apply
  to injected gradients as well as the primary loss.

REPA config scope:

- Top-level `repa_config` belongs to the training loop and controls teacher loading, such as `enc_type`, global alignment weighting such as `proj_coeff`, and registered third-loss coefficients including `denoising_regret_coeff`.
- Nested `DiT_*_config.repa_config` belongs to the model and controls projectors, `encoder_depth`, `z_dims`, `align_blocks`, `num_teacher_blocks`, router REPA knobs, dynamic/select behavior, and FDRR probe/label settings.
- Keep `enc_type` and teacher block depth consistent across both scopes for REPA and MoS-REPA configs.

Cross-alignment stability notes:

- In cross-alignment loss code, clamp cosine-similarity matrices to `[-1, 1]` after normalization and `torch.bmm`; bf16 precision can otherwise create values slightly outside the valid range and trigger loss spikes.
- For block-wise cross-alignment weight predictors (`cross_global_block` and `cross_expert_local`, including MoS counterparts), feed detached block outputs into the attention/weight module while keeping the projection path on the original tensor. This prevents competing gradient paths into the same DiT block.
- `cross_global_pre` is exempt because attention is applied before DiT blocks; `cross_proto` is exempt because weights come from MoE routing rather than a dedicated weight predictor.
- Use `TrainingMonitor` from `utils.py` for cross-alignment crash diagnosis. Wire it after `backward()` and gradient clipping, before `zero_grad()`, and pass the existing TensorBoard writer when available so `monitor/*` scalars are emitted.

Variant-specific notes:

- `anchor_apply_mode` is `routing` or `replace`; anchor variants are not step-0-identical to base ProMoE because anchors are randomly initialized, so train them fresh.
- `contrastive_proto_choice_ratio` controls proto-choice positive-set size; suffixes such as `083` and `125` map to ratios such as `0.083` and `0.125`.
- `proto_t_update_mode` supports `direct` and `residual`; script/config names remain human-readable and 1-indexed while YAML `align_blocks` remains 0-indexed.
- `noise_expert_ema` parameters are frozen and updated through EMA after optimizer steps; they should stay excluded from the optimizer.
- FDRR model-level fields are `denoising_regret_block`, `denoising_regret_probe_interval`, `denoising_regret_token_ratio`, `denoising_regret_candidate_mode`, `denoising_regret_confidence_quantile`, `denoising_regret_temperature`, `denoising_regret_warmup_steps`, `denoising_regret_ramp_steps`, `denoising_regret_label_roll`, `denoising_regret_seed`, and `denoising_regret_eps`. Teacher-free Base-FDRR places them under `DiT_B_config.denoising_regret_config`; Multi-Align FDRR keeps them under nested `DiT_B_config.repa_config`. The positive arm uses label roll `0`; the archived REPA matched control uses `1`.
- Both FDRR implementations run the inner diffusion-MSE `autograd.grad` under `suppress_auxiliary_loss_backward()` so routing-contrastive `AddAuxiliaryLoss` nodes do not enter the utility-label query; ordinary outer backward must retain the auxiliary injection. The probe-v4 `fdrr_gate_v1` checkpoint gate belongs to the archived Multi-Align FDRR experiment and requires a Base Multi-Align checkpoint step >=10K. Teacher-free Base-FDRR instead requires its Base-equivalence tests, a same-seed fresh `ProMoE_TC_B` control, and the separate Base-shape <=10% overhead/four-GPU memory gate before launch.

### Weight caching

- VAE auto-cache path: `pretrained_ckpt/vae/<hf_repo_id_with_slash_replaced>/` (unless `--vae-path` is passed).
- REPA teacher cache path: `pretrained_ckpt/encoder/<hub_name>/state_dict.pth` (unless `--repa-enc-path` is passed).
- For REPA and MoS-REPA, rank 0 performs initial teacher download/cache, then other ranks load from local cache after barrier.

Analysis notes:

- `analyses/run_compute_flops.py` resolves the YAML config from the checkpoint path, reads `gpu_ids` from that YAML, and sets `CUDA_VISIBLE_DEVICES` before spawning workers.
- The FLOPs analysis entrypoint accepts both `--ckpt` and the legacy positional checkpoint argument; hyphenated and underscore flag spellings are both supported for its sampling/reporting options.
- FLOPs instrumentation temporarily switches image-wise shared experts to `loop` and restores the previous backend afterward. It counts pooling and image-routing matrix products; activated-parameter tracking counts only selected image experts. See `analyses/run_compute_flops.md` for the counting convention.
- `analyses/run_image_expert_benchmark.py` compares image-expert backends with full DDP training steps on fixed synthetic latent batches; it records time, throughput, peak memory, and source hashes under `outputs/benchmarks/image_experts/`. GPU benchmarks require explicit user authorization and an attached tmux window, as for other long-running GPU jobs.
- FLOPs/statistics outputs are written under `outputs/<model_name>/<config_stem>/sample/step<ckpt_step>/flops_eval/`, including `flops_result.txt`, expert-frequency plots, and optional per-step reports.
- `analyses/run_mos_routing_analysis.py` infers the YAML config from `--ckpt`, does not require a teacher encoder, and writes plots plus `metadata.yaml` under `outputs/<model_name>/<config_stem>/sample/step<ckpt_step>/mos_routing/`.

Evaluation notes:

- `evaluation/run_eval.py` calls `ensure_ref_batches()` for a missing default reference and skips reference downloads with `--no-eval`.
- It accepts sampling's rounded-up output count, requires contiguous unique names `img<index>_class<label>.png` from index zero, and streams exactly the requested `--count`. A missing image, malformed index, or invalid ImageNet label is a hard error.
- Evaluation writes `<image_folder>_eval_openai.txt`. Only `--save-npz` and `--no-eval` create `<image_folder>.npz`. The evaluator caches reference statistics, features and radii by default.
- Evaluator subprocess failures are logged and propagated as nonzero exits. `run_eval.py` resolves `evaluator.py` relative to its own file, so it may be launched from the repository root or `evaluation/`.

## Earlier studies and exceptions

The following settings apply to their named experiments. Keep their original
controls and exceptions when reproducing or resuming them.

**[2026-11-02 teacher and corrector mechanisms](scripts/_run_times/2026_11_02/commands.md).**
All six B runs start fresh on four GPUs, use the standard B gate and have
no distillation delay or warmup.

1. `B_clean_route_dual_teacher`: no corrector. Real and estimated clean teachers
   supervise raw student routing with KL weights 2.5e-4 each, temperature 0.07.
   All conditional images receive a valid estimate; no reference dropout.
   Teachers run at t=0 with raw routing, batched together without gradients.
   Model `ProMoE_TC_B_clean_route_dual_teacher` has training reference inputs
   (`CORR_REFERENCE_MODELS`) but no sampling corrector (`CORR_ROUTER_MODELS`).
2. `B_clean_route_student_ratio0_align_projector`: real-clean teacher only;
   training-only MLP + Sigmoid, then the existing temperature softmax, before
   student KL (5e-4). Raw student scores still select and weight experts and
   define contrastive assignments. Projector hidden size 256; input differentiable.
3. `B_clean_route_student_ratio0_token_corrector`: real-clean teacher only;
   `d = MLP(sg(current_MoE_token), sg(raw_scores))`, hidden size 256 and zero
   output initialization. Actual routing and KL both use differentiable `s+d`.
   No estimated reference or reference dropout. Only MLP inputs are detached.
4. `B_corr_router_current_ref`: corrector only, `reference_mode: current`.
   Training uses one no-grad current-point prediction for each referenced image;
   50% reference dropout is retained. Sampling first obtains a preliminary
   CFG-fused current-point velocity, forms its clean estimate, then reruns the
   conditional prediction at the same x,t. Unconditional prediction is reused:
   two forwards per step at CFG 1.0, three at CFG 1.5. Gaps are drawn for RNG
   parity but ignored. `corr_reference_velocity: cfg` is required for this sampler.
5. `B_estimated_route_student_corr_router`: combo `teacher_input: estimated`.
   Estimate clean latents for ALL conditional images. Only the student's
   reference uses the original 50% dropout (and sigma_ref=1 when absent);
   the teacher always gets an unmasked estimate at t=0, routes uncorrected,
   and supervises s+d with KL 5e-4. Dropped-reference images still receive KL.
   FM targets, student contrastive, previous-step sampling and other settings
   remain the parent's. Reference-generation work increases, teacher count does not.
6. `B_clean_route_student_ratio0_corr_router_kl_detach_base`: combo-only
   `align_detach_base: True`, KL on `sg(s)+d`, actual routing/FM on `s+d`.
   This is symmetric to the October 31 `align_detach_correction` arm; flags
   are mutually exclusive. Only the local direct KL-to-raw-score gradient
   stops, not FM, contrastive, or all indirect gradients from later layers.

The original combo defaults remain `teacher_input: clean`,
`align_detach_base: False`; reference mode defaults to `previous`. Experiments
4-6 explicitly sample with CFG-fused reference velocity; 1-3 have no external
sampling reference. All teachers share current model weights and use no-grad
targets. The three new classes are registered in train.py and merged by sample.py.

**[2026-10-31 scale-up and ablations](scripts/_run_times/2026_10_31/commands.md).**
The ten runs use `B_clean_route_student_ratio0_corr_router_cfg_ref` as the
reference method. Keep the corresponding [roadmap](doc/roadmap/design-todo.md)
section in sync. All ten start fresh on four GPUs with CFG-fused reference
velocity for evaluation. The eight B runs use the standard B gate. The L and
XL runs use their respective backbone dimensions and the B hyperparameters
without delay or warmup. Both continue to 500K after valid 300K evaluations.

- The B delay (100K) and warmup (200K) runs use the complete combination
  with final KL weight `5e-4`. The standalone October 30 controls are separate.
- The B weight sweep changes only `clean_route_config.align_lam` to `1e-4`,
  `1e-3` or `5e-3` from step 0. Reuse the `5e-4` combination and zero-KL
  correction-router controls.
- Three B runs at fixed `5e-4` mask the entire reference embedding including
  position, mask the raw score input, or set `align_detach_correction: true`,
  respectively. Apply masks during both training and sampling. Keep the
  masked projections in the graph with zero weight gradients for DDP and
  preserve their checkpoint keys.

**Historical H/R/O/P study.** The original matrix combined heterogeneous
routed experts (H), LS-Reg load balancing (R), expert-output regularization
(O) and expert-parameter regularization (P). The October 3 redesign superseded
that matrix. Keep REPA and DINO outside the current research line. Any
future DINO work is limited to routing, load or specialization signals.
Direct DINO feature alignment remains out of scope.

**Redesigned combination study (2026-10-03, user decision).** The user reopened
the combination work with a new design that replaces the H/R/O/P matrix:
global routing-contrastive class centers are on in every combination arm, the
heterogeneous experts (`H`) are deferred to the end, and the remaining modules
are combined in pairs before stacking more, in the priority LS-Reg > expert
parameter regularization > expert output regularization. The first batch
(`scripts/_run_times/2026_10_03/`, model `ProMoE_TC_B_regcombo`) has two
four-arm groups on 2 GPUs each -- LS-Reg + parameter repulsion and LS-Reg +
output repulsion -- where each group holds one anchor with its single-module
coefficients and three arms sweeping the L2 temperature only; plus two separate
studies of the global mechanism, LS-Reg with global counts (2 GPUs, like
`lsreg_diag_idea1_s0p05`) and output repulsion with global pooling (4 GPUs, like
`expert_contra_output`). By the user's decision every run of this batch is
evaluated at 300K and 500K without a 300K stop, the 2-GPU arms are compared with
each other rather than with the 4-GPU baseline, and no multi-seed repeat is run.

As of 2026-09-14, only the `HROP` combination was actually launched. Its 300K
CFG 1.0/1.5 FIDs were `31.19`/`10.07`; it was abandoned before 500K. These
also fail the canonical Base gate (`30.86`/`9.73`). The other nine planned
combination arms were never launched and their configs, wrappers, descriptions,
and queue supervisor were deleted pending a redesigned study. Do not recreate
or schedule those arms from the historical design notes without an explicit
redesign decision.

Adaptive-depth (`scripts/adepth/`) is a separate historical exploration, not
part of the H/R/O/P factorial study. Its repeated application of the same
MLP is not evidence of meaningful additional reasoning. New adaptive-depth
variants require the user to reopen this direction explicitly. An already-running
adaptive-depth job must still reach its declared 300K evaluation boundary before the 300K FID gate is
applied; do not stop it early from an intermediate loss or checkpoint.

**Approved continuations and schedules.**

On 2026-10-26 the user explicitly selected `B_adepth_q0p3_p_only`,
`B_clean_route_student_ratio0_corr_router`, and `B_corr_router` for continuation
from their own 300K checkpoints to 500K, on four GPUs each. The two correction-router
arms are approved exploratory exceptions to the 300K dual-CFG gate. Their configs
under `configs/resume_500k/` intentionally retain the original YAML basenames and
model names, so checkpoints and 500K evaluations stay in the original output buckets.
These are same-run extensions, not fresh experiments or `_vN` reruns. The launchers
require an existing checkpoint at or beyond 300K, select the greatest saved step up
to 500K, and pin that step via `resume_checkpoint_step`; they must not start from scratch.

On 2026-10-30 the user selected three training experiments
(`B_clean_route_student_ratio0_align_delay100k`,
`B_clean_route_student_ratio0_align_warmup200k`, and `B_top3`) to train from
scratch to 300K, evaluate, resume their own weights to 500K, then evaluate again.
Both checkpoints use CFG 1.0/1.5 with 50K samples per CFG on four GPUs. These
three arms continue after a successful 300K evaluation without a FID threshold gate.
