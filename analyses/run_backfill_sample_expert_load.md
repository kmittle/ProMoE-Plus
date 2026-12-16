# Backfill Sampling Expert Load (`run_backfill_sample_expert_load.py`)

`analyses/run_backfill_sample_expert_load.py` backfills per-step, per-block, per-expert conditional routing activation counts (`expert_load_stats.npz` and `expert_load_summary.json`) for checkpoints that finished sampling before `sample_expert_load.py` was added.

## Behavior

- Reuses `sample.denoise_latents`, `sample.sampling_folder_name`, `models.moe_grouped_gemm.grouped_moe_nograd_weight_cache`, and `sample_expert_load.SampleExpertLoad` on a single GPU (`world_size = 1`, no DDP/NCCL setup).
- Skips VAE loading, VAE decoding, and PNG writing; never modifies `images/` or `images_eval_openai.txt`.
- Writes `expert_load_stats.npz` and `expert_load_summary.json` into the experiment's canonical `outputs/<model_name>/<bucket>/sample/step<step>/<sampling_folder_name>/` folder.
- Idempotent and safe:
  - Missing checkpoints are logged and skipped cleanly (exit code `0`).
  - Existing valid complete stats with `recorded_images >= target_samples` are skipped (never downgrades a full 50K `sample.py` file).
  - Existing valid partial stats from a larger sampling run (`total_samples > target_samples`) are preserved unless `--force` is passed.
  - Supports `--custom-cfg-name stem_v2,stem` candidate resolution for re-bucketed server runs (e.g., `2026_12_09` `_v2`/`_v3` buckets).

## Usage

Single model on one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python analyses/run_backfill_sample_expert_load.py \
  --config configs/004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr.yaml \
  --num-samples 4096
```

Four-GPU December (`2026-12-*`, 32 models) batch queue (1 GPU per model, L-scale first):

```bash
# Preview the full 32-model queue without claiming GPUs:
bash scripts/run_backfill_dec_expert_load_4gpu.sh --dry-run

# Run on 4 automatically claimed idle GPUs (default 4096 images = 1.05M tokens/step/block):
bash scripts/run_backfill_dec_expert_load_4gpu.sh

# Or pick 4 GPUs manually / override sample count (e.g. 50000 for full 50K parity):
PROMOE_GPU_IDS_OVERRIDE=0,1,2,3 PROMOE_BACKFILL_NUM_SAMPLES=4096 \
  bash scripts/run_backfill_dec_expert_load_4gpu.sh
```
