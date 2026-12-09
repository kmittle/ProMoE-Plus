#!/bin/bash
#
# Template for ProMoE train + sample + eval end-to-end scripts.
#
# Pipeline (sequential, safe for XL-scale models):
#   For each checkpoint step in step_list_for_sample:
#     1. Train (or resume) up to that step, then stop.
#     2. Sample + eval using that checkpoint (GPUs fully free).
#   This avoids concurrent training + sampling, which may exceed GPU memory
#   for XL-scale models even on A100 80GB.
#
# GPUs: the YAML gpu_ids fixes the DDP world size.  The run-time wrapper
# (scripts/_run_times/new_run.sh) claims idle GPUs at launch and passes them in
# PROMOE_GPU_IDS_OVERRIDE, which replaces gpu_ids for training, sampling and
# evaluation and must name the same number of GPUs.  Run the script directly
# and it uses the YAML gpu_ids.
#
# Resume-only: continue this experiment from its own 300K checkpoint to 500K.
# A restart selects its latest saved step in [300000, 500000]. Missing checkpoints
# are fatal. Model, EMA and optimizer restore through train.py. A completed
# checkpoint is not trained again; valid evaluations are not sampled again.
#
# Prerequisites:
#   - conda envs: promoe_gemm (train/sample), fid_eval (evaluation), pinned in
#     scripts/_python_env.sh
#   - A100 80GB or equivalent
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"
source "${REPO_ROOT}/scripts/_python_env.sh"
source "${REPO_ROOT}/scripts/_eval_metric_helpers.sh"

CONFIG="configs/resume_500k/004_ProMoE_B_clean_route_student_ratio0_corr_router.yaml"
LOG="${REPO_ROOT}/logs/log_ProMoE_B_clean_route_student_ratio0_corr_router_resume_500k_train_sample_eval.log"
mkdir -p "$(dirname "$LOG")"

# Deployment default; also overwrite the temporary YAML so an older config's
# latent_data_path cannot silently override this environment setting.
export PROMOE_LATENT_PATH="${PROMOE_LATENT_PATH:-/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz}"

RESUME="${PROMOE_RESUME:-1}"
if [[ "$RESUME" != "1" ]]; then
    echo "ERROR: this continuation requires PROMOE_RESUME=1, got: ${RESUME}" >&2
    exit 1
fi

PYTHON="${PROMOE_TRAIN_PYTHON}"
PYTHON_EVAL="${PROMOE_EVAL_PYTHON}"
if ! "$PYTHON" -c 'import yaml' >/dev/null 2>&1; then
    echo "ERROR: ${PYTHON} cannot import PyYAML; install it in the promoe_gemm environment" >&2
    exit 1
fi

readarray -t YAML_INFO < <("$PYTHON" - "$CONFIG" <<'PY'
import os
import sys
import yaml

cfg_path = sys.argv[1]
with open(cfg_path, "r") as f:
    cfg = yaml.safe_load(f)

model_name = cfg.get("model_name")
if not model_name:
    raise ValueError(f"model_name not found in {cfg_path}")

num_fid_samples = int(cfg.get("num_fid_samples", 50000))
gpu_ids = cfg.get("gpu_ids", [0])
gpu_str = ','.join(map(str, gpu_ids)) if isinstance(gpu_ids, list) else "0"
eval_gpu = str(gpu_ids[0]) if isinstance(gpu_ids, list) and len(gpu_ids) > 0 else "0"
# GPUs claimed at launch replace the placeholder gpu_ids; the config and its
# output identity stay unchanged.  The count must match, because the world size
# sets the per-GPU batch and every per-rank statistic.
gpu_override = os.environ.get("PROMOE_GPU_IDS_OVERRIDE", "").strip()
if gpu_override:
    override_ids = [item.strip() for item in gpu_override.split(",")]
    if not all(item.isdigit() for item in override_ids) or len(set(override_ids)) != len(override_ids):
        raise ValueError(f"PROMOE_GPU_IDS_OVERRIDE must be distinct GPU ids like 2,3; got {gpu_override!r}")
    if not isinstance(gpu_ids, list) or len(override_ids) != len(gpu_ids):
        raise ValueError(
            f"PROMOE_GPU_IDS_OVERRIDE={gpu_override} names {len(override_ids)} GPU(s) but "
            f"{cfg_path} gpu_ids {gpu_ids} fixes the world size")
    gpu_str = ','.join(override_ids)
    eval_gpu = override_ids[0]
custom_cfg_name = os.path.splitext(os.path.basename(cfg_path))[0]
step_list = cfg.get("step_list_for_sample", [])
step_str = ','.join(map(str, step_list)) if step_list else ""
orig_num_steps = int(cfg.get("num_steps", 0))
# sample.py names each CFG directory img..._cfg<scale>_...; empty disables the resume skip.
guide_scales = cfg.get("guide_scale_list") or []
guide_str = ','.join(str(scale) for scale in guide_scales)

print(model_name)
print(custom_cfg_name)
print(num_fid_samples)
print(eval_gpu)
print(gpu_str)
print(step_str)
print(orig_num_steps)
print(guide_str)
PY
)
# The process substitution hides a Python failure from set -e; check the result.
if [[ ${#YAML_INFO[@]} -ne 8 ]]; then
    echo "ERROR: could not read ${CONFIG} (see the Python error above)" >&2
    exit 1
fi

MODEL_NAME="${YAML_INFO[0]}"
CUSTOM_CFG_NAME="${YAML_INFO[1]}"
NUM_FID_SAMPLES="${YAML_INFO[2]}"
EVAL_GPU="${YAML_INFO[3]}"
GPU_IDS="${YAML_INFO[4]}"
STEP_LIST_STR="${YAML_INFO[5]}"
ORIG_NUM_STEPS="${YAML_INFO[6]}"
GUIDE_SCALES_STR="${YAML_INFO[7]}"
SAMPLE_BASE="${REPO_ROOT}/outputs/${MODEL_NAME}/${CUSTOM_CFG_NAME}/sample"
OUTPUT_BASE="${SAMPLE_BASE%/sample}"

# ── Output bucket: a fresh run starts empty; a resume needs its own checkpoints ─
if [[ -L "$OUTPUT_BASE" ]]; then
    echo "ERROR: output bucket must be a real directory, not a symlink: $OUTPUT_BASE" >&2
    exit 1
fi
if [[ "$RESUME" == "1" ]]; then
    if ! find "${OUTPUT_BASE}/checkpoints" -maxdepth 1 -name 'ckpt_step_*.pth' -print -quit 2>/dev/null | grep -q .; then
        echo "ERROR: PROMOE_RESUME=1 but this run has no checkpoint to continue: ${OUTPUT_BASE}/checkpoints" >&2
        exit 1
    fi
elif [[ -e "$OUTPUT_BASE" ]] && find "$OUTPUT_BASE" -mindepth 1 -print -quit | grep -q .; then
    echo "ERROR: training-from-scratch output bucket is not empty: $OUTPUT_BASE" >&2
    echo "       Set PROMOE_RESUME=1 to continue this run from its own checkpoints." >&2
    exit 1
fi

# Keep the original output identity and resume by step number, not file mtime.
# A copied checkpoint may have a newer mtime than a later training checkpoint.
RESUME_CHECKPOINT_STEP=$("$PYTHON" - "$CONFIG" "${OUTPUT_BASE}/checkpoints" <<'PYRESUME'
import os
from pathlib import Path
import re
import sys
import yaml

with open(sys.argv[1]) as stream:
    cfg = yaml.safe_load(stream)
minimum = cfg['resume_checkpoint_step']
if minimum != 300000 or cfg['num_steps'] != 500001 or cfg['step_list_for_sample'] != [500000]:
    raise ValueError("this continuation requires a 300K checkpoint and a 500K target")
checkpoint_dir = Path(sys.argv[2])
steps = []
for checkpoint in checkpoint_dir.glob('ckpt_step_*.pth'):
    match = re.fullmatch(r'ckpt_step_([0-9]+)\.pth', checkpoint.name)
    if match and checkpoint.is_file() and checkpoint.stat().st_size > 0:
        step = int(match.group(1))
        if step > 500000:
            raise ValueError(f"run already has a checkpoint beyond 500K: {checkpoint}")
        if step >= minimum:
            steps.append(step)
if not steps:
    raise FileNotFoundError(
        f"expected {checkpoint_dir / 'ckpt_step_300000.pth'} "
        "or a later nonempty checkpoint up to 500K; refusing to start from scratch"
    )
# Sampling a completed 500K checkpoint does not read the training dataset.
if max(steps) < 500000 and not Path(os.environ['PROMOE_LATENT_PATH']).is_dir():
    raise FileNotFoundError(f"latent directory not found: {os.environ['PROMOE_LATENT_PATH']}")
print(max(steps))
PYRESUME
)

# ── Parse step_list ──────────────────────────────────────────────────────────
if [ -z "$STEP_LIST_STR" ]; then
    echo "ERROR: step_list_for_sample is empty or missing in ${CONFIG}" >&2
    exit 1
fi
IFS=',' read -ra ALL_STEPS <<< "$STEP_LIST_STR"
NUM_ALL_STEPS=${#ALL_STEPS[@]}

# ── Temp config: same basename as CONFIG so custom_cfg_name is preserved ─────
TEMP_DIR=$(mktemp -d)
TEMP_CONFIG="${TEMP_DIR}/$(basename "$CONFIG")"
trap 'rm -rf "$TEMP_DIR"' EXIT

# ── Helper: has every CFG of a step a valid evaluation already? ─────────────
step_already_evaluated() {
    local step=$1 scale eval_file
    local scales=()
    [[ -n "$GUIDE_SCALES_STR" ]] || return 1
    IFS=',' read -ra scales <<< "$GUIDE_SCALES_STR"
    for scale in "${scales[@]}"; do
        eval_file="$(find "${SAMPLE_BASE}/step${step}" -mindepth 2 -maxdepth 2 \
            -path "*_cfg${scale}_*/images_eval_openai.txt" -print -quit 2>/dev/null || true)"
        [[ -n "$eval_file" ]] && promoe_eval_file_metrics_valid "$eval_file" || return 1
    done
}

# ── Helper: record which code this phase runs ────────────────────────────────
# Without strict provenance nothing else records it, and a pull between two
# phases would silently change the second half of the run.  Never fatal.
log_code_version() {
    {
        echo "[$(date '+%H:%M:%S')] Code version (phase $1):"
        echo "  git HEAD: $(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unavailable)"
        if modified="$(git -C "$REPO_ROOT" status --porcelain --untracked-files=no 2>/dev/null)"; then
            echo "  modified tracked files: $(printf '%s' "$modified" | grep -c .)"
        else
            echo "  modified tracked files: unavailable"
        fi
        sha256sum ./*.py "$CONFIG" 2>/dev/null | sed 's/^/  /'
        echo "  models/*.py: $(cat models/*.py 2>/dev/null | sha256sum | cut -c1-64)"
        echo "  repa/*.py: $(cat repa/*.py 2>/dev/null | sha256sum | cut -c1-64)"
    } >> "$LOG" 2>&1 || true
}

# ── Helper: sample + eval one checkpoint step ────────────────────────────────
sample_and_eval_step() {
    local step=$1
    echo "[$(date '+%H:%M:%S')] Sample+eval step ${step} started" | tee -a "$LOG"

    CUDA_VISIBLE_DEVICES="${GPU_IDS}" "$PYTHON" sample.py \
        --config "${CONFIG}" --step_list_for_sample "${step}" \
        >> "$LOG" 2>&1

    if [ -d "$SAMPLE_BASE" ]; then
        while IFS= read -r IMG_DIR; do
            echo "[$(date '+%H:%M:%S')] Evaluating: ${IMG_DIR}" | tee -a "$LOG"
            (cd evaluation && CUDA_VISIBLE_DEVICES="${EVAL_GPU}" \
                "$PYTHON_EVAL" run_eval.py "$IMG_DIR" --count "${NUM_FID_SAMPLES}") \
                >> "$LOG" 2>&1
        done < <(find "$SAMPLE_BASE" -mindepth 3 -maxdepth 3 -path "*/step${step}/*" -type d -name images | sort -V)
    fi

    echo "[$(date '+%H:%M:%S')] Sample+eval step ${step} done" | tee -a "$LOG"
}

# ══════════════════════════════════════════════════════════════════════════════
# Sequential pipeline: train → stop → sample + eval → resume → ...
# ══════════════════════════════════════════════════════════════════════════════
if [[ "$RESUME" == "1" ]]; then
    echo "============================================================" | tee -a "$LOG"
    echo "Resuming sequential pipeline: ${MODEL_NAME}" | tee -a "$LOG"
else
    echo "============================================================" | tee "$LOG"
    echo "Sequential pipeline: ${MODEL_NAME}" | tee -a "$LOG"
fi
echo "Config: ${CONFIG}" | tee -a "$LOG"
echo "Latents: ${PROMOE_LATENT_PATH}" | tee -a "$LOG"
echo "GPUs: ${GPU_IDS} (eval: ${EVAL_GPU})" | tee -a "$LOG"
echo "Steps: ${STEP_LIST_STR}" | tee -a "$LOG"
echo "Resume checkpoint: ${OUTPUT_BASE}/checkpoints/ckpt_step_${RESUME_CHECKPOINT_STEP}.pth" | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"

for i in "${!ALL_STEPS[@]}"; do
    step="${ALL_STEPS[$i]}"
    phase=$((i + 1))

    # For intermediate steps: num_steps = step + 1 (train through step, save, exit).
    # For the final step: use original num_steps from config.
    if [ "$phase" -lt "$NUM_ALL_STEPS" ]; then
        TARGET_NUM_STEPS=$((step + 1))
    else
        TARGET_NUM_STEPS="$ORIG_NUM_STEPS"
    fi

    # Under PROMOE_RESUME=1 a phase whose checkpoint is already saved goes
    # straight to sample + eval.  Training it again would redo that step and,
    # with trainers that resume at the saved step, overwrite the checkpoint
    # that is being sampled.
    if [[ "$RESUME" == "1" && -f "${OUTPUT_BASE}/checkpoints/ckpt_step_${step}.pth" ]]; then
        if step_already_evaluated "$step"; then
            echo "Phase ${phase}/${NUM_ALL_STEPS}: step ${step} is trained and evaluated; skipping" | tee -a "$LOG"
        else
            echo "Phase ${phase}/${NUM_ALL_STEPS}: checkpoint for step ${step} exists; skipping training" | tee -a "$LOG"
            log_code_version "$phase"
            sample_and_eval_step "$step"
        fi
        continue
    fi
    log_code_version "$phase"

    # Keep the original config basename/output identity, extend the stop boundary,
    # and pin the checkpoint selected above. train.py restores model, EMA and
    # optimizer state; GPU IDs and the latent root reflect this server.
    "$PYTHON" - "$CONFIG" "$TARGET_NUM_STEPS" "$TEMP_CONFIG" "$GPU_IDS" "$RESUME_CHECKPOINT_STEP" <<'PY'
import os, sys, yaml
with open(sys.argv[1]) as f:
    cfg = yaml.safe_load(f)
cfg['num_steps'] = int(sys.argv[2])
cfg['resume_checkpoint'] = True
cfg['resume_checkpoint_step'] = int(sys.argv[5])
cfg['gpu_ids'] = [int(item) for item in sys.argv[4].split(',')]
cfg['latent_data_path'] = os.environ['PROMOE_LATENT_PATH']
with open(sys.argv[3], 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
PY

    # ── Train ─────────────────────────────────────────────────────────────────
    echo "============================================================" | tee -a "$LOG"
    echo "Phase ${phase}/${NUM_ALL_STEPS}: Train to step ${step} (num_steps=${TARGET_NUM_STEPS})" | tee -a "$LOG"
    echo "============================================================" | tee -a "$LOG"

    set +e
    CUDA_VISIBLE_DEVICES="${GPU_IDS}" "$PYTHON" train.py \
        --config "${TEMP_CONFIG}" \
        >> "$LOG" 2>&1
    TRAIN_RC=$?
    set -e

    if [ $TRAIN_RC -ne 0 ]; then
        echo "Training FAILED at phase ${phase} (exit code $TRAIN_RC)" | tee -a "$LOG"
        exit $TRAIN_RC
    fi
    echo "Phase ${phase} training completed successfully" | tee -a "$LOG"

    # ── Sample + eval ─────────────────────────────────────────────────────────
    echo "============================================================" | tee -a "$LOG"
    echo "Phase ${phase}/${NUM_ALL_STEPS}: Sample+eval step ${step}" | tee -a "$LOG"
    echo "============================================================" | tee -a "$LOG"
    sample_and_eval_step "$step"
done

echo "============================================================" | tee -a "$LOG"
echo "All done." | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"
