#!/usr/bin/env bash
# Direct clean-teacher KL, no corrector. Resume the 300K run when available.
# Both CFG evaluations must be valid, but there is no 300K FID threshold.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"
source "${REPO_ROOT}/scripts/_python_env.sh"
source "${REPO_ROOT}/scripts/_eval_metric_helpers.sh"

CONFIG="configs/resume_500k/004_ProMoE_B_clean_route_student_ratio0.yaml"
LOG="${REPO_ROOT}/logs/log_B_clean_route_student_ratio0_resume_500k_train_sample_eval.log"
mkdir -p "$(dirname "$LOG")"
PYTHON="$PROMOE_TRAIN_PYTHON"
PYTHON_EVAL="$PROMOE_EVAL_PYTHON"
export PROMOE_LATENT_PATH="${PROMOE_LATENT_PATH:-/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz}"
RESUME="${PROMOE_RESUME:-1}"

fail() {
    echo "ERROR: $*" | tee -a "$LOG" >&2
    exit 1
}

[[ "$RESUME" == 0 || "$RESUME" == 1 ]] || fail "PROMOE_RESUME must be 0 or 1, got: $RESUME"

# Two copies of this launcher must not both select the same empty output.
exec {run_lock}>>"$LOG"
flock -n "$run_lock" || fail "Another clean-route 500K continuation is running"

# Select the GPU set once for training, sampling and the evaluation device.
readarray -t YAML_INFO < <("$PYTHON" - "$CONFIG" <<'PY'
import os
from pathlib import Path
import re
import sys
import yaml

path = Path(sys.argv[1])
cfg = yaml.safe_load(path.read_text())
ids = cfg["gpu_ids"]
override = os.environ.get("PROMOE_GPU_IDS_OVERRIDE", "")
if override:
    parts = [s.strip() for s in override.split(",")]
    if not all(re.fullmatch(r"[0-9]+", s) for s in parts):
        sys.exit("ERROR: PROMOE_GPU_IDS_OVERRIDE must contain integer GPU ids")
    ids = list(map(int, parts))
if len(cfg["gpu_ids"]) != 4 or len(ids) != 4 or len(set(ids)) != 4:
    sys.exit("ERROR: PROMOE_GPU_IDS_OVERRIDE and config must specify four distinct GPUs")
if cfg["step_list_for_sample"] != [300000, 500000] or cfg["num_steps"] != 500001:
    sys.exit("ERROR: expected 300K and 500K phases")
if cfg["guide_scale_list"] != [1.0, 1.5] or cfg["num_fid_samples"] != 50000:
    sys.exit("ERROR: expected CFG 1.0 and 1.5 with 50K samples each")
# Match sample.py:sampling_folder_name for the original non-corrector model.
folders = [
    f"img{cfg['image_size']}_cfg{scale}_seed{cfg['global_seed']}_"
    f"FID{cfg['num_fid_samples'] // 1000}K_bs{cfg['sample_batch_size']}_ema"
    for scale in cfg["guide_scale_list"]
]
print(cfg["model_name"])
print(path.stem)
print(",".join(map(str, ids)))
print(cfg["num_fid_samples"])
print(",".join(map(str, cfg["step_list_for_sample"])))
print(cfg["num_steps"])
print(*folders, sep="\n")
PY
)
[[ ${#YAML_INFO[@]} == 8 ]] || fail "Could not parse $CONFIG"
MODEL_NAME="${YAML_INFO[0]}"
CUSTOM_CFG_NAME="${YAML_INFO[1]}"
GPU_IDS="${YAML_INFO[2]}"
EVAL_GPU="${GPU_IDS%%,*}"
NUM_FID_SAMPLES="${YAML_INFO[3]}"
IFS=',' read -ra ALL_STEPS <<< "${YAML_INFO[4]}"
ORIG_NUM_STEPS="${YAML_INFO[5]}"
SAMPLE_FOLDERS=("${YAML_INFO[@]:6}")

# Return 0 for an absent/empty bucket, "orphan" for artifacts without a
# usable checkpoint, otherwise the latest numeric step (never file mtime).
scan_bucket() {
    "$PYTHON" - "$1" <<'PY'
from pathlib import Path
import re
import stat
import sys

root = Path(sys.argv[1])
if root.is_symlink():
    sys.exit(f"ERROR: output bucket must not be a symlink: {root}")
if not root.exists() or next(root.iterdir(), None) is None:
    print(0)
    sys.exit(0)

directory = root / "checkpoints"
if directory.is_symlink():
    sys.exit(f"ERROR: checkpoint directory must not be a symlink: {directory}")
latest = None
if directory.exists():
    for path in directory.iterdir():
        match = re.fullmatch(r"ckpt_step_([0-9]+)\.pth", path.name)
        if not match:
            continue
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            continue
        step = int(match[1])
        if step > 500000:
            sys.exit(f"ERROR: checkpoint beyond 500K: {path}")
        # Keep the actual digits for train.py's filename, preferring the
        # canonical spelling when two filenames represent the same step.
        if step and (latest is None or step > int(latest) or
                     (step == int(latest) and match[1] == str(step))):
            latest = match[1]
print(latest or "orphan")
PY
}

# Keep the target fixed across phases, including when a fallback is resumed.
TARGET_CFG_NAME="$CUSTOM_CFG_NAME"
OUTPUT_BASE="${REPO_ROOT}/outputs/${MODEL_NAME}/${CUSTOM_CFG_NAME}"
LATEST_STEP=$(scan_bucket "$OUTPUT_BASE")
if [[ "$RESUME" == 0 && "$LATEST_STEP" != 0 ]]; then
    fail "PROMOE_RESUME=0 requires an empty original output bucket: $OUTPUT_BASE"
fi
if [[ "$LATEST_STEP" == orphan ]]; then
    echo "WARNING: no usable checkpoint in nonempty $OUTPUT_BASE. Preserving it and selecting _v2." | tee -a "$LOG"
    TARGET_CFG_NAME="${CUSTOM_CFG_NAME}_v2"
    OUTPUT_BASE="${REPO_ROOT}/outputs/${MODEL_NAME}/${TARGET_CFG_NAME}"
    LATEST_STEP=$(scan_bucket "$OUTPUT_BASE")
    [[ "$LATEST_STEP" != orphan ]] || fail "Nonempty _v2 bucket has no usable checkpoint: $OUTPUT_BASE"
fi
if [[ "$LATEST_STEP" == 0 ]]; then
    echo "WARNING: FALLBACK - 未找到历史 checkpoint，自动从零训练 0 -> 300K -> 500K: $OUTPUT_BASE" | tee -a "$LOG"
fi
echo "Config: $CONFIG | Output: $OUTPUT_BASE | GPUs: $GPU_IDS | Latents: $PROMOE_LATENT_PATH" | tee -a "$LOG"

# Both entrypoints use the YAML basename as custom_cfg_name. The sampling
# config never contains the training-only resume pin or a shortened schedule.
SAMPLE_BASE="${OUTPUT_BASE}/sample"
TEMP_DIR=$(mktemp -d)
trap 'rm -rf -- "$TEMP_DIR"' EXIT
mkdir "$TEMP_DIR/train"
TEMP_CONFIG="${TEMP_DIR}/train/${TARGET_CFG_NAME}.yaml"
TEMP_SAMPLE_CONFIG="${TEMP_DIR}/${TARGET_CFG_NAME}.yaml"
render_config() {
    "$PYTHON" - "$CONFIG" "$GPU_IDS" "$1" "$2" "$LATEST_STEP" "$OUTPUT_BASE" <<'PY'
import os
from pathlib import Path
import sys
import yaml

source, gpu_ids, target, phase, latest, output = sys.argv[1:]
cfg = yaml.safe_load(Path(source).read_text())
cfg["gpu_ids"] = list(map(int, gpu_ids.split(",")))
cfg["latent_data_path"] = os.environ["PROMOE_LATENT_PATH"]
cfg["resume_checkpoint"] = True
if phase == "sample":
    # Select only the canonical EMA file for this step, not stale glob matches.
    cfg["sample_checkpoint_dir"] = str(Path(output) / "checkpoints")
else:
    cfg["num_steps"] = int(phase)
    if int(latest) > 0:
        # An integer would drop leading zeroes in a copied checkpoint name.
        cfg["resume_checkpoint_step"] = latest if latest.startswith("0") else int(latest)
Path(target).write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
}

step_already_evaluated() {
    local step=$1 folder
    for folder in "${SAMPLE_FOLDERS[@]}"; do
        promoe_eval_file_metrics_valid "$SAMPLE_BASE/step$step/$folder/images_eval_openai.txt" || return 1
    done
}

log_code_version() {
    {
        echo "[$(date '+%H:%M:%S')] Code version (phase $1):"
        echo "  git HEAD: $(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unavailable)"
        if modified="$(git --no-optional-locks -C "$REPO_ROOT" status --porcelain --untracked-files=no 2>/dev/null)"; then
            echo "  modified tracked files: $(printf '%s' "$modified" | grep -c .)"
        else
            echo "  modified tracked files: unavailable"
        fi
        sha256sum ./*.py "$CONFIG" 2>/dev/null | sed 's/^/  /'
        echo "  models/*.py: $(cat models/*.py 2>/dev/null | sha256sum | cut -c1-64)"
        echo "  repa/*.py: $(cat repa/*.py 2>/dev/null | sha256sum | cut -c1-64)"
    } >> "$LOG" 2>&1 || true
}

train_to_step() {
    local step=$1 target_num_steps=$2
    [[ -d "$PROMOE_LATENT_PATH" ]] || fail "Latent directory not found: $PROMOE_LATENT_PATH"
    render_config "$TEMP_CONFIG" "$target_num_steps"
    echo "Train to $step, num_steps=$target_num_steps, resume step=$LATEST_STEP" | tee -a "$LOG"
    CUDA_VISIBLE_DEVICES="$GPU_IDS" "$PYTHON" train.py --config "$TEMP_CONFIG" >> "$LOG" 2>&1 || {
        local status=$?
        echo "ERROR: training to $step failed (exit $status). See $LOG" >&2
        return "$status"
    }
}

sample_and_eval_step() {
    local step=$1 images folder
    local checkpoint="$OUTPUT_BASE/checkpoints/ckpt_step_${step}.pth"
    [[ ! -L "$checkpoint" && -f "$checkpoint" && -s "$checkpoint" ]] ||
        fail "Missing or invalid checkpoint for incomplete step $step evaluation: $checkpoint"
    render_config "$TEMP_SAMPLE_CONFIG" sample
    echo "Sample and evaluate step $step" | tee -a "$LOG"
    CUDA_VISIBLE_DEVICES="$GPU_IDS" "$PYTHON" sample.py \
        --config "$TEMP_SAMPLE_CONFIG" --step_list_for_sample "$step" >> "$LOG" 2>&1

    while IFS= read -r images; do
        folder=$(basename "$(dirname "$images")")
        [[ "$folder" == "${SAMPLE_FOLDERS[0]}" || "$folder" == "${SAMPLE_FOLDERS[1]}" ]] || continue
        if (( 10#$LATEST_STEP >= step )) && promoe_eval_file_metrics_valid "${images}_eval_openai.txt"; then
            continue
        fi
        echo "Evaluate $images" | tee -a "$LOG"
        (cd evaluation && CUDA_VISIBLE_DEVICES="$EVAL_GPU" \
            "$PYTHON_EVAL" run_eval.py "$images" --count "$NUM_FID_SAMPLES") >> "$LOG" 2>&1
    done < <(find "$SAMPLE_BASE/step$step" -mindepth 2 -maxdepth 2 -type d -name images | sort -V)

    step_already_evaluated "$step" || fail "Step $step requires valid FID/IS for both CFG 1.0 and 1.5"
    echo "Step $step evaluation complete" | tee -a "$LOG"
}

for i in "${!ALL_STEPS[@]}"; do
    step="${ALL_STEPS[$i]}"
    if (( i > 0 )); then
        LATEST_STEP=$(scan_bucket "$OUTPUT_BASE")
        if [[ "$LATEST_STEP" == orphan ]] || (( 10#$LATEST_STEP < ALL_STEPS[i-1] )); then
            fail "Missing previous training checkpoint in $OUTPUT_BASE"
        fi
    fi
    if (( 10#$LATEST_STEP >= step )) && step_already_evaluated "$step"; then
        echo "Step $step trained and evaluated, skipping" | tee -a "$LOG"
        continue
    fi

    log_code_version "$((i + 1))"
    if (( 10#$LATEST_STEP < step )); then
        TARGET_NUM_STEPS=$((step + 1))
        if (( i + 1 == ${#ALL_STEPS[@]} )); then
            TARGET_NUM_STEPS="$ORIG_NUM_STEPS"
        fi
        train_to_step "$step" "$TARGET_NUM_STEPS"
    fi
    sample_and_eval_step "$step"
done
echo "All done: $OUTPUT_BASE" | tee -a "$LOG"
