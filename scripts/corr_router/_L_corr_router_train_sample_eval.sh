#!/usr/bin/env bash
# Shared template pipeline for L/XL-scale clean_route + corr_router training arms.
# Always evaluates 300K (CFG 1.0/1.5, 50K each); missing/invalid metrics fail.
# When CFG1_300K_FID_GATE_LIMIT is set (e.g. 14.29 for ProMoE-L 300K CFG 1.0),
# continuation past 300K requires CFG 1.0 FID strictly below that limit while
# keeping CFG 1.5 ungated (strong L/XL models saturate at CFG 1.5). Legacy
# callers leave CFG1_300K_FID_GATE_LIMIT unset to keep no 300K FID stop.
# The caller supplies CONFIG, LOG, and REPO_ROOT.
set -euo pipefail
ACTION="${_PROMOE_PIPELINE_ACTION:-}"
if [[ -n "$ACTION" ]]; then
    exec 3>&1 1>&2
fi
cd "$REPO_ROOT"
source "${REPO_ROOT}/scripts/_python_env.sh"
source "${REPO_ROOT}/scripts/_eval_metric_helpers.sh"

# Internal requests must never re-enter the launcher, claim GPUs or truncate logs.
if [[ -z "$ACTION" ]]; then
    if [[ "${PROMOE_TWO_NODE_MODE:-0}" == 1 || "${PROMOE_NNODES:-1}" == 2 ]]; then
        PROMOE_PIPELINE_SCRIPT="$(realpath "${BASH_SOURCE[0]}")"
        export PROMOE_PIPELINE_SCRIPT
        export CONFIG LOG REPO_ROOT CFG1_300K_FID_GATE_LIMIT PROMOE_WRAPPER_PATH
        exec "$PROMOE_TRAIN_PYTHON" "$REPO_ROOT/scripts/_run_times/two_node.py" "$@"
    fi
    unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE
    unset MASTER_ADDR MASTER_PORT NODE_RANK TORCHELASTIC_USE_AGENT_STORE
    export PROMOE_LAUNCHER=spawn PROMOE_NNODES=1
    mkdir -p "$(dirname "$LOG")"
fi

# Deployment default; also overwrite the temporary YAML so an older config's
# latent_data_path cannot silently override this environment setting.
export PROMOE_LATENT_PATH="${PROMOE_LATENT_PATH:-/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz}"

RESUME="${PROMOE_RESUME:-0}"
PIN_RESUME="${PROMOE_PIN_RESUME_CHECKPOINT:-0}"
CFG1_300K_FID_GATE_LIMIT="${CFG1_300K_FID_GATE_LIMIT:-}"
if [[ "$RESUME" != "0" && "$RESUME" != "1" ]]; then
    echo "ERROR: PROMOE_RESUME must be 0 or 1, got: ${RESUME}" >&2
    exit 1
fi
if [[ "$PIN_RESUME" != "0" && "$PIN_RESUME" != "1" ]]; then
    echo "ERROR: PROMOE_PIN_RESUME_CHECKPOINT must be 0 or 1, got: ${PIN_RESUME}" >&2
    exit 1
fi
if [[ -n "$CFG1_300K_FID_GATE_LIMIT" ]]; then
    if ! promoe_metric_is_finite_nonnegative "$CFG1_300K_FID_GATE_LIMIT" \
        || ! awk -v limit="$CFG1_300K_FID_GATE_LIMIT" 'BEGIN { exit !(limit + 0 > 0) }'; then
        echo "ERROR: CFG1_300K_FID_GATE_LIMIT must be a positive finite number, got: ${CFG1_300K_FID_GATE_LIMIT}" >&2
        exit 1
    fi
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
    items = [item.strip() for item in gpu_override.split(",")]
    if not all(item.isdigit() for item in items):
        raise ValueError(f"PROMOE_GPU_IDS_OVERRIDE must contain integer GPU ids; got {gpu_override!r}")
    override_ids = [int(item) for item in items]
    if len(set(override_ids)) != len(override_ids):
        raise ValueError(f"PROMOE_GPU_IDS_OVERRIDE must be distinct GPU ids like 2,3; got {gpu_override!r}")
    if not isinstance(gpu_ids, list) or len(override_ids) * int(os.environ["PROMOE_NNODES"]) != len(gpu_ids):
        raise ValueError(
            f"PROMOE_GPU_IDS_OVERRIDE={gpu_override} names {len(override_ids)} GPU(s) but "
            f"{cfg_path} gpu_ids {gpu_ids} fixes the world size")
    gpu_str = ','.join(map(str, override_ids))
    eval_gpu = str(override_ids[0])
custom_cfg_name = os.path.splitext(os.path.basename(cfg_path))[0]
step_list = cfg.get("step_list_for_sample", [])
step_str = ','.join(map(str, step_list)) if step_list else ""
orig_num_steps = int(cfg.get("num_steps", 0))
# Match sample.py's sampling_folder_name. Small-sample diagnostic reports
# must not stand in for the scheduled 50K evaluations.
guide_scales = cfg.get("guide_scale_list") or []
if cfg.get("corr_reference_velocity") != "cfg" or cfg.get("corr_reference_separate_output", False):
    raise ValueError("L/XL-scale corr_router training arms require CFG-fused references in the training output bucket")
sample_folders = ','.join(
    f"img{cfg['image_size']}_cfg{scale}_seed{cfg['global_seed']}_"
    f"FID{int(num_fid_samples / 1000)}K_bs{cfg['sample_batch_size']}_ema_corr_ref_cfg"
    for scale in guide_scales
)

print(model_name)
print(custom_cfg_name)
print(num_fid_samples)
print(eval_gpu)
print(gpu_str)
print(step_str)
print(orig_num_steps)
print(sample_folders)
print(len(gpu_ids))
PY
)
# The process substitution hides a Python failure from set -e; check the result.
if [[ ${#YAML_INFO[@]} -ne 9 ]]; then
    echo "ERROR: could not read ${CONFIG} (see the Python error above)" >&2
    exit 1
fi

MODEL_NAME="${YAML_INFO[0]}"
CUSTOM_CFG_NAME="${YAML_INFO[1]}"
NUM_FID_SAMPLES="${YAML_INFO[2]}"
EVAL_GPU="${YAML_INFO[3]}"
if [[ "$ACTION" == evaluate && "${PROMOE_NNODES:-1}" == 2 ]]; then
    EVAL_GPU="${PROMOE_EVAL_GPU:-$EVAL_GPU}"
fi
GPU_IDS="${YAML_INFO[4]}"
STEP_LIST_STR="${YAML_INFO[5]}"
ORIG_NUM_STEPS="${YAML_INFO[6]}"
SAMPLE_FOLDERS_STR="${YAML_INFO[7]}"
SAMPLE_BASE="${REPO_ROOT}/outputs/${MODEL_NAME}/${CUSTOM_CFG_NAME}/sample"
OUTPUT_BASE="${SAMPLE_BASE%/sample}"

YAML_GPU_COUNT="${YAML_INFO[8]}"
# ── Parse step_list ──────────────────────────────────────────────────────────
if [ -z "$STEP_LIST_STR" ]; then
    echo "ERROR: step_list_for_sample is empty or missing in ${CONFIG}" >&2
    exit 1
fi
IFS=',' read -ra ALL_STEPS <<< "$STEP_LIST_STR"
NUM_ALL_STEPS=${#ALL_STEPS[@]}

preflight_output_bucket() {
    if [[ -L "$OUTPUT_BASE" || ( -e "$OUTPUT_BASE" && ! -d "$OUTPUT_BASE" ) ]]; then
        echo "ERROR: output bucket must be a real directory: $OUTPUT_BASE" >&2
        exit 1
    fi
    if [[ "$RESUME" == "1" ]]; then
        if ! find "${OUTPUT_BASE}/checkpoints" -maxdepth 1 -type f -size +0c -name 'ckpt_step_*.pth' -print -quit 2>/dev/null | grep -q .; then
            echo "ERROR: PROMOE_RESUME=1 but this run has no nonempty checkpoint to continue: ${OUTPUT_BASE}/checkpoints" >&2
            exit 1
        fi
    elif [[ -e "$OUTPUT_BASE" ]] && find "$OUTPUT_BASE" -mindepth 1 -print -quit | grep -q .; then
        echo "ERROR: training-from-scratch output bucket is not empty: $OUTPUT_BASE" >&2
        echo "       Set PROMOE_RESUME=1 to continue this run from its own checkpoints." >&2
        exit 1
    fi
    RESUMING_AFTER_300K=0
    if [[ "$RESUME" == 1 ]] && (( NUM_ALL_STEPS > 1 )) && {
        [[ "$PIN_RESUME" == 1 ]] ||
            "$PYTHON" scripts/_resume_checkpoint_step.py "${OUTPUT_BASE}/checkpoints" 300001 "$ORIG_NUM_STEPS" >/dev/null 2>&1
    }; then
        RESUMING_AFTER_300K=1
    fi
}

# ── Helper: has every CFG of a step a valid evaluation already? ─────────────
step_already_evaluated() {
    local step=$1 folder
    local folders=()
    [[ -n "$SAMPLE_FOLDERS_STR" ]] || return 1
    IFS=',' read -ra folders <<< "$SAMPLE_FOLDERS_STR"
    for folder in "${folders[@]}"; do
        promoe_eval_file_metrics_valid "${SAMPLE_BASE}/step${step}/${folder}/images_eval_openai.txt" || return 1
    done
}

# The controller already appends action stderr to the node log. Only the
# standalone shell needs to mirror its console messages to that same file.
pipeline_log() {
    if [[ -n "$ACTION" ]]; then
        printf '%s\n' "$1" >&2
    else
        printf '%s\n' "$1" | tee -a "$LOG"
    fi
}

# Recheck measured 300K results before any post-300K phase, including on resume.
# When CFG1_300K_FID_GATE_LIMIT is set, a valid result that fails the gate stops
# normally (exit 0); missing/malformed metrics fail with exit 2.
check_300k_cfg1_gate_or_stop() {
    local gate_output gate_status=0
    if ! step_already_evaluated 300000; then
        pipeline_log "ERROR: missing or invalid configured 300K evaluations under ${SAMPLE_BASE}/step300000" >&2
        return 2
    fi
    if [[ -z "$CFG1_300K_FID_GATE_LIMIT" ]]; then
        return 0
    fi
    gate_output="$(promoe_300k_cfg1_fid_gate "$SAMPLE_BASE" "$CFG1_300K_FID_GATE_LIMIT" 2>&1)" || gate_status=$?
    pipeline_log "$gate_output"
    return "$gate_status"
}

# ── Helper: record which code this phase runs ────────────────────────────────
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
        echo "  node: ${NODE_RANK:-0}/${PROMOE_NNODES}, local GPUs: $GPU_IDS"
    } >> "$LOG" 2>&1 || true
}

# Keep gate status separate from errors selecting a checkpoint.
plan_phase_step() {
    local minimum_step
    action=train_sample_eval
    gate_status=0
    resume_step=""
    TARGET_NUM_STEPS="$ORIG_NUM_STEPS"
    if (( phase < NUM_ALL_STEPS )); then
        TARGET_NUM_STEPS=$((step + 1))
    fi
    if [[ "$RESUMING_AFTER_300K" == 1 && "$step" == 300000 ]]; then
        action=skip
        return 0
    fi
    if (( step > 300000 )); then
        check_300k_cfg1_gate_or_stop || gate_status=$?
        case "$gate_status" in
            0) ;;
            1) action=stop_gate; return 0 ;;
            *) action=error; return 0 ;;
        esac
    fi
    if [[ "$RESUME" == 1 && -f "$OUTPUT_BASE/checkpoints/ckpt_step_${step}.pth" ]]; then
        if step_already_evaluated "$step"; then
            action=skip
        else
            action=sample_eval
        fi
        return 0
    fi
    if (( step > 300000 )) || [[ "$RESUME" == 1 ]]; then
        minimum_step=1
        if (( step > 300000 )); then
            minimum_step=300000
        fi
        resume_step="$("$PYTHON" scripts/_resume_checkpoint_step.py "${OUTPUT_BASE}/checkpoints" "$minimum_step" "$step")"
        pipeline_log "Resuming phase ${step} from checkpoint step ${resume_step}"
    fi
}

render_config() {
    "$PYTHON" - "$CONFIG" "$TARGET_NUM_STEPS" "$TEMP_CONFIG" "$GPU_IDS" "$resume_step" <<'PY'
import os, sys, yaml
with open(sys.argv[1]) as f:
    cfg = yaml.safe_load(f)
cfg['num_steps'] = int(sys.argv[2])
cfg['resume_checkpoint'] = True
if int(os.environ["PROMOE_NNODES"]) == 1:
    cfg['gpu_ids'] = [int(item) for item in sys.argv[4].split(',')]
cfg['latent_data_path'] = os.environ['PROMOE_LATENT_PATH']
if sys.argv[5]:
    cfg['resume_checkpoint_step'] = int(sys.argv[5])
with open(sys.argv[3], 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
PY
}

# Bash defers traps during a foreground command. For leased single-host XL,
# wait on a separate process group so loss of the lease can stop all workers.
lease_pid=""
active_pid=""
pgid_has_live_procs() {
    local pgid=$1 path stat state rest
    kill -0 -- "-$pgid" 2>/dev/null || return 1
    [[ -r /proc/self/stat ]] || return 0
    for path in "/proc/$pgid/stat" /proc/[0-9]*/stat; do
        # A process may disappear between globbing and opening its stat file.
        # comm may itself contain newlines. EOF is expected with a NUL delimiter.
        stat=""
        IFS= read -r -d '' stat 2>/dev/null < "$path" || [[ -n "$stat" ]] || continue
        # Strip through the final ')' since a task name may contain spaces or ')'.
        stat=${stat##*) }
        state=${stat%% *}
        rest=${stat#* }  # skip state
        rest=${rest#* }  # skip parent PID
        if [[ "${rest%% *}" == "$pgid" && "$state" != Z && "$state" != X ]]; then
            return 0
        fi
    done
    return 1
}

wait_task_group() {
    local pgid=$1 grace=$2 now frac start="" elapsed use_uptime=1 start_seconds=$SECONDS
    # Bound elapsed time, including /proc scans on busy hosts.
    while true; do
        if (( use_uptime )) && read -r now _ 2>/dev/null < /proc/uptime \
                && [[ "$now" =~ ^([0-9]+)(\.([0-9]+))?$ ]]; then
            frac="${BASH_REMATCH[3]:-}00"
            now=$((10#${BASH_REMATCH[1]} * 100 + 10#${frac:0:2}))
            if [[ -z "$start" ]]; then start=$now; fi
            elapsed=$((now - start))
        else
            # Keep the fallback clock relative to the start of this same wait.
            use_uptime=0
            elapsed=$(((SECONDS - start_seconds) * 100))
        fi
        pgid_has_live_procs "$pgid" || return 0
        if (( elapsed >= grace * 100 )); then return 1; fi
        sleep 0.05
    done
}

report_task() {
    local status=0
    # The coprocess can die between kill -0 and the write. Keep the shell
    # alive long enough for its EXIT trap to stop any outstanding workers.
    trap '' PIPE
    printf 'TASK %s\n' "$1" >&"$lease_fd" || status=$?
    trap - PIPE
    return "$status"
}

run_task() {
    if [[ -z "$lease_pid" ]]; then
        "$@"
        return
    fi
    if ! kill -0 "$lease_pid" 2>/dev/null; then
        echo "ERROR: NAS lease process exited before task startup" >&2
        return 1
    fi
    local status=0
    set -m
    "$@" &
    active_pid=$!
    set +m
    report_task "$active_pid" || return 1
    # A killed coprocess cannot signal this shell. Keep active_pid set on
    # loss so the EXIT handler terminates and reaps the whole task group.
    while kill -0 "$active_pid" 2>/dev/null; do
        if ! kill -0 "$lease_pid" 2>/dev/null; then
            echo "ERROR: NAS lease process exited during task" >&2
            kill -TERM -- "-$active_pid" 2>/dev/null || true
            return 1
        fi
        sleep 0.2
    done
    wait "$active_pid" || status=$?
    # Python's resource_tracker normally exits just after its parent.
    if ! wait_task_group "$active_pid" 3; then
        echo "ERROR: task exited with workers still alive" >&2
        return 1
    fi
    active_pid=""
    if ! kill -0 "$lease_pid" 2>/dev/null; then
        echo "ERROR: NAS lease process exited before task completion" >&2
        return 1
    fi
    report_task 0 || return 1
    return "$status"
}

evaluate_folder() (
    cd evaluation && CUDA_VISIBLE_DEVICES="${EVAL_GPU}" \
        "$PYTHON_EVAL" run_eval.py "$1" --count "${NUM_FID_SAMPLES}"
)

evaluate() {
    local step=$1 sample_folder
    if [ -d "$SAMPLE_BASE" ]; then
        while IFS= read -r IMG_DIR; do
            sample_folder="${IMG_DIR%/images}"
            [[ ",${SAMPLE_FOLDERS_STR}," == *",${sample_folder##*/},"* ]] || continue
            pipeline_log "[$(date '+%H:%M:%S')] Evaluating: ${IMG_DIR}"
            run_task evaluate_folder "$IMG_DIR" >> "$LOG" 2>&1
        done < <(find "$SAMPLE_BASE" -mindepth 3 -maxdepth 3 -path "*/step${step}/*" -type d -name images | sort -V)
    fi

    step_already_evaluated "$step" || {
        pipeline_log "ERROR: step ${step} has missing or invalid FID/IS; every requested CFG must finish before continuing" >&2
        return 1
    }

    pipeline_log "[$(date '+%H:%M:%S')] Sample+eval step ${step} done"
}

json_result() {
    "$PYTHON" -c 'import json,sys
args = iter(sys.argv[1:])
print(json.dumps(dict(zip(args, args))))' "$@" >&3
}

# The controller owns the lock, log files and temporary directory across actions.
if [[ -n "$ACTION" ]]; then
    case "$ACTION" in
        metadata)
            json_result yaml_gpu_count "$YAML_GPU_COUNT" config_sha256 "$(sha256sum < "$CONFIG" | cut -d" " -f1)" \
                output_base "$OUTPUT_BASE" sample_base "$SAMPLE_BASE" sample_folders "$SAMPLE_FOLDERS_STR" \
                num_fid_samples "$NUM_FID_SAMPLES" steps "$STEP_LIST_STR" resume "$RESUME" pin_resume "$PIN_RESUME" \
                gate "$CFG1_300K_FID_GATE_LIMIT" git_head "$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unavailable)" ;;
        preflight)
            preflight_output_bucket
            json_result resuming_after_300k "$RESUMING_AFTER_300K" ;;
        plan)
            step=$1 phase=$2 RESUMING_AFTER_300K=$3
            plan_phase_step
            json_result action "$action" step "$step" target_num_steps "$TARGET_NUM_STEPS" \
                resume_step "$resume_step" gate_status "$gate_status" ;;
        render_config)
            TEMP_CONFIG=$1 TARGET_NUM_STEPS=$2 resume_step=$3
            render_config
            json_result temp_config "$TEMP_CONFIG" temp_config_sha256 "$(sha256sum < "$TEMP_CONFIG" | cut -d" " -f1)" ;;
        evaluate) evaluate "$1"; json_result status ok ;;
        log_version) log_code_version "$1"; json_result status ok ;;
        *) echo "ERROR: unknown internal pipeline action $ACTION" >&2; exit 2 ;;
    esac
    exit 0
fi

# Single-host XL holds the same output lock as the two-node controller.
# The coprocess receives an explicit RELEASE after the last writer exits.
if [[ "$YAML_GPU_COUNT" == 8 ]]; then
    lock_key="$(printf %s "$(realpath -m "$OUTPUT_BASE")" | sha256sum | cut -d" " -f1)"
    lock_file="$REPO_ROOT/scripts/_run_times/.experiment_locks/$lock_key.lock"
    mkdir -p "$(dirname "$lock_file")"
    exec {experiment_lock_fd}>>"$lock_file"
    flock -n "$experiment_lock_fd" || { echo "ERROR: output bucket already locked" >&2; exit 1; }
fi
cleanup_single() {
    local status=$? i lease_status=0
    if [[ -n "$lease_pid" ]]; then
        trap '' TERM INT PIPE
        if [[ -n "$active_pid" ]]; then
            if pgid_has_live_procs "$active_pid"; then
                kill -TERM -- "-$active_pid" 2>/dev/null || true
                if ! wait_task_group "$active_pid" 3; then
                    kill -KILL -- "-$active_pid" 2>/dev/null || true
                    wait_task_group "$active_pid" 1 || status=1
                fi
            fi
            if ! pgid_has_live_procs "$active_pid"; then
                wait "$active_pid" 2>/dev/null || true
            fi
        fi
        if [[ -n "${lease_fd:-}" ]]; then
            if [[ -z "$active_pid" ]] || ! pgid_has_live_procs "$active_pid"; then
                printf 'RELEASE\n' 2>/dev/null >&"$lease_fd" || true
            fi
            exec {lease_fd}>&- || true
        fi
        for ((i=0; i<30; i++)); do
            kill -0 "$lease_pid" 2>/dev/null || break
            sleep 0.05
        done
        if (( i == 30 )); then kill -TERM "$lease_pid" 2>/dev/null || true; fi
        wait "$lease_pid" || lease_status=$?
        if (( status == 0 && lease_status != 0 )); then status=$lease_status; fi
    fi
    if [[ -n "$TEMP_DIR" ]]; then rm -rf -- "$TEMP_DIR" || status=1; fi
    exit "$status"
}
TEMP_DIR=""
trap cleanup_single EXIT
if [[ "$YAML_GPU_COUNT" == 8 ]]; then
    trap 'exit 143' TERM
    trap 'exit 130' INT
    coproc LEASE { exec "$PYTHON" "$REPO_ROOT/scripts/_run_times/nas_lease.py" "$lock_file" "$$"; }
    lease_pid=${LEASE_PID:-}
    lease_read_fd=${LEASE[0]:-}
    lease_fd=${LEASE[1]:-}
    [[ -n "$lease_pid" && -n "$lease_read_fd" && -n "$lease_fd" ]] || exit 1
    read -r lease_ready <&"$lease_read_fd" || exit 1
    [[ "$lease_ready" == READY ]] || exit 1
fi
preflight_output_bucket
TEMP_DIR=$(mktemp -d)
TEMP_CONFIG="${TEMP_DIR}/$(basename "$CONFIG")"
GATE_DESC="no 300K FID stop"
if [[ -n "$CFG1_300K_FID_GATE_LIMIT" ]]; then
    GATE_DESC="300K CFG 1.0 FID < ${CFG1_300K_FID_GATE_LIMIT}"
fi
if [[ "$RESUME" == "1" ]]; then
    echo "============================================================" | tee -a "$LOG"
    echo "Resuming sequential pipeline (L/XL-scale, ${GATE_DESC}): ${MODEL_NAME}" | tee -a "$LOG"
else
    echo "============================================================" | tee "$LOG"
    echo "Sequential pipeline (L/XL-scale, ${GATE_DESC}): ${MODEL_NAME}" | tee -a "$LOG"
fi
echo "Config: ${CONFIG}" | tee -a "$LOG"
echo "Latents: ${PROMOE_LATENT_PATH}" | tee -a "$LOG"
echo "GPUs: ${GPU_IDS} (eval: ${EVAL_GPU})" | tee -a "$LOG"
echo "Steps: ${STEP_LIST_STR}" | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"

for i in "${!ALL_STEPS[@]}"; do
    step="${ALL_STEPS[$i]}"
    phase=$((i + 1))
    plan_phase_step
    case "$action" in
        stop_gate) exit 0 ;;
        error) exit 2 ;;
        skip) echo "Skipping phase $phase ($step)" | tee -a "$LOG"; continue ;;
    esac
    log_code_version "$phase"
    if [[ "$action" == train_sample_eval ]]; then
        render_config
        # ── Train ─────────────────────────────────────────────────────────────────
        echo "============================================================" | tee -a "$LOG"
        echo "Phase ${phase}/${NUM_ALL_STEPS}: Train to step ${step} (num_steps=${TARGET_NUM_STEPS})" | tee -a "$LOG"
        echo "============================================================" | tee -a "$LOG"

        set +e
        CUDA_VISIBLE_DEVICES="${GPU_IDS}" run_task "$PYTHON" train.py \
            --config "${TEMP_CONFIG}" \
            >> "$LOG" 2>&1
        TRAIN_RC=$?
        set -e

        if [ $TRAIN_RC -ne 0 ]; then
            echo "Training FAILED at phase ${phase} (exit code $TRAIN_RC)" | tee -a "$LOG"
            exit $TRAIN_RC
        fi
        echo "Phase ${phase} training completed successfully" | tee -a "$LOG"
    fi
    echo "Sample+eval step $step started" | tee -a "$LOG"
    CUDA_VISIBLE_DEVICES="${GPU_IDS}" run_task "$PYTHON" sample.py \
        --config "${CONFIG}" --step_list_for_sample "${step}" \
        >> "$LOG" 2>&1
    evaluate "$step"
done

echo "============================================================" | tee -a "$LOG"
echo "All done." | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"
