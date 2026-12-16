#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_backfill_dec_expert_load_4gpu.sh
#
# Backfill per-step, per-block, per-expert conditional routing activation stats
# (`expert_load_stats.npz` + `expert_load_summary.json`) for all 32 December
# 2026 experiments (`2026_12_03` through `2026_12_13`) across 4 GPUs:
#   - 1 GPU per model (no DDP overhead, no VAE decode, no PNG writing)
#   - 4 parallel worker loops sharing a flock-synchronized dynamic queue
#   - L-scale models queued first (LPT order) to minimize 4-GPU tail imbalance
#   - Idempotent: skips missing checkpoints and skips already-complete stats
#   - Safe: never modifies `images/` or `images_eval_openai.txt`
#
# Usage:
#   bash scripts/run_backfill_dec_expert_load_4gpu.sh --dry-run
#   bash scripts/run_backfill_dec_expert_load_4gpu.sh
#   PROMOE_GPU_IDS_OVERRIDE=0,1,2,3 bash scripts/run_backfill_dec_expert_load_4gpu.sh
#   PROMOE_BACKFILL_NUM_SAMPLES=50000 bash scripts/run_backfill_dec_expert_load_4gpu.sh
#
# Environment overrides:
#   PROMOE_GPU_IDS_OVERRIDE        Comma-separated GPU IDs (default: auto-claim 4 idle GPUs)
#   PROMOE_BACKFILL_NUM_GPUS       Number of GPUs to auto-claim when override is unset [4]
#   PROMOE_BACKFILL_NUM_SAMPLES    Samples per (step, CFG), rounded up to batch multiple [4096]
#   PROMOE_BACKFILL_BATCH_SIZE     Optional batch-size override [YAML sample_batch_size]
#   PROMOE_BACKFILL_STEPS          Optional comma-separated steps override [YAML step_list_for_sample]
#   PROMOE_BACKFILL_GUIDE_SCALES   Optional comma-separated CFGs override [YAML guide_scale_list]
#   PROMOE_BACKFILL_FORCE          Set 1 to recompute already-complete stats [0]
#   PROMOE_BACKFILL_MANIFEST_FILE  Optional custom pipe-delimited manifest file
#   PROMOE_BACKFILL_RUN_DIR        Optional run log dir (must live under repo outputs/)
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            grep '^#' "$0" | sed 's/^#\{1,\} \{0,1\}//'
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            echo "Usage: bash scripts/run_backfill_dec_expert_load_4gpu.sh [--dry-run]" >&2
            exit 2
            ;;
    esac
done

NUM_GPUS="${PROMOE_BACKFILL_NUM_GPUS:-4}"
NUM_SAMPLES="${PROMOE_BACKFILL_NUM_SAMPLES:-4096}"
BATCH_SIZE="${PROMOE_BACKFILL_BATCH_SIZE:-}"
STEPS_OVERRIDE="${PROMOE_BACKFILL_STEPS:-}"
GUIDE_SCALES_OVERRIDE="${PROMOE_BACKFILL_GUIDE_SCALES:-}"
FORCE_BACKFILL="${PROMOE_BACKFILL_FORCE:-0}"
BACKFILL_DEVICE="${PROMOE_BACKFILL_DEVICE:-cuda:0}"
ENTRYPOINT="${PROMOE_BACKFILL_ENTRYPOINT_OVERRIDE:-${REPO_ROOT}/analyses/run_backfill_sample_expert_load.py}"

if ! [[ "${NUM_GPUS}" =~ ^[0-9]+$ ]] || [[ "${NUM_GPUS}" -lt 1 ]]; then
    echo "ERROR: PROMOE_BACKFILL_NUM_GPUS must be a positive integer, got: ${NUM_GPUS}" >&2
    exit 2
fi
if ! [[ "${NUM_SAMPLES}" =~ ^[0-9]+$ ]] || [[ "${NUM_SAMPLES}" -lt 1 ]]; then
    echo "ERROR: PROMOE_BACKFILL_NUM_SAMPLES must be a positive integer, got: ${NUM_SAMPLES}" >&2
    exit 2
fi
if [[ -n "${BATCH_SIZE}" ]] && { ! [[ "${BATCH_SIZE}" =~ ^[0-9]+$ ]] || [[ "${BATCH_SIZE}" -lt 1 ]]; }; then
    echo "ERROR: PROMOE_BACKFILL_BATCH_SIZE must be a positive integer, got: ${BATCH_SIZE}" >&2
    exit 2
fi
if [[ "${FORCE_BACKFILL}" != "0" && "${FORCE_BACKFILL}" != "1" ]]; then
    echo "ERROR: PROMOE_BACKFILL_FORCE must be 0 or 1, got: ${FORCE_BACKFILL}" >&2
    exit 2
fi
if [[ ! -f "${ENTRYPOINT}" ]]; then
    echo "ERROR: backfill entrypoint not found: ${ENTRYPOINT}" >&2
    exit 2
fi

# Default manifest of all 32 December 2026 experiments (`2026_12_03` .. `2026_12_13`).
# Format: date|label|config_relpath|bucket_candidates_csv (empty = YAML stem)
# Ordered L-scale first (7 models) then newest B-scale first (25 models) for
# balanced 4-GPU makespan. The 6 `2026_12_09` runs check their server `_v2`/`_v3`
# bucket first and fall back to the un-suffixed stem if needed.
DEFAULT_MANIFEST=(
    # --- L-scale models (7) ---
    "2026_12_09|L_baseline_v2|configs/004_ProMoE_L_baseline.yaml|004_ProMoE_L_baseline_v2,004_ProMoE_L_baseline"
    "2026_12_13|L_clean_drop1p0_ref_vel_no_corr|configs/004_ProMoE_L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr.yaml|"
    "2026_12_13|L_estimated_drop1p0_ref_vel_no_corr|configs/004_ProMoE_L_estimated_route_student_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr.yaml|"
    "2026_12_09|L_clean_drop0p25_v2|configs/004_ProMoE_L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p25.yaml|004_ProMoE_L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p25_v2,004_ProMoE_L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p25"
    "2026_12_09|L_clean_drop0p75_v2|configs/004_ProMoE_L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p75.yaml|004_ProMoE_L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p75_v2,004_ProMoE_L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p75"
    "2026_12_09|L_estimated_drop0p25_v2|configs/004_ProMoE_L_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25.yaml|004_ProMoE_L_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_v2,004_ProMoE_L_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25"
    "2026_12_09|L_estimated_drop0p75_v2|configs/004_ProMoE_L_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p75.yaml|004_ProMoE_L_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p75_v2,004_ProMoE_L_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p75"
    # --- 2026_12_13 B-scale models (8) ---
    "2026_12_13|B_clean_drop1p0_ref_vel_no_corr|configs/004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr.yaml|"
    "2026_12_13|B_estimated_drop1p0_ref_vel_no_corr|configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr.yaml|"
    "2026_12_13|B_estimated_null_drop1p0_ref_vel_no_corr|configs/004_ProMoE_B_estimated_null_route_student_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr.yaml|"
    "2026_12_13|B_clean_drop0p0_ref_vel_no_corr|configs/004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p0_ref_vel_no_corr.yaml|"
    "2026_12_13|B_estimated_drop0p0_ref_vel_no_corr|configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p0_ref_vel_no_corr.yaml|"
    "2026_12_13|B_clean_drop1p0_ref_vel_no_corr_s1_null|configs/004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null.yaml|"
    "2026_12_13|B_estimated_null_drop1p0_ref_vel_no_corr_s1_null|configs/004_ProMoE_B_estimated_null_route_student_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null.yaml|"
    "2026_12_13|B_estimated_drop1p0_ref_vel_no_corr_s1_null|configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null.yaml|"
    # --- 2026_12_11 B-scale model (1) ---
    "2026_12_11|B_estimated_drop0p25_ref_vel_no_corr_log_gap|configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr_log_gap.yaml|"
    # --- 2026_12_09 B-scale model (1) ---
    "2026_12_09|B_clean_drop1p0_v3|configs/004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0.yaml|004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_v3,004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0"
    # --- 2026_12_06 B-scale models (6) ---
    "2026_12_06|B_estimated_drop0p25_ref_vel_no_corr|configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr.yaml|"
    "2026_12_06|B_estimated_drop0p25_log_gap|configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_log_gap.yaml|"
    "2026_12_06|B_estimated_drop0p25_kl_block_mean|configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_kl_block_mean.yaml|"
    "2026_12_06|B_estimated_drop0p25_base_gate|configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_base_gate.yaml|"
    "2026_12_06|B_estimated_drop0p25_delta_tanh1_zm|configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_delta_tanh1_zm.yaml|"
    "2026_12_06|B_estimated_drop0p25_delta_tanh2_zm|configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_delta_tanh2_zm.yaml|"
    # --- 2026_12_03 B-scale models (9) ---
    "2026_12_03|B_clean_drop0p75|configs/004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p75.yaml|"
    "2026_12_03|B_clean_drop0p5|configs/004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p5.yaml|"
    "2026_12_03|B_clean_drop0p25|configs/004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p25.yaml|"
    "2026_12_03|B_clean_drop0p1|configs/004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p1.yaml|"
    "2026_12_03|B_estimated_drop0p5|configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p5.yaml|"
    "2026_12_03|B_estimated_drop0p35|configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p35.yaml|"
    "2026_12_03|B_estimated_drop0p25_skip_step0_500k|configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_skip_step0_500k.yaml|"
    "2026_12_03|B_clean_drop0p35|configs/004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p35.yaml|"
    "2026_12_03|B_estimated_drop0p75|configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p75.yaml|"
)

JOBS=()
if [[ -n "${PROMOE_BACKFILL_MANIFEST_FILE:-}" ]]; then
    if [[ ! -f "${PROMOE_BACKFILL_MANIFEST_FILE}" ]]; then
        echo "ERROR: manifest file not found: ${PROMOE_BACKFILL_MANIFEST_FILE}" >&2
        exit 2
    fi
    while IFS= read -r line || [[ -n "${line}" ]]; do
        line="${line%$'\r'}"
        [[ -z "${line//[[:space:]]/}" || "${line}" =~ ^[[:space:]]*# ]] && continue
        JOBS+=("${line}")
    done < "${PROMOE_BACKFILL_MANIFEST_FILE}"
else
    JOBS=("${DEFAULT_MANIFEST[@]}")
fi

TOTAL_JOBS="${#JOBS[@]}"
if [[ "${TOTAL_JOBS}" -eq 0 ]]; then
    echo "ERROR: backfill job manifest is empty." >&2
    exit 2
fi

# Validate every manifest entry before claiming GPUs.
for (( idx = 0; idx < TOTAL_JOBS; idx++ )); do
    IFS='|' read -r job_date job_label job_cfg job_buckets <<< "${JOBS[${idx}]}"
    if [[ -z "${job_date}" || -z "${job_label}" || -z "${job_cfg}" ]]; then
        echo "ERROR: malformed manifest entry #$((idx + 1)): ${JOBS[${idx}]}" >&2
        exit 2
    fi
    if [[ "${job_cfg}" != /* ]]; then
        job_cfg_abs="${REPO_ROOT}/${job_cfg}"
    else
        job_cfg_abs="${job_cfg}"
    fi
    if [[ ! -f "${job_cfg_abs}" ]]; then
        echo "ERROR: config not found for manifest entry #$((idx + 1)) (${job_label}): ${job_cfg}" >&2
        exit 2
    fi
done

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "=== Dry-Run: December Expert-Load Backfill Queue (${TOTAL_JOBS} models) ==="
    echo "GPUs requested  : ${PROMOE_GPU_IDS_OVERRIDE:-auto-claim ${NUM_GPUS} idle GPU(s)}"
    echo "num_samples     : ${NUM_SAMPLES}"
    echo "batch_size      : ${BATCH_SIZE:-<YAML sample_batch_size>}"
    echo "steps           : ${STEPS_OVERRIDE:-<YAML step_list_for_sample>}"
    echo "guide_scales    : ${GUIDE_SCALES_OVERRIDE:-<YAML guide_scale_list>}"
    echo "force           : ${FORCE_BACKFILL}"
    echo "entrypoint      : ${ENTRYPOINT}"
    echo ""
    for (( idx = 0; idx < TOTAL_JOBS; idx++ )); do
        IFS='|' read -r job_date job_label job_cfg job_buckets <<< "${JOBS[${idx}]}"
        bucket_desc="${job_buckets:-<YAML stem>}"
        printf "  %2d. [%s] %-48s cfg=%s  buckets=%s\n" \
            "$((idx + 1))" "${job_date}" "${job_label}" "${job_cfg}" "${bucket_desc}"
    done
    exit 0
fi

# Validate outputs/ and RUN_DIR strictly BEFORE touching GPUs or creating any directory.
validate_run_dir() {
    local run_dir_raw="$1"
    local outputs_dir="${REPO_ROOT}/outputs"
    if [[ -L "${outputs_dir}" || ( -e "${outputs_dir}" && ! -d "${outputs_dir}" ) ]]; then
        echo "ERROR: ${outputs_dir} must be a real directory, not a symlink" >&2
        return 2
    fi
    local run_dir_abs="${run_dir_raw}"
    if [[ "${run_dir_abs}" != /* ]]; then
        run_dir_abs="${REPO_ROOT}/${run_dir_abs}"
    fi
    # Reject path traversal, slash-only, or newline-containing paths; require strict nesting under outputs/.
    local outputs_prefix="${outputs_dir}/"
    local outputs_real_prefix
    outputs_real_prefix="$(realpath -m "${outputs_dir}")/"
    local rel=""
    if [[ "${run_dir_abs}" == "${outputs_prefix}"* ]]; then
        rel="${run_dir_abs#"${outputs_prefix}"}"
    elif [[ "${run_dir_abs}" == "${outputs_real_prefix}"* ]]; then
        rel="${run_dir_abs#"${outputs_real_prefix}"}"
        run_dir_abs="${outputs_dir}/${rel}"
    else
        echo "ERROR: RUN_DIR must live inside ${outputs_dir}/, got: ${run_dir_raw}" >&2
        return 2
    fi
    if [[ -z "${rel//\//}" || "${rel}" == *$'\n'* || "/${rel}/" == *"/../"* || "/${rel}/" == *"/./"* ]]; then
        echo "ERROR: invalid RUN_DIR path: ${run_dir_raw}" >&2
        return 2
    fi
    # Reject any existing symlink at any component below outputs/ (including jobs/ and state files).
    local cursor="${outputs_dir}"
    local -a rel_segs=()
    local seg
    IFS='/' read -r -a rel_segs <<< "${rel}"
    for seg in "${rel_segs[@]}" "jobs"; do
        [[ -z "${seg}" ]] && continue
        cursor="${cursor}/${seg}"
        if [[ -L "${cursor}" ]]; then
            echo "ERROR: symlink component under outputs/ is not allowed: ${cursor}" >&2
            return 2
        fi
        if [[ -e "${cursor}" && ! -d "${cursor}" ]]; then
            echo "ERROR: expected directory under outputs/: ${cursor}" >&2
            return 2
        fi
    done
    local state_file
    for state_file in queue.idx queue.lock summary.tsv summary.lock; do
        if [[ -L "${run_dir_abs}/${state_file}" ]]; then
            echo "ERROR: symlink state file is not allowed: ${run_dir_abs}/${state_file}" >&2
            return 2
        fi
    done

    RUN_DIR="${run_dir_abs}"
}

RUN_TAG="dec2026_$(date '+%Y%m%d_%H%M%S')_$$"
RUN_DIR_REQ="${PROMOE_BACKFILL_RUN_DIR:-${REPO_ROOT}/outputs/_backfill_sample_expert_load/${RUN_TAG}}"
validate_run_dir "${RUN_DIR_REQ}"

# Resolve Python interpreter (pinned experiment-server env unless explicitly overridden).
if [[ -n "${PROMOE_BACKFILL_PYTHON_OVERRIDE:-}" ]]; then
    PYTHON_BIN="${PROMOE_BACKFILL_PYTHON_OVERRIDE}"
    if [[ ! -x "${PYTHON_BIN}" ]]; then
        echo "ERROR: PROMOE_BACKFILL_PYTHON_OVERRIDE is not executable: ${PYTHON_BIN}" >&2
        exit 2
    fi
else
    source "${REPO_ROOT}/scripts/_python_env.sh"
    PYTHON_BIN="${PROMOE_TRAIN_PYTHON}"
fi

# Claim GPUs (1 GPU per worker) unless explicitly supplied via PROMOE_GPU_IDS_OVERRIDE.
source "${REPO_ROOT}/scripts/_run_times/claim_gpus.sh"
CLAIMED_AUTO=0
if [[ -z "${PROMOE_GPU_IDS_OVERRIDE:-}" ]]; then
    promoe_claim_gpus "${NUM_GPUS}"
    GPU_LIST_RAW="${PROMOE_CLAIMED_GPUS}"
    CLAIMED_AUTO=1
else
    GPU_LIST_RAW="${PROMOE_GPU_IDS_OVERRIDE}"
fi

GPU_IDS=()
declare -A SEEN_GPUS=()
IFS=',' read -r -a RAW_GPU_ARR <<< "${GPU_LIST_RAW}"
for raw_gpu in "${RAW_GPU_ARR[@]}"; do
    gpu_trimmed="${raw_gpu//[[:space:]]/}"
    [[ -z "${gpu_trimmed}" ]] && continue
    if ! [[ "${gpu_trimmed}" =~ ^[0-9]+$ ]]; then
        echo "ERROR: invalid GPU id '${gpu_trimmed}' in '${GPU_LIST_RAW}'" >&2
        exit 2
    fi
    if [[ -n "${SEEN_GPUS[${gpu_trimmed}]:-}" ]]; then
        echo "ERROR: duplicate GPU id '${gpu_trimmed}' in '${GPU_LIST_RAW}'" >&2
        exit 2
    fi
    SEEN_GPUS["${gpu_trimmed}"]=1
    GPU_IDS+=("${gpu_trimmed}")
done
if [[ "${#GPU_IDS[@]}" -eq 0 ]]; then
    echo "ERROR: no GPU IDs resolved from '${GPU_LIST_RAW}'" >&2
    exit 2
fi

# Create RUN_DIR only after all interpreter and GPU pre-flight checks succeed.
mkdir -p "${REPO_ROOT}/outputs"
mkdir -p "${RUN_DIR}/jobs"

QUEUE_IDX_FILE="${RUN_DIR}/queue.idx"
QUEUE_LOCK_FILE="${RUN_DIR}/queue.lock"
SUMMARY_FILE="${RUN_DIR}/summary.tsv"
SUMMARY_LOCK_FILE="${RUN_DIR}/summary.lock"
echo "0" > "${QUEUE_IDX_FILE}"
printf "job_num\tgpu\tdate\tlabel\tstatus\telapsed_sec\tlog_path\n" > "${SUMMARY_FILE}"

PARENT_BASHPID="${BASHPID}"
WORKER_PIDS=()

cleanup_on_exit() {
    # Guard against accidental invocation from any forked subshell.
    if [[ "${BASHPID}" != "${PARENT_BASHPID}" ]]; then
        return 0
    fi
    if [[ "${CLAIMED_AUTO}" -eq 1 ]]; then
        promoe_gpu_release
    fi
}

cleanup_on_signal() {
    local sig="$1"
    echo "[$(date '+%H:%M:%S')] Received SIG${sig}; terminating worker subshells..." >&2
    local pid
    for pid in "${WORKER_PIDS[@]}" $(jobs -p 2>/dev/null || true); do
        [[ -n "${pid}" ]] && kill -TERM "${pid}" 2>/dev/null || true
    done
    for pid in "${WORKER_PIDS[@]}" $(jobs -p 2>/dev/null || true); do
        [[ -n "${pid}" ]] && wait "${pid}" 2>/dev/null || true
    done
    case "${sig}" in
        HUP)  exit 129 ;;
        INT)  exit 130 ;;
        TERM) exit 143 ;;
        *)    exit 1 ;;
    esac
}

trap cleanup_on_exit EXIT
trap 'cleanup_on_signal HUP' HUP
trap 'cleanup_on_signal INT' INT
trap 'cleanup_on_signal TERM' TERM

pop_next_job() {
    local out_var="$1"
    local result=""
    local rc=0
    result="$(
        exec 9>>"${QUEUE_LOCK_FILE}" || exit 1
        flock -x 9 || exit 1
        cur="$(cat "${QUEUE_IDX_FILE}")" || exit 1
        if ! [[ "${cur}" =~ ^[0-9]+$ ]]; then
            echo "ERROR: corrupted queue index in ${QUEUE_IDX_FILE}: ${cur}" >&2
            exit 1
        fi
        if [[ "${cur}" -lt "${TOTAL_JOBS}" ]]; then
            echo $(( cur + 1 )) > "${QUEUE_IDX_FILE}" || exit 1
            echo "${cur}"
        else
            echo "DONE"
        fi
    )" || rc=$?
    if [[ "${rc}" -ne 0 || -z "${result}" ]]; then
        echo "ERROR: failed to pop next job from ${QUEUE_IDX_FILE} (rc=${rc})" >&2
        return 1
    fi
    printf -v "${out_var}" '%s' "${result}"
    return 0
}

append_summary() {
    local line="$1"
    (
        exec 9>>"${SUMMARY_LOCK_FILE}" || exit 1
        flock -x 9 || exit 1
        printf '%s\n' "${line}" >> "${SUMMARY_FILE}" || exit 1
    )
}

run_gpu_worker() {
    local gpu_id="$1"
    # Never inherit parent EXIT trap (would call promoe_gpu_release with parent $$).
    trap - EXIT
    local active_child=""
    worker_cleanup() {
        local pid
        for pid in ${active_child:+"${active_child}"} $(jobs -p 2>/dev/null || true); do
            [[ -n "${pid}" ]] && kill -TERM "${pid}" 2>/dev/null || true
        done
        for pid in ${active_child:+"${active_child}"} $(jobs -p 2>/dev/null || true); do
            [[ -n "${pid}" ]] && wait "${pid}" 2>/dev/null || true
        done
        exit 143
    }
    trap worker_cleanup HUP INT TERM

    local worker_failures=0
    while true; do
        local job_idx=""
        local pop_rc=0
        pop_next_job job_idx || pop_rc=$?
        if [[ "${pop_rc}" -ne 0 ]]; then
            worker_failures=$(( worker_failures + 1 ))
            break
        fi
        [[ "${job_idx}" == "DONE" ]] && break

        local job_num=$(( job_idx + 1 ))
        local job_date job_label job_cfg job_buckets
        IFS='|' read -r job_date job_label job_cfg job_buckets <<< "${JOBS[${job_idx}]}"

        local safe_label="${job_label//[^A-Za-z0-9_.-]/_}"
        local job_log="${RUN_DIR}/jobs/$(printf '%02d' "${job_num}")_${safe_label}.log"
        if [[ -L "${job_log}" ]]; then
            echo "[$(date '+%H:%M:%S')] [GPU ${gpu_id}] FAIL  (${job_num}/${TOTAL_JOBS}) symlink log path rejected: ${job_log}" >&2
            worker_failures=$(( worker_failures + 1 ))
            append_summary "$(printf '%d\t%s\t%s\t%s\t%s\t%d\t%s' \
                "${job_num}" "${gpu_id}" "${job_date}" "${job_label}" "FAIL(symlink)" "0" "${job_log}")"
            continue
        fi

        local cmd=(
            "${PYTHON_BIN}" "${ENTRYPOINT}"
            --config "${job_cfg}"
            --num-samples "${NUM_SAMPLES}"
            --device "${BACKFILL_DEVICE}"
        )
        if [[ -n "${job_buckets}" ]]; then
            cmd+=(--custom-cfg-name "${job_buckets}")
        fi
        if [[ -n "${BATCH_SIZE}" ]]; then
            cmd+=(--batch-size "${BATCH_SIZE}")
        fi
        if [[ -n "${STEPS_OVERRIDE}" ]]; then
            cmd+=(--steps "${STEPS_OVERRIDE}")
        fi
        if [[ -n "${GUIDE_SCALES_OVERRIDE}" ]]; then
            cmd+=(--guide-scales "${GUIDE_SCALES_OVERRIDE}")
        fi
        if [[ "${FORCE_BACKFILL}" -eq 1 ]]; then
            cmd+=(--force)
        fi

        echo "[$(date '+%H:%M:%S')] [GPU ${gpu_id}] START (${job_num}/${TOTAL_JOBS}) [${job_date}] ${job_label}"
        local t0
        t0="$(date +%s)"

        CUDA_VISIBLE_DEVICES="${gpu_id}" \
        OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" \
        MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" \
        PYTHONUNBUFFERED=1 \
            "${cmd[@]}" > "${job_log}" 2>&1 &
        active_child="$!"
        local rc=0
        wait "${active_child}" || rc=$?
        active_child=""

        local t1 elapsed status
        t1="$(date +%s)"
        elapsed=$(( t1 - t0 ))
        if [[ "${rc}" -eq 0 ]]; then
            status="OK"
            echo "[$(date '+%H:%M:%S')] [GPU ${gpu_id}] DONE  (${job_num}/${TOTAL_JOBS}) ${job_label} (${elapsed}s)"
        else
            status="FAIL(rc=${rc})"
            worker_failures=$(( worker_failures + 1 ))
            echo "[$(date '+%H:%M:%S')] [GPU ${gpu_id}] FAIL  (${job_num}/${TOTAL_JOBS}) ${job_label} rc=${rc} (${elapsed}s) log=${job_log}" >&2
        fi
        append_summary "$(printf '%d\t%s\t%s\t%s\t%s\t%d\t%s' \
            "${job_num}" "${gpu_id}" "${job_date}" "${job_label}" "${status}" "${elapsed}" "${job_log}")"
    done

    echo "[$(date '+%H:%M:%S')] [GPU ${gpu_id}] Worker drained queue (failures=${worker_failures})"
    if [[ "${worker_failures}" -gt 0 ]]; then
        return 1
    fi
    return 0
}

echo "============================================================================"
echo "[$(date '+%H:%M:%S')] December Expert-Load Backfill Queue"
echo "  GPUs (${#GPU_IDS[@]})   : ${GPU_IDS[*]} (1 GPU per model)"
echo "  Total jobs : ${TOTAL_JOBS}"
echo "  num_samples: ${NUM_SAMPLES}"
echo "  batch_size : ${BATCH_SIZE:-<YAML sample_batch_size>}"
echo "  steps      : ${STEPS_OVERRIDE:-<YAML step_list_for_sample>}"
echo "  guide_scale: ${GUIDE_SCALES_OVERRIDE:-<YAML guide_scale_list>}"
echo "  force      : ${FORCE_BACKFILL}"
echo "  python     : ${PYTHON_BIN}"
echo "  run_dir    : ${RUN_DIR}"
echo "============================================================================"

BATCH_T0="$(date +%s)"
for gpu_id in "${GPU_IDS[@]}"; do
    run_gpu_worker "${gpu_id}" &
    WORKER_PIDS+=("$!")
done

ANY_WORKER_FAILED=0
for pid in "${WORKER_PIDS[@]}"; do
    if ! wait "${pid}"; then
        ANY_WORKER_FAILED=1
    fi
done

BATCH_ELAPSED=$(( $(date +%s) - BATCH_T0 ))
OK_COUNT="$(awk -F'\t' 'NR>1 && $5=="OK" {c++} END {print c+0}' "${SUMMARY_FILE}")"
FAIL_COUNT="$(awk -F'\t' 'NR>1 && $5!="OK" {c++} END {print c+0}' "${SUMMARY_FILE}")"
RECORDED_COUNT=$(( OK_COUNT + FAIL_COUNT ))

echo "============================================================================"
echo "[$(date '+%H:%M:%S')] Backfill queue finished in ${BATCH_ELAPSED}s: OK=${OK_COUNT} FAIL=${FAIL_COUNT} RECORDED=${RECORDED_COUNT}/${TOTAL_JOBS}"
echo "  Summary TSV: ${SUMMARY_FILE}"
if [[ "${FAIL_COUNT}" -gt 0 || "${ANY_WORKER_FAILED}" -ne 0 || "${RECORDED_COUNT}" -ne "${TOTAL_JOBS}" ]]; then
    if [[ "${RECORDED_COUNT}" -ne "${TOTAL_JOBS}" ]]; then
        echo "  ERROR: recorded job count (${RECORDED_COUNT}) != expected total (${TOTAL_JOBS})" >&2
    fi
    if [[ "${FAIL_COUNT}" -gt 0 ]]; then
        echo "  Failed jobs:" >&2
        awk -F'\t' 'NR>1 && $5!="OK" {printf "    #%s [GPU %s] %s (%s) -> %s\n", $1, $2, $4, $5, $7}' "${SUMMARY_FILE}" >&2
    fi
    exit 1
fi
echo "============================================================================"
exit 0
