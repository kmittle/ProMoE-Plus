#!/usr/bin/env bash
# Date group: 2026_12_24   GPUs needed: 4
# Resume scripts/_run_times/2026_12_19/L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma.sh in its existing _v2 output directory.
set -euo pipefail
export PROMOE_RESUME=1
export PROMOE_PIN_RESUME_CHECKPOINT=0
export CFG1_300K_FID_GATE_LIMIT="14.29"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../../.." && pwd)"

# Check the original run before claiming GPUs. The pipeline selects the step per phase.
CKPT_DIR="${REPO_ROOT}/outputs/ProMoE_TC_L_clean_route_corr_router/004_ProMoE_L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma_v2/checkpoints"
LATEST_STEP=0
for ckpt_path in "${CKPT_DIR}"/ckpt_step_*.pth; do
    [[ -f "$ckpt_path" && -s "$ckpt_path" && ! -L "$ckpt_path" ]] || continue
    [[ "${ckpt_path##*/}" =~ ^ckpt_step_([1-9][0-9]{0,5})\.pth$ ]] || continue
    step="${BASH_REMATCH[1]}"
    if (( step >= 300000 && step <= 500000 && step > LATEST_STEP )); then
        LATEST_STEP="$step"
    fi
done
if (( LATEST_STEP == 0 )); then
    echo "ERROR: no nonempty ckpt_step_*.pth at or after 300K found in ${CKPT_DIR}" >&2
    exit 1
fi
echo "${0##*/}: latest checkpoint ckpt_step_${LATEST_STEP}.pth"

source "${REPO_ROOT}/scripts/_run_times/claim_gpus.sh"
if [[ -z "${PROMOE_GPU_IDS_OVERRIDE:-}" ]]; then
    promoe_claim_gpus 4
    export PROMOE_GPU_IDS_OVERRIDE="${PROMOE_CLAIMED_GPUS}"
fi
echo "${0##*/}: using GPU(s) ${PROMOE_GPU_IDS_OVERRIDE}"

# Training and sampling derive the output directory from the YAML basename.
CONFIG="${REPO_ROOT}/configs/004_ProMoE_L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma_v2.yaml"
LOG="${REPO_ROOT}/logs/log_L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma_v2_train_sample_eval.log"
export CONFIG LOG REPO_ROOT
if [[ -f "$CONFIG" && ! -L "$CONFIG" ]]; then
    exec bash "${REPO_ROOT}/scripts/corr_router/_L_corr_router_train_sample_eval.sh"
fi

# Keep the temporary YAML and GPU claim until the pipeline has exited.
V2_TMP_DIR=""
CHILD_PID=""
cleanup_resume() {
    local status="$1" signal="${2:-}"
    trap - EXIT
    trap '' TERM INT
    if [[ -n "$signal" && -n "$CHILD_PID" ]]; then
        kill -s "$signal" -- "-$CHILD_PID" 2>/dev/null || true
        wait "$CHILD_PID" || true
    fi
    if [[ -n "$V2_TMP_DIR" ]]; then
        rm -rf -- "$V2_TMP_DIR" || status=1
    fi
    if [[ -n "${PROMOE_CLAIMED_GPUS:-}" ]]; then
        promoe_gpu_release
    fi
    exit "$status"
}
trap 'cleanup_resume "$?"' EXIT
trap 'cleanup_resume 143 TERM' TERM
trap 'cleanup_resume 130 INT' INT

V2_TMP_DIR="$(mktemp -d)"
CONFIG="${V2_TMP_DIR}/${CONFIG##*/}"
cp -- "${REPO_ROOT}/configs/004_ProMoE_L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma.yaml" "$CONFIG"

# A separate process group lets a signal to this wrapper reach all workers.
set -m
bash "${REPO_ROOT}/scripts/corr_router/_L_corr_router_train_sample_eval.sh" &
CHILD_PID=$!
set +m
wait "$CHILD_PID"
