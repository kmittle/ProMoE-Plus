#!/usr/bin/env bash
# Date group: 2026_12_30   GPUs needed: 4
# Resume scripts/_run_times/2026_12_29_2/B_clean_route_student_ratio0_corr_router_kl_no_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma_ln3_no_input_detach_align_lam0p00002.sh.
# Checkpoints: outputs/ProMoE_TC_B_clean_route_corr_router/004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_no_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma_ln3_no_input_detach_align_lam0p00002/checkpoints/
set -euo pipefail
export PROMOE_RESUME=1
export PROMOE_PIN_RESUME_CHECKPOINT=0
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../../.." && pwd)"

# Check the original run's real output bucket and checkpoint before claiming GPUs.
# The shared B pipeline selects the phase checkpoint and rechecks the 300K dual-CFG gate.
OUTPUT_BASE="${REPO_ROOT}/outputs/ProMoE_TC_B_clean_route_corr_router/004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_no_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma_ln3_no_input_detach_align_lam0p00002"
CKPT_DIR="${OUTPUT_BASE}/checkpoints"
if [[ ! -d "$OUTPUT_BASE" || -L "$OUTPUT_BASE" || ! -d "$CKPT_DIR" || -L "$CKPT_DIR" ]]; then
    echo "ERROR: original run checkpoint directory must be a real directory: ${CKPT_DIR}" >&2
    exit 1
fi

LATEST_STEP=0
for ckpt_path in "${CKPT_DIR}"/ckpt_step_*.pth; do
    [[ -f "$ckpt_path" && -s "$ckpt_path" && ! -L "$ckpt_path" ]] || continue
    [[ "${ckpt_path##*/}" =~ ^ckpt_step_([1-9][0-9]{0,5})\.pth$ ]] || continue
    step="${BASH_REMATCH[1]}"
    if (( step <= 500000 && step > LATEST_STEP )); then
        LATEST_STEP="$step"
    fi
done
if (( LATEST_STEP == 0 )); then
    echo "ERROR: no nonempty ckpt_step_*.pth found in ${CKPT_DIR}" >&2
    exit 1
fi
echo "[$(date '+%H:%M:%S')] ${0##*/}: latest checkpoint ckpt_step_${LATEST_STEP}.pth"

source "${REPO_ROOT}/scripts/_run_times/claim_gpus.sh"
if [[ -z "${PROMOE_GPU_IDS_OVERRIDE:-}" ]]; then
    # Call it directly, never via $( ): in a subshell the EXIT trap would
    # release the claim before the trainer ever starts.
    promoe_claim_gpus 4
    export PROMOE_GPU_IDS_OVERRIDE="${PROMOE_CLAIMED_GPUS}"
fi
echo "[$(date '+%H:%M:%S')] B_clean_route_student_ratio0_corr_router_kl_no_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma_ln3_no_input_detach_align_lam0p00002_resume: using GPU(s) ${PROMOE_GPU_IDS_OVERRIDE}"
exec bash "${REPO_ROOT}/scripts/corr_router/run_B_clean_route_student_ratio0_corr_router_kl_no_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma_ln3_no_input_detach_align_lam0p00002_train_sample_eval.sh"
