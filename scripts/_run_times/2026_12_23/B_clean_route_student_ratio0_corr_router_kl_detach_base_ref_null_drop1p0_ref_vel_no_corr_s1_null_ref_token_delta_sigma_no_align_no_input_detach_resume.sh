#!/usr/bin/env bash
# Date group: 2026_12_23   GPUs needed: 4
# Resume scripts/_run_times/2026_12_22/B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma_no_align_no_input_detach.sh.
set -euo pipefail
export PROMOE_RESUME=1
export PROMOE_PIN_RESUME_CHECKPOINT=0
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../../.." && pwd)"

# Check this run before claiming GPUs. The shared pipeline rechecks the 300K FID gate and selects the eligible step per phase.
CKPT_DIR="${REPO_ROOT}/outputs/ProMoE_TC_B_clean_route_corr_router/004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma_no_align_no_input_detach/checkpoints"
LATEST_STEP=0
for ckpt_path in "${CKPT_DIR}"/ckpt_step_*.pth; do
    [[ -f "${ckpt_path}" && -s "${ckpt_path}" && ! -L "${ckpt_path}" ]] || continue
    [[ "${ckpt_path##*/}" =~ ^ckpt_step_([1-9][0-9]*)\.pth$ ]] || continue
    ckpt_step="${BASH_REMATCH[1]}"
    if (( 10#${ckpt_step} > LATEST_STEP )); then
        LATEST_STEP="${ckpt_step}"
    fi
done
if (( LATEST_STEP == 0 )); then
    echo "ERROR: no nonempty ckpt_step_*.pth found in ${CKPT_DIR}" >&2
    exit 1
fi
echo "${0##*/}: latest checkpoint ckpt_step_${LATEST_STEP}.pth"

source "${REPO_ROOT}/scripts/_run_times/claim_gpus.sh"
if [[ -z "${PROMOE_GPU_IDS_OVERRIDE:-}" ]]; then
    promoe_claim_gpus 4
    export PROMOE_GPU_IDS_OVERRIDE="${PROMOE_CLAIMED_GPUS}"
fi
echo "${0##*/}: using GPU(s) ${PROMOE_GPU_IDS_OVERRIDE}"
exec bash "${REPO_ROOT}/scripts/corr_router/run_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma_no_align_no_input_detach_train_sample_eval.sh"
