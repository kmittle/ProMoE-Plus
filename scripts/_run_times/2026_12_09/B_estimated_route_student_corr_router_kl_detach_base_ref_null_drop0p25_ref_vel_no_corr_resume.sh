#!/usr/bin/env bash
# Resume the same run as scripts/_run_times/2026_12_06/B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr.sh with the A800 acceleration stack.
# Checkpoints: outputs/ProMoE_TC_B_clean_route_corr_router/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr/checkpoints/
# Date group: 2026_12_09   GPUs needed: 4
# Claims 4 idle GPU(s) in id order and hands them to the semantic script,
# so this runs unchanged on a 4-GPU or an 8-GPU machine.  A GPU counts as idle
# when its used memory is under PROMOE_GPU_IDLE_MAX_MIB (100 by default, which
# ignores the few MiB of driver residue an unused card reports) and no live
# claim holds it.  Set PROMOE_GPU_IDS_OVERRIDE yourself to pick GPUs by hand.
set -euo pipefail
export PROMOE_RESUME=1
export PROMOE_PIN_RESUME_CHECKPOINT=0
# SM80 A800 auto-selects unpadded BF16 Triton grouped GEMM (SM90+ selects CUTLASS).
export PROMOE_MOE_GROUPED_GEMM="${PROMOE_MOE_GROUPED_GEMM:-1}"
export PROMOE_MOE_GROUPED_GEMM_BACKEND="${PROMOE_MOE_GROUPED_GEMM_BACKEND:-auto}"
export PROMOE_LATENT_RAM_CACHE="${PROMOE_LATENT_RAM_CACHE:-1}"
export PROMOE_HW_MONITOR="${PROMOE_HW_MONITOR:-1}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../../.." && pwd)"
source "${REPO_ROOT}/scripts/_run_times/claim_gpus.sh"

CKPT_DIR="${REPO_ROOT}/outputs/ProMoE_TC_B_clean_route_corr_router/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr/checkpoints"
LATEST_STEP=""
if [[ -d "${CKPT_DIR}" ]]; then
    while IFS= read -r ckpt_path; do
        ckpt_base="${ckpt_path##*/}"
        if [[ "${ckpt_base}" =~ ^ckpt_step_([1-9][0-9]*)\.pth$ ]]; then
            ckpt_step="${BASH_REMATCH[1]}"
            if [[ -z "${LATEST_STEP}" ]] || (( 10#${ckpt_step} > 10#${LATEST_STEP} )); then
                LATEST_STEP="${ckpt_step}"
            fi
        fi
    done < <(find "${CKPT_DIR}" -maxdepth 1 -type f -size +0c -name 'ckpt_step_*.pth' 2>/dev/null)
fi
if [[ -z "${LATEST_STEP}" ]]; then
    echo "ERROR: no nonempty ckpt_step_*.pth found in ${CKPT_DIR}" >&2
    exit 1
fi
echo "[$(date '+%H:%M:%S')] B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr_resume: latest checkpoint ckpt_step_${LATEST_STEP}.pth"

if [[ -z "${PROMOE_GPU_IDS_OVERRIDE:-}" ]]; then
    # Call it directly, never via $( ): in a subshell the EXIT trap would
    # release the claim before the trainer ever starts.
    promoe_claim_gpus 4
    export PROMOE_GPU_IDS_OVERRIDE="${PROMOE_CLAIMED_GPUS}"
fi
echo "[$(date '+%H:%M:%S')] B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr_resume: using GPU(s) ${PROMOE_GPU_IDS_OVERRIDE} (grouped_gemm=${PROMOE_MOE_GROUPED_GEMM} backend=${PROMOE_MOE_GROUPED_GEMM_BACKEND} ram_cache=${PROMOE_LATENT_RAM_CACHE} hw_monitor=${PROMOE_HW_MONITOR})"
exec bash "${REPO_ROOT}/scripts/corr_router/run_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr_train_sample_eval.sh"
