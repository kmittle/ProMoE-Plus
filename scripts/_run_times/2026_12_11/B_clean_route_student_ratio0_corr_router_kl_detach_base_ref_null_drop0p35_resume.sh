#!/usr/bin/env bash
# Resume the same run as scripts/_run_times/2026_12_03/B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p35.sh.
# Checkpoints: outputs/ProMoE_TC_B_clean_route_corr_router/004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p35/checkpoints/
# Date group: 2026_12_11   GPUs needed: 4
# Claims 4 idle GPU(s) in id order and hands them to the semantic script,
# so this runs unchanged on a 4-GPU or an 8-GPU machine.  A GPU counts as idle
# when its used memory is under PROMOE_GPU_IDLE_MAX_MIB (100 by default, which
# ignores the few MiB of driver residue an unused card reports) and no live
# claim holds it.  Set PROMOE_GPU_IDS_OVERRIDE yourself to pick GPUs by hand.
set -euo pipefail
export PROMOE_RESUME=1
export PROMOE_PIN_RESUME_CHECKPOINT=0
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../../.." && pwd)"
source "${REPO_ROOT}/scripts/_run_times/claim_gpus.sh"

if [[ -z "${PROMOE_GPU_IDS_OVERRIDE:-}" ]]; then
    # Call it directly, never via $( ): in a subshell the EXIT trap would
    # release the claim before the trainer ever starts.
    promoe_claim_gpus 4
    export PROMOE_GPU_IDS_OVERRIDE="${PROMOE_CLAIMED_GPUS}"
fi
echo "[$(date '+%H:%M:%S')] B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p35_resume: using GPU(s) ${PROMOE_GPU_IDS_OVERRIDE}"
exec bash "${REPO_ROOT}/scripts/corr_router/run_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p35_train_sample_eval.sh"
