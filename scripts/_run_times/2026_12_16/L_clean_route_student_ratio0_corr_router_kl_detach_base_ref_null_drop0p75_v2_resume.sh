#!/usr/bin/env bash
# Date group: 2026_12_16   GPUs needed: 4
# Resume scripts/_run_times/2026_12_09/L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p75.sh in its server-side _v2 bucket.
set -euo pipefail
export PROMOE_RESUME=1
export PROMOE_PIN_RESUME_CHECKPOINT=0
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../../.." && pwd)"

# Check this run before claiming GPUs. The shared pipeline selects the eligible step per phase.
CKPT_DIR="${REPO_ROOT}/outputs/ProMoE_TC_L_clean_route_corr_router/004_ProMoE_L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p75_v2/checkpoints"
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

V2_CONFIG="${REPO_ROOT}/configs/004_ProMoE_L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p75_v2.yaml"
LOG_PATH="${REPO_ROOT}/logs/log_L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p75_v2_train_sample_eval.log"
if [[ -f "${V2_CONFIG}" && ! -L "${V2_CONFIG}" ]]; then
    exec env CONFIG="${V2_CONFIG}" LOG="${LOG_PATH}" REPO_ROOT="${REPO_ROOT}" \
        bash -c 'set -euo pipefail; source "${REPO_ROOT}/scripts/corr_router/_L_corr_router_train_sample_eval.sh"'
fi

# The pipeline installs its own EXIT trap. Keep the staging directory and GPU claim
# in this parent until the pipeline has exited, including on interruption.
V2_TMP_DIR=""
CHILD_PID=""
cleanup_resume() {
    local status="$1" signal="${2:-}"
    trap - EXIT
    trap '' TERM INT
    if [[ -n "${signal}" && -n "${CHILD_PID}" ]]; then
        kill -s "${signal}" -- "-${CHILD_PID}" 2>/dev/null || true
        wait "${CHILD_PID}" || true
    fi
    if [[ -n "${V2_TMP_DIR}" ]]; then
        rm -rf -- "${V2_TMP_DIR}" || status=1
    fi
    if [[ -n "${PROMOE_CLAIMED_GPUS:-}" ]]; then
        promoe_gpu_release
    fi
    exit "${status}"
}
trap 'cleanup_resume "$?"' EXIT
trap 'cleanup_resume 143 TERM' TERM
trap 'cleanup_resume 130 INT' INT

# All three stages derive custom_cfg_name from the basename, even outside configs/.
V2_TMP_DIR="$(mktemp -d)"
V2_CONFIG="${V2_TMP_DIR}/${V2_CONFIG##*/}"
cp -- "${REPO_ROOT}/configs/004_ProMoE_L_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop0p75.yaml" "${V2_CONFIG}"

# Give the pipeline its own process group so INT/TERM also reach its active phase.
set -m
env CONFIG="${V2_CONFIG}" LOG="${LOG_PATH}" REPO_ROOT="${REPO_ROOT}" \
    bash -c 'set -euo pipefail; source "${REPO_ROOT}/scripts/corr_router/_L_corr_router_train_sample_eval.sh"' &
CHILD_PID=$!
set +m
wait "${CHILD_PID}"
