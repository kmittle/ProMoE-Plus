#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="configs/004_ProMoE_L_clean_route_student_ratio0_corr_router_kl_no_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma_token_ln_no_input_detach_align_lam0p000005.yaml"
LOG="${REPO_ROOT}/logs/log_L_clean_route_student_ratio0_corr_router_kl_no_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma_token_ln_no_input_detach_align_lam0p000005_train_sample_eval.log"
CFG1_300K_FID_GATE_LIMIT="14.29"
source "${SCRIPT_DIR}/_L_corr_router_train_sample_eval.sh"
