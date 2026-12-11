#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="configs/004_ProMoE_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr_decoupled_gate_tanh2.yaml"
LOG="${REPO_ROOT}/logs/log_B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr_decoupled_gate_tanh2_train_sample_eval.log"
source "${SCRIPT_DIR}/_reference_dropout_train_sample_eval.sh"
