| 实验描述 | git分支 | 启动命令 | 输出位置 |
|---|---|---|---|
| P1 · B 三阶段 LayerNorm · KL 权重 ×100（0.05），矫正器输入 detach 梯度（detach_inputs=true），KL 对齐原路由分数 s 梯度 detach（align_detach_base=true），300K 双档 FID < 30.86 / < 9.73（单机 4 卡） | repa | bash scripts/_run_times/2026_12_28/B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma_ln3_align_lam0p05.sh | outputs/ProMoE_TC_B_clean_route_corr_router/004_ProMoE_B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null_ref_token_delta_sigma_ln3_align_lam0p05/ |
