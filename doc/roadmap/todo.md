# ProMoE-Plus 待排消融与后续 TODO

> 截至 2026-12-06（`repa` 分支）：`2026_12_06`（已合并原 `2026_12_04` 与 `2026_12_03` 续训，含 8 组新消融）已覆盖全部 P0 级问题，`P2-1` 训练日志监控盲区也已补齐。本文件记录尚未排期的 **2 项剩余 P1 消融**（均保持以当前最佳单变量基线逐项独立验证的原则），并在文末归档早期 2026-08-05 启动队列。

---

## 1. P1-1：`align_detach_base=True` 诱发的专家负载偏斜（高优先）

### 现象与根因
- 开启 `align_detach_base=True` 后，`student_max_share` 从 `0.15–0.21` 明显抬升至 `0.32–0.48`（`2026_12_03` `clean + null` 300K 达 `0.408–0.480`，`est + null` 达 `0.272–0.297`，12 专家均匀值为 `0.083`）；同时不走矫正器的 `teacher_max_share` 也同步升至 `0.39–0.41`。
- 根因闭环：`delta` 在高噪区将不确定 token 集中改派至少数专家 → `compute_routing_contrastive_loss` 按**矫正后的 `argmax(s + delta)`** 归类把热门专家原型拉成通用中心，且跳过零 token 专家（`models/models_ProMoE_TC.py:305`）→ 干净 teacher 跟着偏斜 → KL 进一步强化偏斜。

### 触发条件与观察前置
- 先观察 `2026_12_03`（300K/500K `clean` vs `est`）与 `2026_12_06`（`delta_tanh1_zm` / `delta_tanh2_zm` / `kl_block_mean`）的前期日志，确认这些已有机制是否已将 `student_max_share` 自然压低。
- 若胜出配置的 `student_max_share` 仍明显偏高（例如 `> 0.25–0.30`，尤其是若 `clean + null` 在 CFG 1.0 上优势更大但受负载偏斜拖累），按严格单变量推进以下两项对照：

### 备选单变量消融方案（互不叠加）
1. **方案 A（首选，0 新超参，切断正反馈环）**：对比学习分组解耦
   - 保留 `contrastive_source: student`，仅将 `compute_routing_contrastive_loss` 的聚类分配索引从矫正后的 `argmax(s + delta)` 改回原始基础路由 `argmax(s)`，切断 `delta` 改派对 `cluster_centers` 和 teacher 分布的反向污染。
2. **方案 B（直接均衡探针，零干扰梯度）**：引入 DeepSeek Loss-Free Balancing `expert_bias`
   - 复用仓库已有 `models/models_ProMoE_TC_lossfree.py` 机制（non-Parameter buffer，仅加在选路 `argmax(s + delta + b)`，不进 FFN 门控权重与 KL 梯度，扫 `u = 1e-3` 或 `1e-2`），直接把 `s_max` 拉回均衡并验证“均衡化对当前主线 FID 是正收益还是负收益”。

---

## 2. P1-3c：`reference_embed` 进矫正器前缺少归一化（中优先）

### 现象与动机
- 当前 `models/models_ProMoE_TC_corr_router.py` 直接将 `x_embedder(reference_x0) + pos_embed` 送入 `RoutingCorrector.reference_proj`，未做任何归一化（对比 DiT 主干进入每个 MoE block 前均有 `LayerNorm + adaLN`）。
- 高噪步一步外推得到的 `reference_x0` 容易产生大范数离群 patch，线性放大矫正器隐层与 `delta`，对高噪 `s4` 桶稳定性及后续 L / XL 扩尺构成风险。

### 备选单变量消融方案
- 新增默认关闭开关（如 `corr_router_config.use_reference_layernorm: false`），开启时在 `reference_embed` 送入 `reference_proj` 前施加 `nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)`（无新参数、零推理负担，或对照可学习 `LayerNorm`），在 `2026_12_06` 胜出配置上做单变量验证，并作为重跑 L / XL 的候选稳定项。

---

## 3. 历史启动队列归档（2026-08-05，已失效）

> 以下为早期 `expert_contra` 路线的历史命令队列快照，现行批次启动表统一维护于各日期目录 `scripts/_run_times/<YYYY_MM_DD>/commands.md`。

| 实验描述 | git分支 | 启动命令 | 输出位置 |
|---|---|---|---|
| Slot 5.4 · GPU 6-7 · 在 12 个 routed experts 的参数正则中加入 shared expert | `repa` | `bash scripts/_run_times/2026_08_05/5.4-B_expert_contra_param_shared.sh` | `outputs/ProMoE_TC_B_expert_contra/004_ProMoE_B_expert_contra_param_shared/` |
| Slot 6.1 · GPU 0-1 · 在参数正则中同时加入 shared 和 unconditional expert | `repa` | `bash scripts/_run_times/2026_08_05/6.1-B_expert_contra_param_shared_uncond.sh` | `outputs/ProMoE_TC_B_expert_contra/004_ProMoE_B_expert_contra_param_shared_uncond/` |
| Slot 6.2 · GPU 2-3 · 将参数正则温度从 0.7 改为 0.07 | `repa` | `bash scripts/_run_times/2026_08_05/6.2-B_expert_contra_param_tau0p07.sh` | `outputs/ProMoE_TC_B_expert_contra/004_ProMoE_B_expert_contra_param_tau0p07/` |
| Slot 6.3 · GPU 4-5 · 将参数正则温度从 0.7 改为 7 | `repa` | `bash scripts/_run_times/2026_08_05/6.3-B_expert_contra_param_tau7.sh` | `outputs/ProMoE_TC_B_expert_contra/004_ProMoE_B_expert_contra_param_tau7/` |
