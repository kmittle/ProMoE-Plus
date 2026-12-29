# `doc/` 文档目录索引

本目录按用途与活跃状态分为五个子目录：

## 活跃文档

- **[`guides/`](guides/)** — 服务器部署与日常操作指南
  - [`guides/ProMoE-REPA.md`](guides/ProMoE-REPA.md)：训练服务器四步上机指南（环境安装、数据集路径、`tmux` 启动、续训、默认加速监控、300K 门控与排障速查）。
- **[`roadmap/`](roadmap/)** — 当前 MoE 主线（`corr_router` + `clean_route`）研究路线与待办
  - [`roadmap/design-todo.md`](roadmap/design-todo.md)：各批次实验设计契约、演进决策日志与规则说明。
  - [`roadmap/todo.md`](roadmap/todo.md)：待排期 P1 消融清单（已合并原根目录待办与 2026-08-05 历史队列归档）。
- **[`analysis/`](analysis/)** — 阶段性消融实验总结与机制分析
  - [`analysis/2026-12-29-ln3-nodetach-kl-pilot.md`](analysis/2026-12-29-ln3-nodetach-kl-pilot.md)：3-LN 全无 detach（`detach_inputs=false, align_detach_base=false`）在 B（11 档 + 同权重 4 组梯度拆分）与 L（`2.5e-3` vs `5e-4`）上的真实 4 卡 DDP 500 步 Pilot 总结、线上前 10K 步冷启动裁剪基线核验与可复用快速 Pilot 调参配方。
  - [`analysis/ablation-summary-2026-11-11_to_2026-12-11.md`](analysis/ablation-summary-2026-11-11_to_2026-12-11.md)：近 30 天（2026-11-11 ~ 2026-12-11）消融实验对照总表与核心结论（含 25 组已完全结束实验 + 6 组 `2026_12_06` 300K 阶段性结论）。
- **[`templates/`](templates/)** — 可复用文档模板
  - [`templates/output-table-template.md`](templates/output-table-template.md)：300K / 500K FID & IS 结果汇总表模板。

## 历史归档（非当前主线，仅供参考）

- **[`archive/`](archive/)** — 早期探索路线的设计笔记、已落地实现计划与未实施草案
  - [`archive/multinode-2x4-implementation-plan.md`](archive/multinode-2x4-implementation-plan.md)：XL 2×4 多机多卡训练与采样实现计划 v4（已于 commit `22673bbb` 落地，操作说明见 [`guides/ProMoE-REPA.md`](guides/ProMoE-REPA.md#xl-2x4)）。
  - [`archive/contrastive-label-smoothing.md`](archive/contrastive-label-smoothing.md)：LS-Reg（`lsreg`）自适应对比标签平滑设计与实验矩阵。
  - [`archive/load-balance-design.md`](archive/load-balance-design.md)：显式负载均衡（`lbcontra` / `lossfree`）设计笔记。
  - [`archive/shared-expert-augmentation-plan.md`](archive/shared-expert-augmentation-plan.md)：共享专家增强（`dagfuse_shared`）实现计划 v2。
  - [`archive/implementation-plan.md`](archive/implementation-plan.md)：早期 REPA 同图同专家注意力加权对齐草案（未实施）。
