# design-todo：ProMoE_TC 改进计划（MoE 主线）

## 三输入矫正器的估计教师与 KL 下的输入截断（2026-12-24）

[12 月 24 日启动表的第二张表](../../scripts/_run_times/2026_12_24/commands.md#L8)单列三组四卡从零训练的实验。直接对照为 [12 月 19 日](../../scripts/_run_times/2026_12_19/commands.md)同规模的 `ref_token_delta_sigma`，保留 KL 权重 0.0005 和温度 0.07。

- P5（B）、P6（L）仅改 `teacher_input: estimated_null`。教师使用学生端点掩码之前的空类 S2 估计图，在 t=0 以真实类别计算路由目标。分别在 B、L 内与真实干净图教师比较同一步数、同一 CFG 的 FID 和 IS，检验教师替换的影响是否随规模改变。本批不加 XL。
- P7（B）仅改 `detach_inputs: false`。保留真实干净图教师和 `align_detach_base: true`。与正式方法、12 月 21 日 `no_align`、12 月 22 日 `no_align_no_input_detach` 共同构成 KL × 输入截断的 2×2 对照。比较生成质量、活跃专家数和逐层最忙专家占比。

300K 两档 CFG 各评 50K。双档 FID、IS 有效后，B 要求两档 FID 分别严格低于 30.86、9.73，L 仅要求 CFG 1.0 FID 严格低于 14.29。达标后从各自检查点续训至 500K 并复评，恢复时复核。

## 三输入矫正器能否省去 S1 模型速度回推（2026-12-24）

[12 月 24 日 P4](../../scripts/_run_times/2026_12_24/commands.md) 用 [12 月 19 日 B 规模 `ref_token_delta_sigma`](../../scripts/_run_times/2026_12_19/commands.md) 作对照。仅将训练期 S1 改为 `previous_state_mode: same_noise`，相应关闭只对 S1 速度前向生效的 `previous_state_null_class`。S2 仍在 `no_grad` 下用空类速度估计干净图，保留输入 detach、真实干净图教师、KL 和推理时的 CFG 融合速度。

同一对 `(z, ε)` 在两个不同噪声水平的插值满足 `(x_prev − x_σ) / Δσ = ε − z`，差商恰为训练目标。推理时上一步来自模型轨迹。矫正器只能看到经 S2 处理的参考嵌入，目标信息能否经此路径影响生成质量需要实测。该对照检验上一步的构造方式，两组均停止参考生成的梯度。

[10 月 27 日](../../scripts/_run_times/2026_10_27/commands.md) 的四输入版本有 50% 的条件样本参考置零。按[看板](https://video-generation-wulanchabu.oss-cn-wulanchabu.aliyuncs.com/yujie/projects/promoe_plus/index.html)的 300K CFG 1.0 / 1.5 结果，旧版带 KL 时同噪声插值的 FID 为 220.40 / 289.36，速度回推为 28.62 / 8.17。同噪声插值在 299,430–300,000 步的 58 个日志点上，纯矫正器与带 KL 的平均 FM MSE 分别为 0.7321 和 0.7444。原速度回推组的看板日志仅保留 500K 末段，无法从中算出同窗口的 MSE 差值。

新实验与三输入正式方法在 300K 比较双档 FID（正式方法 16.75 / 6.33）、IS 和专家负载。用两组原始 `training.log` 的相同步数记录比较 `mse_loss`、`corr_router_gate_mean` 和 `corr_router_delta_abs`。若训练 MSE 下降而真实采样 FID 恶化，结果支持模型利用了推理时缺失的训练信号。只在相同硬件上比较单步耗时。

## XL 单机 1×8 与双机 2×4 共用启动链（2026-12-22）

沿用 12 月 16 日两份 XL 实验的配置、标准 v2 checkpoint 和输出桶。
无参仍走单机，双机可用 `--peer`、`--auto` 或显式节点环境。每机认领 4 卡，
保留全局 batch 256、按全局 rank 分片及原有采样随机流。Node 0 负责恢复决策和双档评估，
300K 指标有效后继续到 500K。NAS 发现锁与输出锁各有独立租约。
后续 XL 可用 `new_run.sh --nodes 2 --gpus 8` 生成双机入口。
详见[服务器运行指南](../guides/ProMoE-REPA.md#xl-2x4)。集群性能与跨机带宽仍待实测。

## B/L 规模三输入矫正器的输入截断、仅去均值 MSE/L1 与 B KL 权重 10 倍对数搜索（2026-12-22）

[12 月 22 日启动表](../../scripts/_run_times/2026_12_22/commands.md)按研究重要性排定五组 B 规模实验和两组 L 规模实验。第 1、2 组验证去均值 MSE / L1 的度量无关性，第 3、4 组在 B 规模做 KL 权重 `×10 / ÷10` 寻优，第 5–7 组比较 B/L 纯矫正器的输入截断。完整 KL 下关闭输入 detach 的 B 规模对照已列入 12 月 24 日 P7。

| 顺序 | 规模与配置后缀 | 直接对照 | 相对母版的改动 |
|---|---|---|---|
| 1 | B `_ref_token_delta_sigma_align_centered_mse` | 12-21 B `_ref_token_delta_sigma_align_mse`（`align_lam: 0.005`） | `clean_route_config.align_loss_type: centered_mse` |
| 2 | B `_ref_token_delta_sigma_align_centered_l1` | 第 1 组 B `_align_centered_mse` / 12-19 KL 母版 | `clean_route_config.align_loss_type: centered_l1`、`align_lam: 0.001` |
| 3 | B `_ref_token_delta_sigma_align_lam0p005` | 12-19 B `_ref_token_delta_sigma`（`align_lam: 0.0005`） | 仅改 `clean_route_config.align_lam: 0.005`（×10 档） |
| 4 | B `_ref_token_delta_sigma_align_lam0p00005` | 12-19 B `_ref_token_delta_sigma`（`align_lam: 0.0005`） | 仅改 `clean_route_config.align_lam: 0.00005`（÷10 档） |
| 5 | B `_ref_token_delta_sigma_no_align_no_input_detach` | 12-21 B `_ref_token_delta_sigma_no_align`（`align_lam: 0.0`） | `corr_router_config.detach_inputs: false` |
| 6 | L `_ref_token_delta_sigma_no_align` | 12-19 L `_ref_token_delta_sigma` | YAML 仅改 `align_lam: 0.0`，保留默认 `detach_inputs: true` |
| 7 | L `_ref_token_delta_sigma_no_align_no_input_detach` | 第 6 组 L `_ref_token_delta_sigma_no_align` | 仅新增 `corr_router_config.detach_inputs: false` |

- **第 1、2 组仅去均值 MSE / L1（`centered_mse` / `centered_l1`）**。令 `C(v) = v - mean_experts(v)`，学生与教师分别沿专家维去均值（不除以标准差）。`centered_mse` 保持权重 `0.005`，每层对齐损失为 `0.005 * mean_tokens(sum_experts((C(sg(s) + δ) - C(s_clean))²))`；`centered_l1` 计算绝对差和 `0.001 * mean_tokens(sum_experts(|C(sg(s) + δ) - C(s_clean)|))`，权重 `0.001` 按 KL（5e-4, τ=0.07）与 `centered_mse`（0.005）的逐 token 梯度范数标定（L1 梯度不随残差缩小，需避开 `0.005` 的 ~6–8× 过强梯度）。两项均与温度无关，KL 诊断继续使用 0.07；`align_detach_base: true` 使对齐梯度仅更新矫正器，实际路由与专家加权仍用未去均值的 `s + δ`，保持 `delta_zero_mean` 关闭。
- **第 3、4 组搜索 B 规模 KL 权重**。在 `align_detach_base: true` 和默认 `detach_inputs: true` 下，KL 梯度只更新各层矫正器。两组从第 0 步启用固定权重，温度保持 `0.07`，无延迟或预热。与 12-19 B 母版和 12-21 B `no_align` 合并后共有 4 点 `{0, 5e-5, 5e-4, 5e-3}`，三个正权重相邻相差 10 倍，零权重单列对照。第 3 组和第 1 组的权重同为 `0.005`，对齐目标分别是 KL 和去均值 MSE。
- **第 5、6、7 组比较纯矫正器的输入截断**。三组都将显式对齐权重设为 0，保留干净图教师诊断、Flow Matching（FM）和学生路由对比学习。第 6 组沿用默认 `detach_inputs: true`，对应 12-21 B 规模 `no_align`。第 5、7 组设为 `false`，使 FM 梯度可经矫正器的参考图嵌入 `e` 和当前层 token 表征 `h` 回传到 `x_embedder` 与前序 DiT 层。辅助正反推仍在 `no_grad` 下执行，`Δσ` 仍用固定正余弦编码。第 6、7 组可在 300K 和 500K 分别做同规模单变量比较。

七组均沿用 `{e, h, Δσ}`、全空类速度正反推、六档步距和隐藏维 256。每组 4 卡从零训练，全局 batch 256，seed 0，lr 1e-4。各评估点均用 CFG 融合速度生成参考，采样 250 步，CFG 1.0 / 1.5 各评 50K。

- **B 规模（第 1–5 组）**在 300K 两档 FID 分别严格低于 30.86 和 9.73 时，才从自身检查点续训至 500K 并再次评估，恢复时复核门控。
- **L 规模（第 6、7 组）**设 `num_steps: 500001`、`step_list_for_sample: [300000, 500000]`。300K 两档 FID/IS 均有效后，从自身检查点续训至 500K 并再次评估两档 CFG。两组均不设 FID 阈值，恢复时复核 300K 评估结果。
- 按用户要求，[12 月 22 日启动表](../../scripts/_run_times/2026_12_22/commands.md)末尾另附一张独立表格，列出当前在跑但已对论文主线无新增价值的可停止 L 规模实验清单以便腾卡。

## B 规模极简三输入矫正器的 MSE 分数回归与无对齐消融（2026-12-21）

在 [12 月 19 日 B 规模 `{e, h, Δσ}` KL 母版](../../scripts/_run_times/2026_12_19/commands.md)上补两组 4 卡实验（共 8 卡），检验用 MSE 替换 KL 后显式目标收益能否保留，以及去掉显式对齐后纯矫正器能保留多少收益。发射表见 [12 月 21 日启动表](../../scripts/_run_times/2026_12_21/commands.md)。

| 顺序 | 配置后缀 | 矫正器输入 | 相对母版的 clean_route_config 改动 |
|---|---|---|---|
| 1 | `_ref_token_delta_sigma_align_mse` | `{e, h, Δσ}` | `align_loss_type: mse`、`align_lam: 0.005` |
| 2 | `_ref_token_delta_sigma_no_align` | `{e, h, Δσ}` | `align_lam: 0.0` |

- **MSE 分数回归**按 token 计算原始路由分数的平方 L2 距离 `mean_tokens(sum_experts((sg(s) + δ - s_clean)^2))`，与 softmax 温度无关。权重 `0.005` 按 KL 母版（权重 `5e-4`，温度 `0.07`）做梯度范数标定。`align_detach_base: true` 使对齐梯度仅更新矫正器。`align_loss_type` 默认 `kl`，另支持 `mse`、`centered_mse`、`centered_l1`（12 月 22 日新增）与 `hard_ce`，`dual_teacher` 和 `projector` 仅支持 `kl`。
- **纯矫正器对照**保留 Flow Matching 与学生路由对比损失。干净图教师仍提供各噪声桶的 KL 和路由一致率诊断（Tab. 2/5），显式对齐梯度为零。

两组均沿用全空类速度正反推（`s1_null + drop1p0 + ref_vel_no_corr`）、`reference_time_mode: delta_sigma`、`hidden_dim: 256` 和 `skip_intervals: [1, 4, 5, 10, 20, 50]`。每组 4 卡从零训练，全局 batch 256，seed 0，lr 1e-4。300K 与 500K 均用 `corr_reference_velocity: cfg` 采样 250 步，CFG 1.0 / 1.5 各评 50K。仅当 300K 两档 FID 分别严格低于 30.86 和 9.73 时续训自身至 500K，恢复时复核。

## B/L 规模极简双输入矫正器与相对步距正余弦消融（2026-12-19）

12 月 17 日的消融④在①的基础上加入当前 token 表征 `h`，B 规模 300K 的两档 FID 均下降。两组都保留了当前条件 `c` 和参考时间 `r`。本批验证去掉这两路输入后能否保留收益，并对比加入相对步距 `Δσ` 的效果。

[12 月 19 日启动表](../../scripts/_run_times/2026_12_19/commands.md)沿用全空类速度正反推、真实干净图教师的 `s1_null` 母版，固定 `drop1p0`、`ref_vel_no_corr`、`align_detach_base: true`、`skip_intervals: [1, 4, 5, 10, 20, 50]` 和 `hidden_dim: 256`。B 和 L 各安排两组四卡从零训练实验。

| 顺序 | 规模 | 配置后缀 | 相对 `s1_null` 母版 `corr_router_config` 改动 | 矫正器有效输入 |
|---|---|---|---|---|
| 1 / 3 | B / L | `_ref_token_only` | `use_score_input: false`、`use_reference_sigma_input: false`、`use_condition_input: false`、`use_token_input: true` | 仅参考图 `e` + 当前 block 表征 `h` |
| 2 / 4 | B / L | `_ref_token_delta_sigma` | `use_score_input: false`、`use_condition_input: false`、`use_token_input: true`、`reference_time_mode: delta_sigma` | 参考图 `e` + 当前 block 表征 `h` + 步距正余弦 `SinCos(1000·Δσ)` |

新增的 `reference_time_mode: delta_sigma` 在 `models/models_ProMoE_TC_corr_router.py` 中直接对 `1000 * max(sigma_ref - sigma, 0)` 做无参数标准正余弦编码，跳过主干 `t_embedder.mlp` 和 `log1p`。编码维度 D 取模型的 `hidden_size`（B 为 768，L 为 1024），各层矫正器使用 `reference_sigma_proj: Linear(D, 256)`。同一规模的两组实验参数形状相同，初始权重逐 bit 一致。`reference_time_mode` 非 `sigma_ref` 时禁止关闭 `use_reference_sigma_input`。

四组均 4 卡从零训练，全局 batch 256，seed 0，lr 1e-4，300K 与 500K 均用 `corr_reference_velocity: cfg` 采样 250 步、CFG 1.0/1.5 各评 50K。B 规模仅当 300K 两档 FID 严格低于 30.86 / 9.73 时续训自身至 500K；L 规模启用新的单档 300K 门控（`CFG1_300K_FID_GATE_LIMIT=14.29`，要求两档评估均有效且 CFG 1.0 FID 严格低于官方 ProMoE-L 300K 基线 `14.29`，不对 CFG 1.5 设阈值以避免强模型过饱和误杀，恢复时复核）。

## B/L 规模矫正器输入渐进减法与当前 token 替换消融（2026-12-17）

[12 月 17 日启动表](../../scripts/_run_times/2026_12_17/commands.md) 以全空类速度正反推、真实干净图教师的统一主线（`s1_null`、`drop1p0`、`ref_vel_no_corr`、`align_detach_base: true`）为共同母版，在 B 和 L 两个规模上同步执行 4 组矫正器输入消融（共 8 组 4 卡新训练），并将第 1 行留给此前于 497,800 步中断的 B 规模 `s1_null` 母版续跑，以补齐 B 规模 500K 完整四输入对照。

| 顺序 | 消融臂 | 配置后缀 | 相对母版 `corr_router_config` 改动 | 矫正器保留输入 |
|---|---|---|---|---|
| 1 | B 母版续跑 | `_s1_null`（仅启动脚本加 `_resume`） | 无。497,800 步中断时最近保存的是 450K 检查点。复核 300K 门槛后，从原目录最新有效检查点续训至 500K。 | 参考图、原路由分数、当前条件 c、反推步时间 |
| 2 / 6 | ① 去原路由分数 | `_no_score` | `use_score_input: false` | 参考图、当前条件 c、反推步时间 |
| 3 / 7 | ② 去分数与反推步时间 | `_no_score_no_ref_sigma` | `use_score_input: false`、`use_reference_sigma_input: false` | 参考图、当前条件 c |
| 4 / 8 | ③ 仅保留参考图 | `_no_score_no_ref_sigma_no_cond` | `use_score_input: false`、`use_reference_sigma_input: false`、`use_condition_input: false` | 仅参考图 |
| 5 / 9 | ④ 去分数加当前 token | `_no_score_token_input` | `use_score_input: false`、`use_token_input: true` | 参考图、当前 token、当前条件 c、反推步时间 |

新增两个默认 `true` 的输入屏蔽开关：`corr_router_config.use_condition_input` 和 `use_reference_sigma_input`（仅改动 `models/models_ProMoE_TC_corr_router.py`）。与既有的 `use_reference_embedding` / `use_score_input` 一致，关闭时在训练与采样中将送入矫正器对应投影层的输入置零，保留投影层在计算图中且权重梯度恒零以兼容 DDP；DiT 主干 adaLN 仍使用真实条件 `c = t + y`，实际路由与门控仍使用 `s + delta`。当 `reference_time_mode: log_gap` 时禁止关闭 `use_reference_sigma_input`。

八组新实验均 4 卡从零训练，全局 batch 256，seed 0，lr 1e-4，300K 与 500K 均用 `corr_reference_velocity: cfg` 采样 250 步、CFG 1.0/1.5 各评 50K。B 规模仅当 300K 两档 FID 严格低于 30.86 / 9.73 时续训自身至 500K（含第 1 行母版续跑复核）；L 规模无 300K FID 停机门槛，300K 指标有效后直接续训自身至 500K。

## L/XL 规模续跑与新实验优先级（2026-12-16）

[12 月 16 日启动表](../../scripts/_run_times/2026_12_16/commands.md) 按以下顺序列出 10 个四卡 L 入口和 2 个八卡 XL 入口（两组 XL 排在 12 月 9 日 `_v2` 续跑之前）。进度取自服务器中断时的记录。

| 顺序 | 来源 | 操作 |
|---|---|---|
| 1–2 | 12 月 13 日，L dropout 1.0 | 两组均有 300K 检查点。先为 clean 组已采完的双 CFG 图像补评，再为 estimated 组补采和评估（CFG 1.0 已采 39,808/50,000 张）。各组随后续训至 500K 并评估。 |
| 3–6 | 12 月 16 日，L 统一 2×2 | 从零训练。先跑全 null 的 clean、estimated_null，再跑全 cond 的 clean、estimated。 |
| 7–8 | 12 月 16 日，XL 全 null 正反推 | 八卡主线，排在 12 月 9 日 `_v2` 续跑之前：先 `clean`（真实干净图教师），再 `estimated_null`（教师与学生共用空类估计图）。 |
| 9–10 | 12 月 9 日，L dropout 0.75 | 在原 `_v2` 目录续跑 clean（495,570 步中断）、estimated（465,980 步中断）。 |
| 11–12 | 12 月 9 日，L dropout 0.25 | 在原 `_v2` 目录续跑 clean（496,770 步中断）、estimated（491,180 步中断）。 |

六个续跑入口均在申请 4 卡前检查本组最新非空检查点，设置 `PROMOE_RESUME=1` 和 `PROMOE_PIN_RESUME_CHECKPOINT=0`。实际恢复步数由公共脚本按阶段从已保存的检查点中选择。L/XL 组均无 300K FID 停机门槛，仍须确认两档 300K 指标有效。12 月 9 日四组已完成 300K 评估，复核后续训至 500K 并评估 CFG 1.0 和 1.5，各 50K。

12 月 9 日四组优先使用服务器已有的 `*_v2.yaml`（普通文件且非软链）。否则只在临时目录复制对应的原始 YAML，在文件名末尾的 `.yaml` 前加上 `_v2`，确保训练和采样的 `custom_cfg_name` 始终指向原 `_v2` 目录。续跑沿用原实验参数，仓库不新增 `_v2` 配置。

## L 规模统一对照 2×2（2026-12-16）

[启动表第 3–6 项](../../scripts/_run_times/2026_12_16/commands.md) 将 12 月 13 日的 B 规模对照扩展到 L。固定教师输入类型时，比较两次参考速度预测都用空类（全 null）或都用真实类别（全 cond）。固定参考类别时，比较真实干净图教师与教师学生共用估计图。

| 优先级 | S1 回推 / S2 估计 | 真实干净图教师 | 共享估计教师 | previous_state_null_class | no_reference_prob |
|---|---|---|---|---|---|
| 高优 | 全 null | clean | estimated_null | true | 1.0 |
| 对照 | 全 cond | clean | estimated | false（默认） | 0.0 |

全 null 和全 cond 只描述 S1、S2 的速度预测。教师始终在 t=0 用真实类别和未修正路由。clean 组将教师与 S2 合批，估计组由师生共用 S2 的单批估计，t=1000 仅清零学生参考。四组均保留 `reference_dropout_mode: null_class`。

今后新建的训练实验统一在 `no_grad` 辅助前向中关闭矫正器，显式设置 `reference_velocity_use_corrector: false`。正式学生沿用单头、无限幅的 s + delta 门控，KL 使用 sg(s) + delta（权重 5e-4，温度 0.07）。采样仍用 `corr_reference_velocity: cfg`。

四组各用 4 卡从零训练，全局 batch 256，seed 0，lr 1e-4。300K 和 500K 均采样 250 步，CFG 1.0 和 1.5 各评 50K。300K 两档指标有效后从本组检查点续训至 500K，无 FID 停机门槛。

## XL 规模全空类速度正反推主线扩展（2026-12-16）

[XL 启动表第 7–8 项](../../scripts/_run_times/2026_12_16/commands.md) 配置两组 8 卡 XL 主线实验（原未启动的非 `s1_null` XL clean 已统一替换为 `s1_null` 版本）：
- `XL_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null`（`teacher_input: clean`，与对应 L `s1_null` 同构）；
- `XL_estimated_null_route_student_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null`（`teacher_input: estimated_null`，教师与学生共用 S2 空类估计图，与对应 L `s1_null` 同构）。

共同配置：
- `DiT_XL_config`（28 层 / 14 个 MoE 块，hidden_size=1152，16 heads，`moe_intermediate_size = shared_expert_intermediate_size = 2304`）；
- S1 回推与 S2 跳步统一用空类速度（`previous_state_null_class: true`、`reference_dropout_mode: null_class`、`no_reference_prob: 1.0`），辅助前向关闭矫正器（`reference_velocity_use_corrector: false`），`align_detach_base: true`（KL 权重 5e-4，温度 0.07），单头无界门控（`gate_score_source: corrected`）；
- 8 卡从零训练，`total_train_batch_size: 256`（每卡 32）、`img_num_workers: 8`、`global_seed: 0`、`lr: 1e-4`；300K 与 500K 均采用 `corr_reference_velocity: cfg`、250 步、`sample_batch_size: 128` 采样，CFG 1.0/1.5 各评 50K；无 300K FID 停机门槛，300K 指标有效后直接续训自身至 500K。

## 自条件路由的教师输入、学生参考与回推类别（2026-12-13）

[10 组实验启动表](../../scripts/_run_times/2026_12_13/commands.md) 按优先级排列。各组训练参考速度均关闭 corrector（`reference_velocity_use_corrector: false`），正式学生用修正分数路由，KL 用 `sg(s) + delta`（权重 5e-4，温度 0.07）。教师始终在 t=0 用真实类别和未修正路由。t=1000 只清零学生参考。

| 优先级 | 实验 | 对照设计 |
|---|---|---|
| P0 | B #1、#2a、#2b | 条件速度回推，非端点学生全用空类参考。教师依次用真实干净图、共享空类估计、独立条件估计。#2a 的 S2 仅算一批空类速度，#2b 还要计算全批条件速度。 |
| P1 | L #L1、#L2 | 分别放大 #1 和 #2b。相对各自 L 规模 0.75 对照，仅将空类概率设为 1.0 并关闭参考速度修正。 |
| P2 | B #4a、#4b | 对照 #1 和 #2b，仅改为 `no_reference_prob: 0.0`，保留 `reference_dropout_mode: null_class`，学生使用条件参考。 |
| P3 | B #3a、#3b、#3c | 对照 #1、#2a、#2b，仅开启 `previous_state_null_class: true`，用空类速度完成 S1 回推。 |

各组均用 4 卡从零训练，seed 0、global batch 256、lr 1e-4。300K 和 500K 均以 `corr_reference_velocity: cfg` 采样 250 步，CFG 1.0/1.5 各评 50K。B 组仅在 300K 两档 FID 分别严格低于 30.86 和 9.73 时续训自身至 500K，恢复时复核。L 组在 300K 指标有效后直接续训。

## KL block reduction、参考预测纯基础路由与 corrector 输入消融（2026-12-06）

本批以 `B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25` 为共同父实验，四个新实验均为严格单变量、4 卡从零训练。除列出的单一配置键外，四组彼此不叠加，也不叠加 2026-12-04 的 corrector 机制，不改变 `corr_reference_velocity: cfg` 或采样首步流程。

| 实验 | 唯一新增配置 | 目的 |
|---|---|---|
| `B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_kl_block_mean` | `clean_route_config.align_block_reduction: mean` | 将每个 MoE block 的 KL 注入按模型 MoE block 总数归一化，汇总后记录真实块均值 |
| `B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_ref_vel_no_corr` | `corr_router_config.reference_velocity_use_corrector: false` | 训练参考图的辅助预测使用 `reference=None` 的纯基础路由，避免在 OOD 零参考上运行 corrector |
| `B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_base_gate` | `corr_router_config.gate_score_source: base` | 专家仍按 `s + delta` 选择，MoE FFN 门控改用被选专家的原始余弦，KL 继续训练 delta |
| `B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25_log_gap` | `corr_router_config.reference_time_mode: log_gap` | 用当前 timestep 与参考 sigma 的连续相对步距对数正余弦 66 维编码替换 sigma_ref MLP 输入 |

四个开关默认分别为 `sum`、`true`、`corrected` 与 `sigma_ref`，缺省或显式默认值保持当前 HEAD 的初始化、前向、日志和梯度逐 bit 兼容。训练在 300K 评估 CFG 1.0/1.5 各 50K，只有两档 FID 严格低于 30.86/9.73 才续训各自权重至 500K。
[启动索引](../../scripts/_run_times/2026_12_06/commands.md)

## Corrector 输出约束与输入消融（2026-12-04）

四组从零训练，以 `B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25`
为共同对照，沿用 estimated teacher、detach-base KL 和 null-class 参考概率 0.25。
第 1 和 2 组检验缩放 `tanh` 幅度与零均值中心化（直接对照共同父配置）；第 3 和第 4 组均在第 2 组基础上单变量叠加新输入——第 3 组加入参考 patch 的 3×3 depthwise 残差，第 4 组加入当前层已 detach 的 conditional token 投影，两者均直接对照第 2 组检验增益。

| 顺序 | 配置后缀 | 新增机制 |
|---|---|---|
| 1 | delta_tanh1_zm | B=1.0 的 tanh，再逐 token 中心化 |
| 2 | delta_tanh2_zm | B=2.0 的 tanh，再逐 token 中心化 |
| 3 | delta_tanh2_zm_ref_dwconv3 | B=2.0 的 tanh 与中心化，加参考 depthwise 残差 |
| 4 | delta_tanh2_zm_token_input | B=2.0 的 tanh 与中心化，加当前层 detach conditional token 投影 |

`delta_bound=B` 约束中心化前的幅值。中心化后的理论绝对上限为
`2B(1−1/E)`，其中 `E` 为 routed expert 数。DWConv 从已 detach 的参考 patch
学习残差。Token 投影接收已 detach 的当前层输入。

四组均使用 4 卡、seed 0、CFG 融合参考。各 checkpoint 以 250 步采样，CFG 1.0
和 1.5 各评 50K。300K 两档 FID 分别严格低于 30.86 和 9.73 才续训同一实验至 500K。
[启动索引](../../scripts/_run_times/2026_12_06/commands.md)（其中 `delta_tanh1_zm` 与 `delta_tanh2_zm` 在 `2026_12_06` 启动完成；未启动的 `ref_dwconv3`、`token_input` 及 `2026_12_11` 中其余 0p25 外围小修包装器已从启动目录清理，保留于 Git 历史）

## 采样首步 corrector 与参考侧 null-class 扫描（2026-12-03）

第 1 项复用 estimated teacher、null-class 概率 0.25 的 500K EMA checkpoint，以相同
seed、步数和两档 CFG 重评。通过 `corr_skip_first_step_corrector: true` 只在第 0 步
conditional 前向跳过 corrector，后续使用 CFG 融合速度生成的跨步参考。与原 checkpoint
的常规采样对照，检验首步的参考处理是否影响最终生成指标。评估产物写入独立目录。
重评逐档启动。CFG 1.5 先推进原 CFG 1.0 对应的噪声和类别抽样，保留与原评估
同档配对的输入。恢复时仅采样没有完整报告的 CFG 档。

第 2–9 项从零训练，real-clean teacher 补齐 0.1 / 0.25 / 0.35 / 0.5 / 0.75，
estimated teacher 新增 0.35 / 0.5 / 0.75。按同概率比较两类 teacher，按同 teacher
比较 null-class 替换概率。均保留 t=1000 的学生参考置零、detach-base KL 和默认首步
采样路径。4 卡运行，300K 和 500K 以 250 步采样、CFG 1.0 和 1.5 各评 50K。
只有 300K 双档 FID 分别严格低于 30.86 和 9.73 才续训到 500K。
[启动索引](../../scripts/_run_times/2026_12_03/commands.md)（其中 8 组训练因卡到期中断：已完成续训的 4 组 `clean` 0.5/0.75 与 `estimated` 0.35/0.5 入口保留在 [2026_12_06 启动索引](../../scripts/_run_times/2026_12_06/commands.md)，其余 4 组待续跑/补评入口 `clean` 0.1/0.25/0.35 与 `estimated` 0.75 已迁入 [2026_12_11 启动索引](../../scripts/_run_times/2026_12_11/commands.md)）

## 参考侧 null-class dropout（2026-11-25，方案 A）

启动索引：[2026_11_25/commands.md](../../scripts/_run_times/2026_11_25/commands.md)。
同一档 CFG 下，500K no_ref_drop 相对 real-clean teacher + detach-base 的 FID / IS
在 CFG 1.0 为 17.28 / 73.63 对 20.54 / 66.70，在 CFG 1.5 为 5.49 / 177.14
对 5.15 / 178.38。这个跨 teacher 对照提示低 CFG 的收益没有转移到固定 CFG 1.5，
不能单独归因到参考 dropout。既有零张量参考组也观察到较高的专家负载偏斜
（max_share 约 0.38–0.47）。本批检验：同样抽中一批 conditional 学生，用有内容的
无类别参考替代全零参考，能否减轻负载偏斜、保留 CFG 1.0 的收益并改善 CFG 1.5。

| 新实验 | 2026-11-23 零参考对照 | 抽换概率 |
|---|---|---|
| B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p05 | B_estimated_route_student_corr_router_kl_detach_base_ref_drop0p05 | 0.05 |
| B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p1 | B_estimated_route_student_corr_router_kl_detach_base_ref_drop0p1 | 0.1 |
| B_estimated_route_student_corr_router_kl_detach_base_ref_null_drop0p25 | B_estimated_route_student_corr_router_kl_detach_base_ref_drop0p25 | 0.25 |

每对 YAML 唯一配置差别是新增 `corr_router_config.reference_dropout_mode: null_class`；
原组缺省为 `zero`。两组复用同一套逐图 coin / gap、`previous` 与 `model_velocity`。
Pass 1 用原类别回推同一个 x_prev；Pass 2 把全部 conditional 输入和抽中样本在
同一 x_prev、同一 sigma_ref 的 null 输入沿 batch 拼接，一次无梯度前向分别
生成两种估计。estimated teacher 只读取原类别估计，在 t=0 用未矫正路由；
学生只替换随机抽中样本的参考，仍用原类别并照常计算 FM、路由对比学习和
detach-base KL。当前 t=1000 的学生参考优先置零，截断到 sigma_ref=1 的正常参考
保留。null 估计是有效参考，`corr_router_null_ref_frac` 单独按 conditional 学生
统计；`max_share` 的正式路由统计口径保持不变。

采样保留 `corr_reference_velocity: cfg`。三组从零训练，4 卡、seed=0、全局
batch 256、lr=1e-4、workers=16，使用指定的 latent 路径。300K 以 250 步、
CFG 1.0 / 1.5 各评 50K；两档 FID 严格低于 30.86 / 9.73 才从自身 checkpoint
续训至 500K 并再评，恢复时复核门槛。旧实验配置和启动入口不变；跨阶段续训
建议固定该作业原有的代码版本。

这是对学生参考处理策略的单因素对照：它同时改变了抽中样本的参考 latent
和有效参考的 sigma 输入。结果可用于判断这种替换是否改善负载和生成指标，
不能把改善单独归因于标签语义，也不等于训练时模拟了 CFG 融合速度。

## 真实干净图 teacher 取消参考 dropout（2026-11-25）

启动入口见 [2026_11_25/commands.md](../../scripts/_run_times/2026_11_25/commands.md)。
在 KL detach-base、随机参考 dropout=0.5 下，real-clean teacher 的 300K FID
为 26.81 / 7.60（CFG 1.0 / 1.5），低于 estimated teacher 的 27.39 / 7.77；
real-clean 的 500K 为 20.54 / 5.15。此前 real-clean 对照的最大专家占比
0.474 也高于 estimated 对照的 0.378。由于先前只在 estimated teacher 上
取消过随机参考 dropout，需补齐 real-clean 一格，比较参考策略对两类 teacher
的负载偏斜和各档 CFG 表现是否有不同影响。

| Teacher | 随机参考 dropout 0.5 | 随机参考 dropout 0.0 |
|---|---|---|
| Real clean | B_clean_route_student_ratio0_corr_router_kl_detach_base | B_clean_route_student_ratio0_corr_router_kl_detach_base_no_ref_drop（新增） |
| Estimated | B_estimated_route_student_corr_router_kl_detach_base | B_estimated_route_student_corr_router_kl_detach_base_no_ref_drop |

新实验沿用 real-clean 父配置，唯一处理变化是取消随机学生参考丢弃并在
当前 t=1000 保留全零参考，与 estimated 侧的 no-drop 定义对称。原始时间分布
不变，不额外采样端点；0.5 和 0.0 的比较检验这套参考策略，不能单独区分
随机丢弃和端点规则的作用。两种 teacher 都保留 `align_detach_base: true`，
采样仍用 `corr_reference_velocity: cfg`。新实验从零用 4 卡训练，300K 以
250 步、CFG 1.0 / 1.5 各评 50K；双 FID 严格低于 30.86 / 9.73 才续训
自己的 checkpoint 至 500K 并再评，恢复时同样复核门槛。

## 真实干净图 teacher 全零参考 dropout 扫描（2026-11-25）

启动索引：[2026_11_25/commands.md](../../scripts/_run_times/2026_11_25/commands.md)。
在 real-clean no_ref_drop 上补齐 0.01、0.05、0.1、0.25 四档，和已有
0.0 / 0.5 形成六点曲线，检验少量全零参考能否保住 CFG 1.0 的收益、
改善 CFG 1.5 的表现，以及专家负载偏斜如何随概率变化。两种 teacher 在
0.0 / 0.05 / 0.1 / 0.25 / 0.5 五档各有对应对照，0.01 是 real-clean
侧单独新增的低概率点。参考侧 null-class 组不计入这条全零参考曲线。

| 随机参考 dropout | Real-clean teacher | Estimated teacher |
|---|---|---|
| 0.0 | B_clean_route_student_ratio0_corr_router_kl_detach_base_no_ref_drop | B_estimated_route_student_corr_router_kl_detach_base_no_ref_drop |
| 0.01 | B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_drop0p01（新增） | — |
| 0.05 | B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_drop0p05（新增） | B_estimated_route_student_corr_router_kl_detach_base_ref_drop0p05 |
| 0.1 | B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_drop0p1（新增） | B_estimated_route_student_corr_router_kl_detach_base_ref_drop0p1 |
| 0.25 | B_clean_route_student_ratio0_corr_router_kl_detach_base_ref_drop0p25（新增） | B_estimated_route_student_corr_router_kl_detach_base_ref_drop0p25 |
| 0.5 | B_clean_route_student_ratio0_corr_router_kl_detach_base | B_estimated_route_student_corr_router_kl_detach_base |

四份 YAML 相对 real-clean no_ref_drop 只改变 `corr_router_config.no_reference_prob`。
抽中的 conditional 学生使用全零参考、`sigma_ref=1`，仍算 KL；
`zero_reference_at_t1000: true` 保持不变。历史 0.5 两组沿用原配置，未启用
精确 t=1000 置零，比较时保留这一边界差异。各组保留 KL detach-base、
`corr_reference_velocity: cfg`，使用相同的标准 B 规模训练设置和指定 latent 路径。
新四组均用 4 卡从零训练，300K / 500K 都评 250 步、CFG 1.0 / 1.5 各 50K；
只有 300K 两档 FID 严格低于 30.86 / 9.73 才从各自 checkpoint 续训，
恢复时也复核门槛。

## 无参考 dropout 权重的 CFG 右侧补测（2026-11-24）

启动索引：[2026_11_24/commands.md](../../scripts/_run_times/2026_11_24/commands.md)。
复用 no_ref_drop 的 300K EMA，沿用前一组 sweep 的 CFG 参考、seed=0、4 卡和
250 步采样。只补 CFG 1.6、1.7、2.0，各档独立采样并评估 50K，保留
FID / sFID / IS / Precision / Recall。

历史 CFG 1.5 的 FID 为 7.82。若右侧有点低于它，1.5 就不是已测档位的
最低点；若三个点均高于它，1.5 仍是目前已测最优点，但不能据此定位连续曲线的
最低点。历史 1.5 与新档位的采样随机流未逐样本配对，接近的 FID 需谨慎解释。

## 参考 dropout 与 CFG 的相互作用（2026-11-23）

启动索引：[2026_11_23/commands.md](../../scripts/_run_times/2026_11_23/commands.md)。
本批新增四个从零训练实验和两个 300K 同权重重评，单独使用新输出目录。

**动机。** B_estimated_route_student_corr_router_kl_detach_base_no_ref_drop 在 300K、CFG 1.0 相对其 50% dropout
父实验将 FID 从 27.39 降到 23.07、IS 从 51.10 提到 57.75。对照真实干净
teacher 的 B_clean_route_student_ratio0_corr_router_kl_detach_base
（FID/IS 26.81/52.57），Precision/Recall 从 0.55660/0.65050 变为
0.59526/0.63720。已有训练诊断也观察到 max_share 0.378→0.258、
kl_b0 0.123→0.046、delta_abs_b0 0.199→0.358。

CFG 1.5 下，no_ref_drop 的 IS 为 138.73（50% dropout 父实验 134.19，
真实干净 teacher 对照 137.03），FID 却从父实验的 7.77 微升到 7.82，
也高于真实干净 teacher 对照的 7.60。该档的 Precision/Recall 为
0.78594/0.49050，对照为 0.77080/0.50490。与早期 conditional-reference
欠引导时 FID 升高、IS 下滑的现象不同，这次值得检验的是：参考反馈叠加
CFG 是否提高了 Precision 却压低了 Recall，首步零参考的训练覆盖是否不足。
这些是待检验的解释，单次 0.05 的 FID 差本身不足以归因。

| 实验 | 类型 | 与直接对照的差别 | 要检验的问题 |
|---|---|---|---|
| B_estimated_route_student_corr_router_kl_detach_base_no_ref_drop_cond_ref_300k | 300K 重评 | 同一 EMA，仅将参考速度改为 conditional；CFG 1.0 / 1.5 都独立重评 | 切断参考速度中的 CFG 项后，CFG 1.5 的 Recall 是否恢复、FID 是否回落？ |
| B_estimated_route_student_corr_router_kl_detach_base_ref_drop0p05 | 从零训练 | no_ref_drop → 参考 dropout 0.05；采样保留 CFG reference | 5% 零参考覆盖能否改善 CFG 1.5 Recall 并保住 CFG 1.0 增益与低负载偏斜？ |
| B_estimated_route_student_corr_router_kl_detach_base_ref_drop0p1 | 从零训练 | no_ref_drop → 参考 dropout 0.1；采样保留 CFG reference | 10% dropout 的路由诊断和 Precision/Recall 如何取舍？ |
| B_estimated_route_student_corr_router_kl_detach_base_ref_drop0p25 | 从零训练 | no_ref_drop → 参考 dropout 0.25；采样保留 CFG reference | 25% dropout 能否提高 Recall，同时保留零 dropout 对 CFG 1.0 的主要收益？ |
| B_corr_router_no_ref_drop | 从零训练 | 标准 previous 矫正器 only，去掉随机参考 dropout；采样对照用 B_corr_router_cfg_ref | 不含 KL 时是否也有 CFG 1.0 的收益和同样的 Precision/Recall 变化？ |
| B_estimated_route_student_corr_router_kl_detach_base_no_ref_drop_cfg_sweep_300k | 300K 重评 | 同一 EMA 和 cfg_ref，补 CFG 1.15 / 1.25 / 1.35 | 与已有 1.0 / 1.5 拼合后，较优 FID 是否左移，Precision–Recall 前沿是否外扩？ |

三个中间档仅改变 `no_reference_prob`，保留 `zero_reference_at_t1000: true`。
该标记不改变连续时间分布或插入端点样本。估计 teacher 仍读取所有 conditional
样本的未掩码估计，丢参考样本仍有 KL；原分数只在本层 KL 内 detach，权重
5e-4、温度 0.07、无延迟或 warmup。四个训练实验均为 4 卡、seed=0、
全局 batch 256、lr=1e-4、workers=16，latent 默认
`/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz`。
先训至 300K，再以 250 步、CFG 1.0 / 1.5 各 50K 评估；两项 FID 严格低于
30.86 / 9.73 才续训自身 checkpoint 至 500K 再评。持平或更差正常停止；
缺失、无效或歧义报错，恢复时也复核 300K 门槛。已有 300K 之后的
checkpoint 时直接核验原报告，不以重新评估替换；通过后续训也不会回退到 300K 之前。

两项重评严格读取该 no_ref_drop 实验的 `ckpt_step_300000.pth` EMA，并在各自
目录中逐 CFG 独立采样。四卡、seed=0、250 步、per-GPU sample batch 128、
每档 50K，保留 OpenAI evaluator 的 FID / sFID / IS / Precision / Recall。
conditional-reference 是用户指定的诊断例外，只改变生成下一步参考的速度；
主 latent 更新仍按原 CFG。CFG 1.0 也重新评估作为同权重对照，不复用源报告。
历史 CFG 1.5 在同一采样进程中排在 CFG 1.0 之后，沿用已推进的随机流；
本批各档独立启动。因此与历史 CFG 1.5 的比较是同权重、同采样量的总体指标比较，
不能视为噪声和类别逐样本配对，也不能把小幅差异直接归因于参考速度。

## 当前步参考退化的训练对照（2026-11-15）

启动索引：[`scripts/_run_times/2026_11_15/commands.md`](../../scripts/_run_times/2026_11_15/commands.md)。
用户在另一台 A100 服务器启动；本地只准备实现、配置和模板脚本，不启动作业。
本批优先准备需要重新训练的实验；已有 checkpoint 的交叉采样、首步置零评估等无需重训的分析留待之后。

| 实验 | 直接对照 | 训练参考生成 | 推理方式 | 要检验的问题 |
|---|---|---|---|---|
| B_corr_router_current_history | B_corr_router_current_ref | 沿原 model_velocity 方法用两次 no_grad 前向构造上一参考，再带着它在当前 x,t 预测一次速度，生成正式学生的当前参考 | 当前预估前向读取上一采样步正式 CFG 输出形成的参考，再以新当前参考进行正式前向；只用正式速度更新 latent | 当前步方案退化是否与每步丢弃历史矫正信息有关？ |
| B_corr_router_current_refined | B_corr_router_current_ref | 当前 x,t 零参考预测形成第一份估计，再用它条件化同一当前点的第二次 no_grad 预测，形成正式学生参考 | 每步从零参考开始，做两轮当前参考生成，再进行正式前向；只在最后更新 latent | 没有历史信息时，多一轮参考修正是否足以恢复效果？ |
| B_corr_router_previous_gap4 | B_corr_router（以 B_corr_router_cfg_ref 的 CFG-reference 采样为对照） | 保留原两次 model_velocity 辅助前向，仅将 skip_intervals 从 [1,4,5,10,20,50] 改为 [4] | 保留上一采样步正式 CFG 输出形成的参考，250 步采样 | 原方案是否主要受益于多间隔参考训练？ |

三项复用 `ProMoE_TC_B_corr_router`，均为矫正器 only，不含 KL teacher，保留
`no_reference_prob: 0.5`，不叠加新近 estimated teacher、KL detach-base 或 no-drop 消融。
参考生成全部停止梯度，不改变 FM 真值目标、时间分布或参数数量；drop 只作用于正式学生参考。
`current_history` 的训练历史来自模拟回推，推理历史来自真实缓存，不能宣称完全消除了训练/推理差异。
当前点两种新模式的最终参考均标记为当前 sigma，history 的中间参考才使用较高的 reference_sigma。
零参考仍运行矫正 MLP；辅助前向共享同一次类别 dropout，私有 coin/gap 抽取流程保留。

按每个需参考的 conditional 样本计，history/refined/gap4 分别使用 3/2/2 次辅助训练前向，
正式学生仍各一次。推理每步的 conditional 前向数分别为 2/3/1；CFG 1.5 各额外一次
unconditional 前向并在同一当前点的所有 CFG fusion 中复用，所以总数为 3/4/2。
history 首步无缓存，以零参考生成当前估计；refined 每步均以零参考开始。
两者保留原 current_ref 的首步行为，正式首步使用生成的当前参考；gap4 首步仍没有参考。
首步策略不是本批新增训练因素，单独的首步推理对照暂不执行。

固定 global seed=0、global batch=256、lr=1e-4、workers=16 和 4 卡，从新输出目录独立训练。
300K 时以 250 步、CFG 1.0/1.5 各 50K 样本评估；两项 FID 严格低于 30.86/9.73
才续训自身 checkpoint 至 500K 并再评估。持平或更差正常停止，无效/缺失/歧义指标报错；
恢复时同样重新检查门槛。报告质量时需同时区分上述前向次数和计算开销。
三份 YAML、shell 默认和临时训练 YAML 均使用用户指定的 latent 路径
`/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz`。

## 取消随机参考 dropout（2026-11-15，实验 2）

启动入口移至 [2026-11-19 批次](../../scripts/_run_times/2026_11_19/commands.md)，配置和输出目录沿用原定义。

| 实验 | 直接对照 | 改动 | 要检验的问题 |
|---|---|---|---|
| B_estimated_route_student_corr_router_kl_detach_base_no_ref_drop | B_estimated_route_student_corr_router_kl_detach_base | no_reference_prob=0，zero_reference_at_t1000=True；仅当前 timestep 精确等于 1000 时将学生参考 latent 置零 | 取消随机 50% 参考丢弃、保留推理首步的零参考规则，对生成效果有什么影响？ |

六个 skip_intervals=[1,4,5,10,20,50] 保留；均匀 sigma 调度下分别对应
1000/250/200/100/50/20 步的一步跨度，首步 timestep 均为 1000。
判断的是当前 timestep，不能按参考 timestep 或 sigma_ref 是否被截断到 1 来置零。
t<1000 的 conditional 学生样本均保留估计参考；unconditional 仍走原有专用专家。
零参考时 sigma_ref=1、has_reference=False，矫正器 MLP 继续运行。
估计 teacher 始终使用全部 conditional 样本的未掩码估计，在 t=0 用原路由提供 KL 目标；
KL 仍为 sg(s)+d，实际路由/FM 仍为 s+d，其他参数与直接对照一致。

不改变 logit-normal 时间采样，也不增加 t=1000 训练样本。
因此训练几乎不会采到精确端点；本实验保留这项首步分布差异，不能宣称已训练覆盖首步。
采样保持首步零参考、后续使用上一时刻 CFG-fused 速度形成参考，不增加前向次数；
辅助参考生成的 no-grad 前向仍使用无参考路径。保留私有 RNG 的 coin/gap 抽取顺序。
新开关默认 False，已有实验行为不变；新配置独立从零训练，沿用 4 卡及 300K 双 CFG 门槛，
通过后续训自身至 500K，评估仍为 250 步、CFG 1.0/1.5 各 50K 样本。

## 估计 teacher 的 KL 梯度分工（2026-11-15，实验 1）

启动索引：[`scripts/_run_times/2026_11_15/commands.md`](../../scripts/_run_times/2026_11_15/commands.md)。已生成实验定义，尚未启动。

| 实验 | 直接对照 | 唯一有效改动 | 要检验的问题 |
|---|---|---|---|
| B_estimated_route_student_corr_router_kl_detach_base | B_estimated_route_student_corr_router | 保留 teacher_input=estimated，启用 align_detach_base=True，显式保持 align_detach_correction=False；KL 使用 sg(s)+d，实际路由仍用 s+d | estimated teacher 下，将本层 KL 的直接优化职责交给矫正器是否更有效？ |

模型复用 `ProMoE_TC_B_clean_route_corr_router`，不新增参数。所有 conditional 样本生成有效估计，
teacher 读取未掩码估计，在 t=0 无梯度前向、使用原路由分布；仅学生参考保留 50% 置零，
缺参考时 sigma_ref=1，仍参与 KL。参考采用两次 model_velocity 辅助前向，采样使用上一采样步
CFG-fused 速度形成参考。teacher 与参考生成的计算量沿用 estimated-teacher 父实验。

这里的 detach 仅切断本层 KL 经本层原始路由分数 s 的直接梯度，矫正量 d 保持可导；
实际路由/FM 使用 s+d，学生路由对比学习保留，后续层辅助损失仍可能产生间接梯度。
辅助对照为 `B_clean_route_student_ratio0_corr_router_kl_detach_base`，用来比较相同梯度分工下
真实与估计干净 teacher 的影响；这两个已有对照均不重复创建。

沿用 KL=5e-4、温度 0.07、无延迟/warmup，以及 4 卡、global batch=256、seed=0、lr=1e-4、workers=16。
新输出目录独立从零训练，300K 完成 CFG 1.0/1.5 各 50K 样本评估，FID 必须分别严格低于
30.86/9.73 才续训自身权重至 500K 并再次评估。等于或更差则正常停止，缺失/无效/歧义指标报错；
恢复运行同样在所有 300K 之后的阶段前核对门槛。

## 六个机制消融（2026-11-02，设计已确认并实现）

启动索引：[`scripts/_run_times/2026_11_02/commands.md`](../../scripts/_run_times/2026_11_02/commands.md)。
这六项是新增独立实验，复用已有父实验作为对照。定义生成不代表已启动训练。
统一 B 模型、4 卡自动匹配、global batch 256、seed 0、lr 1e-4、workers 16；
300K 先评估 CFG 1.0/1.5 各 50K 样本，FID 必须分别严格小于基线 30.86/9.73，
才续训本实验到 500K 并再次评估；任一项等于或差于基线均在 300K 正常停止。
缺失、无效或存在多份歧义结果时必须报错，不能续训。PROMOE_RESUME 也必须在
任何 300K 之后的阶段前重新核对门槛，已存在 checkpoint 不能绕过比较。
10 月 31 日的八个 B 实验也采用同一门槛；L/XL 缺少同规模 300K 基线，
300K 评估有效后始终续训到 500K，不按 FID 淘汰。其他无门槛实验不变。
所有 KL 从第 0 步恒定启用，没有延迟或 warmup，温度 0.07。

记号：s 是原路由分数，d 是矫正量，sg 是 stop-gradient。

| # | 实验 | 父实验与精确改动 |
|---|---|---|
| 1 | B_clean_route_dual_teacher | 完整组合上删除矫正器；真实干净 teacher 与估计干净 teacher 的 KL 各 2.5e-4，共同监督学生原路由。全部 conditional 样本生成有效估计，不做参考置零。两种 teacher 拼 batch，在 t=0 无梯度前向并提供原路由分布。推理只用原路由器。 |
| 2 | B_clean_route_student_ratio0_align_projector | 真实干净 teacher only 上，学生原分数通过 MLP + Sigmoid 后，再用原有 temperature softmax 归一化计算 KL；系数 5e-4。投影头 hidden_dim=256，只用于对齐，输入可导；实际路由、门控和学生对比学习仍用原分数。 |
| 3 | B_clean_route_student_ratio0_token_corrector | 真实干净 teacher only 上增加 d=MLP(sg(token),sg(s))；token 是当前 MoE 层输入，hidden_dim=256、输出零初始化。实际路由与 KL 均用 s+d，本层 KL 仍同时训练原 router 和矫正器。没有估计参考、没有参考置零；KL 5e-4。 |
| 4 | B_corr_router_current_ref | 矫正器 only 上改为当前点预测速度、直接估计干净图、再矫正同一当前点。训练保留 50% 无参考，选中样本只需一次辅助前向。采样每步先做初步 CFG fusion 形成参考，再做 corrected conditional；复用 unconditional 输出，CFG 1.0/1.5 每步分别 2/3 次前向。 |
| 5 | B_estimated_route_student_corr_router | 完整组合把 teacher 输入改成估计干净图。所有 conditional 样本都生成有效估计；teacher 总用未置零估计，学生矫正器仍按 50% 掩码置零参考，缺参考时 sigma_ref=1，且仍参与 KL。teacher 使用 t=0 原路由；KL 5e-4，FM 真值目标不变。 |
| 6 | B_clean_route_student_ratio0_corr_router_kl_detach_base | 完整组合的对称梯度消融：KL 使用 sg(s)+d，实际路由用 s+d。本层 KL 直接监督交给矫正器，原 router 仍由 FM/对比学习更新；KL 5e-4。 |

实验 1、5 的估计沿用 model_velocity 的两个 no_grad 辅助前向，不能把零占位
送入 estimated teacher。实验 5 相比父实验需要给原先省略估计的那一半条件样本
补算参考；只有参考生成工作量约翻倍，teacher/正式学生前向次数不变。
实验 1 的两个 KL 总系数为 5e-4；相同 teacher 时恢复单 KL 梯度，不能据此
宣称不同 teacher 的实际梯度强度相等或系数已达到最优。
实验 4-6 的外部参考采样均显式使用 CFG fusion 后的速度；实验 1-3 无外部参考。
实验 6 与 10 月 31 日的 s+sg(d) 实验对称，切断的是本层直接梯度，
不排除后续层 KL 经主干产生的间接影响。

## 当前已确认实验列表（2026-10-31，继续补充中）

用户指定的完整方法锚点是 `B_clean_route_student_ratio0_corr_router_cfg_ref`：
B（Base）规模，student 侧路由对比学习、干净 teacher（`teacher_sigma_ratio: 0.0`）、
KL 路由蒸馏与路由矫正。当前 `align_lam: 0.0005`，从第 0 步启用且没有 warmup；
参考构造使用 `model_velocity`，采样显式使用 `corr_reference_velocity: cfg`。
这里的 `_cfg_ref` 是已有权重的评估入口；后续训练实验应继承其对应训练模型与超参数。

| 项目 | 规模 | KL 蒸馏设置 | 当前决定 |
|---|---|---|---|
| 完整方法对照 | B | 从第 0 步固定 5e-4，无延迟、无 warmup | 已有结果，直接复用 |
| 完整方法规模扩展 | L | 沿用当前 B 完整方案的超参数；固定 5e-4，无延迟、无 warmup | 必做；网络结构按 L 规模扩展 |
| 完整方法规模扩展 | XL | 沿用当前 B 完整方案的超参数；固定 5e-4，无延迟、无 warmup | 必做；网络结构按 XL 规模扩展 |
| clean teacher 蒸馏延迟消融 | B | `align_start_step: 100000`、`align_warmup_steps: 0`，开启后固定 5e-4 | 在完整组合模型上新增 |
| clean teacher 蒸馏 warmup 消融 | B | `align_start_step: 0`、`align_warmup_steps: 200000`，最终达到 5e-4 | 在完整组合模型上新增 |
| KL 系数消融：1e-4 | B | `align_lam: 0.0001`，从第 0 步起恒定，无延迟、无 warmup | 新增 |
| KL 系数消融：1e-3 | B | `align_lam: 0.001`，从第 0 步起恒定，无延迟、无 warmup | 新增 |
| KL 系数消融：5e-3 | B | `align_lam: 0.005`，从第 0 步起恒定，无延迟、无 warmup | 新增 |
| 矫正器不读取参考图 | B | 从第 0 步固定 5e-4，无延迟、无 warmup | 屏蔽参考图 embedding，保留其他输入与矫正 MLP |
| 矫正器不读取原始路由分数 | B | 从第 0 步固定 5e-4，无延迟、无 warmup | 屏蔽送入矫正器的原始余弦分数；最终仍用原始分数加修正量路由 |
| KL 对修正量停止直接梯度 | B | 从第 0 步固定 5e-4，无延迟、无 warmup | 仅在 KL 分支对本层修正量 `detach()`；实际路由与 FM 路径保持可导 |

**当前合计 10 个新增实验**：L、XL 各 1 个，B 延迟与 warmup 各 1 个，
B 固定 KL 系数 3 个，B 矫正器输入与梯度路径消融 3 个。
已有完整方法对照及系数为 0 的对照不计入新增数量。

**单因素约定：时间调度与系数幅度是不同的实验因素。** 系数扫描不叠加延迟或 warmup，
保持 teacher、路由矫正、对比学习位置、温度与其他训练设置一致。
L/XL 首先复用当前已验证 B 版本的超参数，不采用尚未确定的调度或系数变体。

新增的三个机制消融分别从头训练，每项只改变指定输入或梯度路径，
均在完整 B 模型上固定 `align_lam: 0.0005`、`align_start_step: 0`、
`align_warmup_steps: 0`；输入屏蔽在训练和推理中一致生效。
不读取参考图的消融仍保留原始路由分数、时间步、类别等输入及矫正器；
不读取原始分数的消融仍保留参考图和其他条件，最终路由仍为原始分数加修正量。
梯度消融中，KL 仍对齐矫正后的学生分布与干净 teacher 分布，
仅将 KL 使用的学生分数改成 `base_scores + correction.detach()`。
同一参数与输入下 KL 的前向值保持一致；实际路由与 FM 损失仍使用可导的
`base_scores + correction`。切断的是本层 KL 经本层修正量的直接梯度，
不意味着后续层 KL 经网络传回的间接影响全部消失。
所有采样评估继续显式使用 `corr_reference_velocity: cfg`。

已有 `B_clean_route_student_ratio0_align_delay100k` 和
`B_clean_route_student_ratio0_align_warmup200k` 是单独 clean_route 模型的实验；
它们不包含 corr_router，不能代替本列表的完整组合模型调度消融。
记录本列表不改变这些已有实验的定义、权重或运行状态。

系数对照可复用两个已有端点：`align_lam: 5e-4` 对应完整方法锚点；
`align_lam: 0`、student 侧对比学习对应仅路由矫正的 `B_corr_router_cfg_ref`。
这两项是已有对照，不据此自动新增重复训练。

这 10 项已实现模型开关、L/XL 注册、独立配置与启动脚本；启动索引见
[`scripts/_run_times/2026_10_31/commands.md`](../../scripts/_run_times/2026_10_31/commands.md)。
每项使用 4 卡自动匹配，从头训练到 300K，完成 CFG 1.0/1.5 各 50K 样本评估。
其中八个 B 实验的 FID 必须分别严格低于 30.86/9.73，才续训到 500K；
任一项持平或更差则在 300K 正常停止。B 门槛拒绝缺失、无效或多份歧义结果，
恢复运行时也在任何后续阶段前重新核对，已有 checkpoint 不能绕过。
L/XL 缺少同规模 300K 基线，按用户决定始终续训到 500K，不按 300K FID 淘汰；
保留 300K 和 500K 评估，缺失或无效指标仍报错。定义已生成，不代表已启动训练。
输入开关是 `corr_router_config.use_reference_embedding` 与 `use_score_input`
（默认均为 `True`）；梯度开关是完整组合专用的
`clean_route_config.align_detach_correction`（默认 `False`）。
本节之外尚未确认的诊断或消融候选，不计入已确认列表。

---

> **B 规模基线（固定，2026-09-21）**：B 规模对比使用结果页上的 ProMoE-TC B 基线——300K 为 FID/IS `30.86 / 48.35`（CFG 1.0）、`9.73 / 121.25`（CFG 1.5）；500K 为 `24.44 / 60.38`、`6.39 / 154.21`。Codex 另训的 fresh routing baseline（300K `30.58 / 9.59`）作废，不再引用、不作门禁。
>
> **L/XL 基线与例外（2026-11-02）**：[ICLR 2026 会议版表 3](https://proceedings.iclr.cc/paper_files/paper/2026/file/2847043899e1171183ceadf86bdbb280-Paper-Conference.pdf#page=7) 报告的是 Rectified Flow 的 **500K** 结果，L 的 FID 为 `11.61 / 2.79`，XL 为 `9.44 / 2.59`（CFG 1.0 / 1.5）。论文没有提供 L/XL 的 300K 基线；L/XL 始终训练至 500K，保留 300K 评估，不能套用 B 门槛或将 500K 基线作为 300K 门槛。
>
> **B 规模执行顺序（2026-09-06；明确豁免的实验除外）**：B 规模候选先 training from scratch 到 300K，并完成 CFG 1.0/1.5 的 OpenAI evaluator。以基线 ProMoE-TC 的 300K FID（CFG 1.0 为 30.86、CFG 1.5 为 9.73）为门禁（FID 必须在两个 CFG 都更低）；未通过的方案立即停止并放弃，不再续训 500K。通过门禁的方案才做 500K 和路由/专家分工分析。不得用中途 checkpoint 代替独立实验，也不得在 300K 前凭主观判断停止。一次性的 200K 窗口交接不再复制到新实验。

> **目录 / Index**（历史独立改进组；当前优先做补测和组合消融）：
> 1. **改进组一 · DAG-fuse**（shared↔conditional 单向融合）—— ✅ 已实现 + 验证 + **已 push**（`ProMoE_TC_B_dagfuse`，3 臂）
> 2. **改进组二 · lbcontra**（路由对比损失负载均衡）—— ✅ 已实现 + 验证 + **已 push**（`ProMoE_TC_B_lbcontra`，13 run）
> 3. **改进组三 · adaptive-depth**（token 自适应跳过 / 加深 FFN，MoD 式）—— ✅ 已实现 + 验证 + **已 push**（`ProMoE_TC_B_adepth`，fixed_q，扫 depth_q ×4）。**更正（2026-10-21）**：此前所有 adepth 的 FID/IS 都是推理时 q=0（既不跳过也不加深）测出来的，作废。`b76a3ef` 让推理也按 checkpoint 的配额执行，300K 重评（本地评测文件，`outputs/ProMoE_TC_B_adepth/reeval_20261020/`）CFG 1.0 / 1.5 的 FID 为 q0p1 31.65 / 10.29、q0p2 31.97 / 10.40、q0p3 30.71 / 10.11。但采样时同一 batch 共用一个 timestep，配额会让每一步都恰好跳过 q、加深 q，而训练 batch 混合多个 t，学到的跳过/加深比例随 t 变化，所以仍不一致；`4d5957b` 加了按校准分数阈值推理，评测见 `outputs/ProMoE_TC_B_adepth/reeval_threshold_20261021/`：CFG 1.0 / 1.5 的 FID 为 q0p1 31.20 / 9.92、q0p2 31.56 / 9.96、q0p3 31.46 / 9.93。阈值推理与训练决策的一致率从 51–83% 升到 94–98%，算力基本对等的 q0p1、q0p2 两个 CFG 都变好；但它不保证算力与基线相等（q0p3 在 CFG 1.0 少算约 7%，FID 变差）。两套推理都没有明显超过基线。根本原因是训练时在整个 batch 里排序，跳过/加深只在混合 t 的整个 batch 上数量相等；推理时决策和训练一致、算力和基线相等，这两点没法同时满足。`f3793c1` 加了在每张图内部排序的 `depth_rank_scope: image`，可以同时满足这两点，需要从头训练。
> 4. **改进组四 · lossfree**（无损路由负载均衡，DeepSeek arXiv 2408.15664）—— ✅ 已实现 + 验证（`ProMoE_TC_B_lossfree`，扫 u ×3）；未提交（本次新增）
> 5. **当前任务 · 300K 门禁与四点组合**——对尚未判定的候选先执行 300K 门禁；已淘汰 `adepth_q0p2`、`expert_contra_param_cos` 和 `lossfree_u1e2_credit_control`，不再续训（`adepth_q0p2` 的淘汰依据是 q=0 推理的无效评测，见第 3 条更正）。四点组合只跑了 `H+R+O+P`，300K 门禁未通过（CFG 1.0 / 1.5 的 FID 为 31.19 / 10.07，基线为 30.86 / 9.73）；其余 9 个从未启动的组合臂（H、H+R、H+O、H+P、H+O+P、H+R+O、H+R+P，以及 `HO_norm`、`HROP_norm`）已于 2026-09-14 连同配置、脚本、队列和只给它们用的模型开关一起删除，组合方式待重新设计。
> 6. **当前任务 · EC 混合训练（2026-09-14）**——在 TC 训练中混入 Expert-Choice：系列一混合 TC/EC 路由对比损失，系列二把一定比例的 step 换成完整 EC step；共 11 个，每个 2 卡，按用户决定不设 300K 门禁、只在 500K 采样评测。见文末同名章节。
> 7. **工程改进 · 全局类中心（2026-09-14）**——路由对比损失的专家类中心改用整个 global batch 计算（各卡同步 token 之和与个数）；4 卡、与基线同设置，300K 和 500K 都评测、不自动停。见文末同名章节。
> 8. **当前任务 · 正则组合消融（2026-10-03）**——按用户新方案重做组合：每个组合臂默认开 global center，异构专家放最后；先做两两组合：LS-Reg + 专家参数正则、LS-Reg + 专家输出正则，各 4 臂（锚点 + 3 个 τ 扫描），每臂 2 卡；另有 LS-Reg 全局计数（2 卡）和专家输出正则全局 pooling（4 卡）两个独立研究。300K 和 500K 都评测、不设门禁。见文末同名章节。
>
> 运行时 slot 按实验批次保存在对应的 `scripts/_run_times/<date>/` 目录；当前 `q0p1` 300K 门禁使用 0--3 号卡。
> **四组共用约定**：均在 base `ProMoE_TC`（`models/models_ProMoE_TC.py`：两步路由 + 静态 `cluster_centers` + top-1 token-choice + shared expert + 路由 InfoNCE 对比损失）上做**自包含变体**（`models_ProMoE_TC_<variant>.py` + config 开关）；**uncond token 一律不受影响**；尽量 **step-0 与 base 前向逐比特一致**；默认各自**独立消融**、不叠加。运行时 slot 按实验批次保存在对应的 `scripts/_run_times/<date>/` 目录。

---

# 改进组一：DAG-fuse — shared↔conditional 单向融合（DAG-MoE 风格）

> **状态：已实现 + 验证 + 已 push**（commit `d61c125`/`015a8c5`/`f733c35`）。架构采用方案 (b)：新建自包含 `models/models_ProMoE_TC_dagfuse.py` + `fusion_arm` 开关。
> 验证：`py_compile` ✅ / import ✅ / 四向一致性 ✅ / 输出目录碰撞守卫 ✅ / **step-0 与 base `ProMoE_TC` 前向逐比特一致（none + 三臂 max|Δ|=0.0）** ✅ / 三臂 query-set 语义 ✅ / uncond 不受影响 ✅ / **codex 独立审查 NO FINDINGS** ✅。真实训练 smoke 待在训练服务器上跑。
> 本版只做核心三臂、不加额外旋钮/改动（见本章末「本版明确不做」）。

## 0. 背景与来源

- 灵感论文：**DAG-MoE: From Simple Mixture to Structural Aggregation in Mixture-of-Experts**（ICML 2026，arXiv 2606.01062）。核心：把 MoE 的"加权求和聚合"换成在被选专家间学一个 **DAG 做结构化聚合**；其轻量「DAG learning module」公式见论文 Eq 6–12，开源实现见 `github.com/JiaruiFeng/DAG-MoE` 的 `model/dag_moe/modeling_dagmoe.py::DAGLearningModule`。
- 关键经验（论文 Table 3）：**去门控的朴素 concat→MLP 混合反而比标准 MoE 更差**；起作用的是**门控/结构化**的形式。
- 基线：本仓库 `models/models_ProMoE_TC.py`（`SparseMoeBlock`），主线是 **top-1 路由**（`top_k=1`，`router_weight_mode=identity`），cond token 走原型路由、uncond token（label==1000）硬路由到 uncond 专家，shared 专家处理所有 token；当前块输出 = `routed加权和 (C) + shared (S)`。

## 1. 想法（与 DAG-MoE 的区别 = 创新点）

主线 top-1 时同一个 cond token 只有一个被选专家 → 在「被选专家之间」建 DAG 退化（K=1）。所以**不动 conditional 聚合**（动了也只是复刻 DAG-MoE、无新意），而是把 DAG-MoE 的「结构化聚合」迁移到**两个角色节点之间**：

- 节点 **C** = conditional/routed 专家聚合输出（**局部**信息）
- 节点 **S** = shared 专家输出（**全局**信息）

直觉：S 是全局/全集，C 是局部；局部应从全局拿参考来**补全自己**；而 S 本就是全集、未必需要回看 C。这只是假设，因此做**三臂方向性消融**。

## 2. 已锁定决策（decision log）

| 项 | 决定 |
|---|---|
| 主算子 | **忠实 K=2 DAG-MoE 边算子**（{C,S} 两节点）。FiLM（DiNeFu）**暂缓**。 |
| 跑哪些 | **3 个臂**：`cond_from_shared` / `shared_from_cond` / `bidirectional`。 |
| base 对照 | `ProMoE_TC_B`（`configs/004_ProMoE_B.yaml`）**已在另一台服务器跑过，不重跑**；三臂训练/采样超参**严格对齐它**以保证可比。 |
| timestep 条件化 | **本版不做**（`fusion_use_cond` 不实现）。理由：会把"方向"与"时间步门控"两个变量绑一起，破坏干净的方向对照；留作后续消融。 |
| 超参 | `d_g (fusion_dim)=64`、`L (fusion_num_iter)=1`、gate 激活 = **GELU(tanh)**（与本仓库 `MoeMLP` FFN 一致）。 |
| step-0 | up-proj 零初始化 ⇒ 块输出 = C+S，**与 base ProMoE_TC_B 严格等价**。 |
| 训练方式 | fresh（从零训练；不 warm-start base ckpt）。 |

## 3. 核心机制（精确规格）

对**仅 cond token**生效；uncond token 完全不受影响（保持原 `C+S`）。把每个 cond token 的两节点堆成 `X∈R^[N,2,d]`，`X[:,0]=C`、`X[:,1]=S`（N=batch 内 cond token 数，d=768）。

```
for l in range(L):                                  # L=1
    residual = X                                    # [N,2,d]
    Xn   = RMSNorm_l(X)                              # fp32 规约后 cast 回；[N,2,d]
    Xd   = down_l(Xn)                               # Linear d->d_g, no bias; [N,2,d_g]
    comb = combined_l(Xd)                           # Linear d_g->4*d_g, no bias; [N,2,4*d_g]
    g_src, g_tgt, v_src, v_tgt = comb.chunk(4, -1)  # 各 [N,2,d_g]
    # 因子化边：act(g_src[i]+g_tgt[j]) == σ(W_edge·concat(x_i,x_j)) 的 [W_s|W_t] 拆分（本实现 act=GELU-tanh）
    gate  = act(g_src.unsqueeze(-2) + g_tgt.unsqueeze(-3))   # [N,2(query i),2(key j),d_g]
    value =     v_src.unsqueeze(-2) + v_tgt.unsqueeze(-3)    # [N,2,2,d_g]
    msg   = gate * value                            # [N,2,2,d_g]
    agg   = msg.sum(dim=-2)                          # 对 key j 求和 -> [N,2,d_g]
    upd   = up_l(agg)                               # Linear d_g->d, no bias, 权重 ZERO-INIT; [N,2,d]
    X     = upd + residual                          # 模块内部残差 (Eq 11)
    # 臂限制（每次迭代都施加；key 集合恒为 {C,S}，含自环）：
    if   arm == "cond_from_shared":  X = stack([X[:,0],        residual[:,1]], 1)   # 只更新 C
    elif arm == "shared_from_cond":  X = stack([residual[:,0], X[:,1]       ], 1)   # 只更新 S
    # bidirectional: 保留 X（C、S 并行更新，各自读更新前的 {C,S}）
return X[:,0], X[:,1]                                # C_new, S_new
```

- **读出**（Eq 12, K=2）：cond token `out = C_new + S_new`；uncond token `out = C + S`（不进模块）。
- **三臂只差「更新哪个节点」(query 集合 Q)，key 集合恒为 {C,S}**，三臂参数完全相同 ⇒ 唯一实验变量是方向（iso-param 受控消融）。
- **act = GELU(tanh)**，与 `MoeMLP` 一致；**up-proj 权重 = 全 0**（仿 DAG-MoE `DAGLearningUpProjection`），down/combined 用默认初始化；RMSNorm.weight = 1。
- **dtype 流**：`_fuse_shared_cond` 把 cond 侧 C/S 先 `.float()`，故 **FusedRMSNorm 的规约与节点残差路径在 fp32**；但 **bf16 autocast 下 down/combined/up 的 matmul 与 `gate*value` 仍走 bf16**（autocast 覆盖输入 dtype），经残差 promote 回 fp32、末端 `.to(out_flat.dtype)` 写回。
- **step-0 证明**：up-proj=0 ⇒ 每次迭代 `upd=0` ⇒ `X=residual` 不变 ⇒ `C_new=C, S_new=S` ⇒ 块输出 = C+S，与 base 逐比特一致；base ckpt 可 `strict=False` 加载。
- **1/K 残差说明（重要纠正）**：DAG-MoE 的 `1/K·x`（Eq 6）是**块级**残差，作用是把层输入作为节点基底；在 ProMoE 里块级残差由 `DiTBlock`（`x = x + gate_mlp * x_mlp`）在 MoE 块**外部**处理，且这里节点是原始专家输出 C、S，**故 Eq 6 的 1/K 项结构上不适用、正确做法是省略**；只保留模块内部残差（Eq 11）。

**参数量**（d=768, d_g=64, L=1，每个 MoE 块）：RMSNorm 768 + down 49,152 + combined 16,384 + up 49,152 ≈ **0.115M/块**；DiT-B interleave → 6 个 MoE 块 → **≈0.69M**（约 B 模型的 0.5%）。三臂相同。
**计算开销**：每 cond token 两节点 ≈0.23M MAC，约为「routed MoeMLP + shared MoeMLP」的个位数 %，量级与论文 ~1.5%(L=1) 一致；只在 cond token（CFG 下约 90%）上付出。

## 4. 实现清单（file-by-file）

- [x] **模型**：新建 `models/models_ProMoE_TC_dagfuse.py`，作为 `models_ProMoE_TC.py` 的**自包含拷贝**（仿 `models_ProMoE_TC_anchor.py` / `_proto_choice.py` 模式）：
  - 新增 `FusedRMSNorm(d)`（fp32 规约，bf16-safe）与 `DAGFuseModule`（持 `L` 组 `down/combined/up` + `norms`，4 个 `nn.ModuleList`；**up-proj 列表命名 `fusion_up_projectors`** 以便 `utils.TrainingMonitor` 的 `*projectors` 规则自动挂梯度统计）。
  - `SparseMoeBlock.__init__` 读取 `fusion_arm`(默认 `"none"`)、`fusion_dim`(64)、`fusion_num_iter`(1)；`fusion_arm!="none"` 时建 `self.dag_fuse` 并 `assert use_shared_expert`。`cluster_centers/experts/shared_expert/_init_weights` 不变。
  - **插桩点**：`SparseMoeBlock.forward` 中，routed 循环算出 `final_output`(=C, [B,S,d]) 且 `shared_output=shared_expert(hidden_states)` 后，把 `final_output += shared_output`（约 195 行）替换为：展平 C、S 到 `[B*S,d]`；`out = C_flat + S_flat`；`cond_mask = (flat_labels != 1000)`；若 `fusion_arm!="none"` 且 cond 非空：gather `Cc,Sc` → `(Cc_new,Sc_new)=self.dag_fuse(Cc,Sc)` → `out_flat = out_flat.index_copy(0, cond_pos, fused)`（**非原地** `index_copy`）；reshape 回 `[B,S,d]`。**routing-contrastive 段与 `return final_output, loss` / `AddAuxiliaryLoss` 约定保持不变**；guard cond 数为 0 时跳过。**（已实现细节）** 该逻辑抽成 `_fuse_shared_cond` helper；cond 侧 `Cc,Sc` 先 `.float()`、`fused=(Cc_new+Sc_new).to(out_flat.dtype)` 回写；`none` 臂用**非原地** `final_output = final_output + shared_output`。
- [x] **注册**：`train.py` 加 `from models.models_ProMoE_TC_dagfuse import DiT as ProMoE_TC_dagfuse`，`model_dict["ProMoE_TC_B_dagfuse"] = (ProMoE_TC_dagfuse, "DiT_B_config")`（仿 anchor/proto_choice 模式；**实际落点** import `train.py:54`、model_dict 项 `train.py:89`）。`sample.py` 自动合并。
- [x] **配置**（从 `configs/004_ProMoE_B.yaml` 拷贝，超参严格对齐 base；只改 `model_name` 并在 `DiT_B_config.MoE_config` 加 `fusion_*`）：
  - `configs/004_ProMoE_B_dagfuse_condfromshared.yaml` → `fusion_arm: cond_from_shared`
  - `configs/004_ProMoE_B_dagfuse_sharedfromcond.yaml` → `fusion_arm: shared_from_cond`
  - `configs/004_ProMoE_B_dagfuse_bidirectional.yaml` → `fusion_arm: bidirectional`
  - 三者均 `model_name: "ProMoE_TC_B_dagfuse"`、`fusion_dim: 64`、`fusion_num_iter: 1`。
- [x] **脚本**（`scripts/template.sh` 模式，只改 `CONFIG`/`LOG`，训练入口 `train.py`）：`scripts/dagfuse/run_B_dagfuse_condfromshared_train_sample_eval.sh` 等 3 个。
- [x] **GPU slot**：对每个脚本 `scripts/_run_times/new_run.sh --script ... --gpus 4 --dry-run` 预览后写入（3 个 4-GPU slot，会自动 patch 各 YAML 的 `gpu_ids` 并生成 per-date wrapper）。

## 5. 验证

- [x] `python -m py_compile models/models_ProMoE_TC_dagfuse.py train.py`
- [x] `python scripts/check_output_dir.py --config <每个 yaml>`（强制输出目录碰撞守卫）
- [x] 四向一致性：`model_dict` ↔ `models/` ↔ `configs/` ↔ `scripts/`
- [x] **step-0 数值等价**：已验证 `fusion_arm="none"` **与三臂**在初始化时前向都与 base `ProMoE_TC_B` **逐比特一致（max|Δ|=0.0）**；另单测三臂 query-set 语义正确、uncond 不受影响。
- [ ] 短 smoke 训练（几十步不发散）；跑完清理 smoke 产物。**（唯一未完成项：本机无 GPU/promoe 环境，待训练服务器上跑。）**

## 5.5 交付物 / Delivered（改进组一实际产物）

- **模型**：`models/models_ProMoE_TC_dagfuse.py`（`FusedRMSNorm`、`DAGFuseModule`、`SparseMoeBlock._fuse_shared_cond`、`DiT.initialize_weights` 里 `_basic_init` 后重置 up-proj 零初始化）。
- **注册**：`train.py:54` import、`train.py:89` model_dict `"ProMoE_TC_B_dagfuse"`。
- **配置（3）**：`configs/004_ProMoE_B_dagfuse_{condfromshared,sharedfromcond,bidirectional}.yaml`。
- **脚本（3）**：`scripts/dagfuse/run_B_dagfuse_{condfromshared,sharedfromcond,bidirectional}_train_sample_eval.sh`。
- **Run-time slot（3，现于 `scripts/_run_times/2026_07_01/`；原 06_30 已并入今日 + 重编号以避开 lbcontra 撞号）+ 各自 `*-describe.txt`**：

  | slot | 臂 fusion_arm | gpu_ids | wrapper |
  |---|---|---|---|
  | 7.2 | cond_from_shared | [4,5,6,7] | `7.2-B_dagfuse_condfromshared.sh` |
  | 8.1 | shared_from_cond | [0,1,2,3] | `8.1-B_dagfuse_sharedfromcond.sh` |
  | 8.2 | bidirectional | [4,5,6,7] | `8.2-B_dagfuse_bidirectional.sh` |

- **启动（训练服务器上、tmux 内）**：
  ```bash
  tmux new-window -n dagfuse_cfs 'bash scripts/_run_times/2026_07_01/7.2-B_dagfuse_condfromshared.sh'
  tmux new-window -n dagfuse_sfc 'bash scripts/_run_times/2026_07_01/8.1-B_dagfuse_sharedfromcond.sh'
  tmux new-window -n dagfuse_bi  'bash scripts/_run_times/2026_07_01/8.2-B_dagfuse_bidirectional.sh'
  ```

## 6. 本版明确不做（推迟，仅记录，勿实现）

> 用户指示「先不加这些额外的改动」。以下都不写进代码/配置，留待三臂出信号后再单独评估：

- `fusion_operator=film`（AdaLN-Zero FiLM / DiNeFu 备选算子）。
- `fusion_use_cond`（把 `c=t_emb+y_emb` 注入融合门的 timestep 条件化，需一行 `DiTBlock` 改动）。
- `fusion_edge_tie`（`combined_proj` 4·d_g→2·d_g 的门控残差对照）。
- `fusion_gate_act=sigmoid` / `fusion_update_clamp`（bf16 逃生阀）。
- `fusion_detach_key`（方向纯度消融）。
- 任何额外的 base/对照配置（base 已在别处跑过）。

## 7. 风险提示（实现时留意）

- bf16：`gate*value` 是无界积，靠 RMSNorm 限输入 + up-proj 零初始化 + `max_grad_norm=0.5` 兜底；本算子**无 cos-sim/normalize+bmm**，不属于已记录的那类 loss 尖峰崩溃。头 ~10k 步看 `monitor/grad/fusion*`。（注：残差/RMSNorm 走 fp32，但投影与 `gate*value` 在 autocast 下仍 bf16，故此注意成立。）
- ckpt resume：新 `fusion_*` 参数是额外 key，加载 base 须 `strict=False`（本版 fresh 训练，主要影响后续若要 warm-start）。
- 公平性：三臂配置除 `fusion_arm` 外必须与 `configs/004_ProMoE_B.yaml` 完全一致（lr/batch/steps/data/sample 设置）。


---

# 改进组二：对比路由的负载均衡（Load-balance-aware routing contrastive loss）

> （改进组一 = 上文 DAG-fuse，已实现并验证。）本组**状态：已实现并验证（13-run 脚手架就绪 = 12 sweep + 1 `soft_only` 归因对照）；未提交、未训练**。实现 = 自包含 `models/models_ProMoE_TC_lbcontra.py`（**无新参数**，只改 `compute_routing_contrastive_loss`；`lb_contra_mode ∈ {none, soft_only, reweight, logit_adjust, balance_term}`）+ 注册 `train.py:55/91` + 13 config/script/slot（`scripts/_run_times/2026_07_01/` slot 1.1–7.1）+ 13 describe.txt。`soft_only`（软均值全 K InfoNCE、无调制，= `balance_term` 且 λ=0）作对照，把"硬→软均值"与"均衡调制"两个变量拆开归因。验证：前向与 base 逐比特一致（无新参、strict 兼容）、`none`==base 硬均值损失精确相等、三软模式可微且梯度到 `cluster_centers`、`balance_term` 均匀处最小、**codex NO FINDINGS**。锁定决策：count=per-GPU 局部/per-batch、纳入全部 K 簇（软分配均值）、**τ_route 首轮固定 0.07**（`lb_route_tau` 是 config 旋钮；观察：init 时软 InfoNCE 近乎 0、a/b 早期信号弱 → 若 a/b 明显弱于 c 再单独扫 τ_route）。目标：把 `models/models_ProMoE_TC.py` 的路由对比损失从"只管路由准确"升级为"同时考虑负载均衡"。

## 背景与问题

现状 `SparseMoeBlock.compute_routing_contrastive_loss`：对每个**非空** prototype i，取分到它的 cond token embedding 的**均值** `mean_i`；设 M = 非空簇数（≤ K=12），构 M×M 相似度矩阵 `sim[i,j]=cos(center_i, mean_j)`，`labels=arange`，逐行 `cross_entropy`（对角为正样本），对 M 行**等权平均**。这是个 InfoNCE，只驱动"每个 center 与自己簇均值最像" = **路由准确**。

- **问题1（均值丢 count）**：分到 1 个 vs 1000 个 token 的簇都只贡献一个 `mean` 向量、占一行、等权 —— loss 对"谁拿了多少 token"完全无感。
- **问题2（对负载零约束）**：该辅助损失不含任何均衡项，且配置 `load_balance_loss_coef=0`，没有其它均衡来源。
- 空簇当前被直接跳过、零惩罚 —— "欠载/没人选"这一头也没人管。

## 方向陷阱（实现时必须守住）

直接"给过载行的 CE **加大**权重"会**适得其反**：上调过载簇 CE → 其 `center_i` 被更强地拉向那一大堆 token 的均值、并与他簇推得更开 → 该簇更专一/更有吸引力 → 下一步抓更多 token → **更过载**。所以"惩罚过载"必须落在**降低过载簇吸引力 / 抬高欠载簇牵引**的方向上。
另：硬路由 `topk` 不可导，对比损失并不直接改"这一步的分配"，而是**塑造 prototype 与 token embedding**，跨步间接影响后续的 cos-sim 路由 —— 故方向必须对，否则朝错误方向塑造 prototype。

## 三个消融臂（用户认可，均作为 ablation 尝试；`n_i` = 分到 prototype i 的 cond token 数，`N=Σ n_i`；**默认 top_k=1（base 配置）**——top_k>1 时现有 `.any(dim=1)` 会把一个 token 计进多个簇、`Σn_i≠N_cond`，需改成 dispatch 分数）

- **臂 a — count 反比重加权 CE**：`loss = Σ_i w_i · CE_i`，`w_i` 随 `n_i` **递减**（欠载簇权重大、过载簇权重小，如 `w_i ∝ 1/n_i` 归一化），让欠载簇 center 获得更多牵引去"抢" token。注意方向：是**欠载加权**而非过载加权（见上"方向陷阱"）。
- **臂 b — balanced-softmax / logit 调整**：把 `n_i` 当"频率偏置"注入 CE —— 在候选列 j 上 **加 `log(n_j)`**（balanced-softmax 方向；**是加不是减**——减 `log(n)` 会落进上面的"方向陷阱"），减小对过载簇的对角特化压力。最贴合"把 count 融入 cross entropy"的表述。**（注意：`n_j` 并非严格类别频率，见"实现细节"caveat。）**
- **臂 c — 额外 count 驱动均衡项**：在 contrastive loss 上**加**一个显式均衡惩罚，如 Herfindahl `Σ (n_i/N)²`（均匀时最小）或 Switch 式 `Σ f_i·P_i`。**⚠ Switch 式基线里已实现**：`models_ProMoE_TC.py:135-155` 的 `load_balance_loss=(Pi·fi).sum()·α` 正是 `Σ f_i·P_i`，只是 `α=load_balance_loss_coef=0` 关着 → 臂 c 很大程度 = **重开/调这条现成损失**（唯 Herfindahl 才算真新增项）。

## 待定（设计阶段拍板）

- 三臂的精确公式：`w_i` 的具体形式与归一化；logit 偏置的确切位置（对角 vs 列）与系数；均衡项的形式与权重。
- 空簇/欠载处理 + count 数值稳定（`1/n_i`、`log n_i` 加 eps）+ count 统计口径 → 统一见下"实现细节·横切"一节（此处不重复）。
- 与改进组一（dagfuse）是否正交、可否叠加 —— 默认先各自独立消融。
- step-0 行为：本组只改辅助 loss 的形式（不改前向路径），通常 step-0 前向不变；需确认不引入早期不稳定。
- 实现方式：沿用改进组一的架构决策（自包含变体文件 + 开关）还是配置驱动 flag —— 留到设计阶段定。

## 实现细节（关键设计点，推荐默认 + 待确认）

**统一判断（可微性在三方案里性质不同）**：区别在于 count 是"被求导的对象"还是"detach 的调制量"。
- **a / b：count 只当 detached 的权重 / 偏置，不需要 STE**。CE 对 `sim_matrix`（→ centers、token means）本就可导，`n_i` 只是常数权重（a）/常数 logit 偏置（b），梯度照常从 cos-sim 流回 prototype 与 embedding。
- **c：count 本身进了 loss（`Σ(n_i/N)²`），才真正不可微**（`n_i` 来自 `topk` 硬 argmax，整数常数，梯度断）。

**方案 c —— 可微化（STE 往往不必要）**：
- **推荐默认 = Switch 式**（`aux = α·K·Σ_i f_i·P_i` 的思路）：定义每 token 软分配 `q_t = softmax(cos(token_t, centers)/τ_route)`（K 维），`P_i = mean_t q_t[i]`（可导），`f_i = n_i/N`（detach）；均衡项 `= K·Σ_i f_i·P_i`，梯度只走 `P_i`，STE-free。
- **备选 = 软 Herfindahl**：软 count `ñ_i = Σ_t q_t[i]`，均衡项 `= Σ_i (ñ_i/N)²`，同样可导、贴合原始 `Σ(n_i/N)²`。
- **fallback = STE**（硬前向 + 软反向），非首选。
- 注意：router 现为 `router_weight_mode: identity`（裸 cos-sim），软分配需额外定义 `softmax(cos_sim/τ_route)`，多一个 `τ_route`（可复用 `routing_contrastive_temperature` 或单设）。
- **⚠ 已存在实现**：Switch 式 `Σ f_i·P_i` = `models_ProMoE_TC.py:135-155` 的 `load_balance_loss`（`α=load_balance_loss_coef=0` 关着），且它对 identity 路由已用 `scores_for_aux=F.softmax(cond_weights)`（τ=1）算 `Pi`——**这正好回答 `τ_route` 从哪来**（复用它，别另造）。臂 c 首选 = "复用/打开这条现成损失"而非从零写。
- **⚠ 梯度冲突**：均衡项把 `P_i` 推向均匀（去特化），InfoNCE 同时把同一组 `cluster_centers/embedding` 推向高准确度（锐化）——**同一批参数上方向相反**，需给均衡项一个小相对权重并观察是否打架。
- **⚠ proxy 失配**：真实路由是 identity 硬 top-k（不过 softmax），`P_i=softmax(cos/τ_route)` 只是软代理；正则一个路由实际不用的分布未必真能均衡硬分配 —— 尽量让 `f_i/P_i` 取自与 `load_balance_loss` 相同的 `scores_for_aux`。

**方案 b —— 偏置超参**：
- **形式**：候选列 j 上 **加** `logits[i,j] += τ_adj·log(n_j+ε)`（logit-adjustment / balanced-softmax 方向）。
- **⚠ 类别错配 caveat**：本 InfoNCE 是**双射匹配**（M×M、`labels=arange`，每列恰是某一行的唯一正样本）→ CE 的标签先验**本就均匀**；`n_j` 是"簇大小/特征可靠度"、**并非类别频率 `P(y=j)`**。故 Ren-2020 的"免超参 Bayes 一致"保证**不能直接套用**——这里是把 count 当经验偏置，`τ_adj` 应视为**要扫的超参**（`{0.5,1,2}`），而非"恒 1 免调"。
- **⚠ 温度耦合**：喂给 CE 的是 `sim/τ`（`τ=0.07`）→ `sim∈[-1,1]` 放大到 `logits∈[±14]`，而 `log(n_j)` 只有几个单位 → `+log(n_j)` 加在 `/τ` **之后**是被 τ 稀释的弱修正。要么把偏置加在 `sim` 上（`/τ` **之前**），要么用 `τ_adj` 显式调强度。
- **⚠ 方向只是"可能对"**：抬高高频列 logit → 对角特化压力变小（利均衡）；**但**同时放大其它 center 对该高频列 `mean_j` 的**离对角排斥**（反均衡的抵消项）。净效果**存疑、需实测**，勿当"已证明正确"。
- **稳定**：`log(n_j + ε)` 或 `log(n_j + 1)`，防空簇 `n_j=0` 爆 `-inf`。

**方案 a —— `w_i` 形式**：`w_i ∝ 1/n_i`（或更柔和的 `1/√n_i`、`1/log(1+n_i)`），detach，且**归一化**（如 `Σ w_i = M`，保总损失尺度不变，否则偷偷改变有效 lr）。方向是**欠载加权**（见"方向陷阱"），STE-free。

**三方案共用的横切细节（这些定了才能公平消融）**：
- **count 统计口径**：`n_i` 是 per-batch、DDP 下为 **per-GPU 局部**。待拍：是否 `all_reduce` 成**全局** count；是否对 `n_i` 做 **EMA** 平滑（per-batch count 抖动大，structured-batch 时尤甚）。
- **空簇 / 欠载这一头**：现状 `compute_routing_contrastive_loss` **跳过空簇、零牵引**；只压过载则只治一头。a/b 要覆盖需把全部 K 簇纳入（不跳过空簇 + ε 平滑）；c 用软 count 天然覆盖。待拍：是否取消"跳过空簇"。
- **数值稳定**：`1/n_i`、`log(n_i)` 均需 eps / 平滑（`n_i=0`）。
- **均衡强度 / 量级**：c 是"加一项"，需相对 `routing_contrastive_lam=1` 的权重；a/b 强度藏在 `w_i` 尺度 / `τ_adj`。三者都要确认与现有对比损失的相对量级。

**待你确认的默认**：a/b 不用 STE（count 当 detached 调制）；c 默认软 count / Switch 式，STE 仅 fallback；b 用 balanced-softmax 免超参，需旋钮时退 logit-adjustment 扫 `τ_adj`。`count` 口径（局部/全局/EMA）与是否纳入空簇，留设计阶段先定并对全部臂统一。


---

# 改进组三：自适应 FFN 深度 —— 按 token 难度跳过/加深（token-adaptive FFN depth，MoD 式）

> 本组**状态：fixed_q v1 已实现 + 验证；未提交、未训练**。实现 = 自包含 `models/models_ProMoE_TC_adepth.py`（`SparseMoeBlock` + `depth_gate=Linear(d,1)` + `deepen_gain` 零初始化 + step buffer）+ 注册 `train.py:56/93` + 4 config（扫 `depth_q∈{0.1,0.2,0.3,0.4}`）+ 4 script/slot（`2026_07_01/` 9.1/9.2/10.1/10.2）+ 4 describe.txt。验证：**step-0 前向逐比特 = base（max|Δ|=0.0）**、**算力守恒（routed rows 256==256）**、梯度到 depth_gate/deepen_gain/experts/cluster_centers、q>0 生效、**codex NO FINDINGS**；自测抓到并修了"s 全等时 topk 重叠→不守恒"的真 bug（改用单次 argsort disjoint 切片）。**dynamic_reg = v2 未做**（待 count-tying 防坍缩修正）。目标：每个 block 对每个 cond token 用一个轻量 **linear 门控**判断它"该走几次 FFN"——简单 token **跳过**、难 token **加深（走 2 次）**，把跳过省下的算力**再分配**给难 token，**总算力守恒**（方案 b）。

## 1. 背景与思想

- 定位：**Mixture-of-Depths（MoD，DeepMind 2024）** 特化到 ProMoE 的 **cond-token routed-expert FFN** 路径；亦近 adaptive computation / early-exit / token pruning。
- 每个 block、每个 cond token：linear 门控输出**单个"难度分" `s_t`**；按 `s_t` 把 cond token 分三档（**方案 (b)，算力守恒**）：
  - **skip**（最易）→ 0 次 FFN，走残差；
  - **normal**（中间）→ 1 次（照常）；
  - **deepen**（最难）→ 2 次（第二次对**更新后的表示**再走**同一个 top-1 routed expert**）。
- 直觉：简单 token 不需要那么多 FFN，省下的算力给难 token。

## 2. 锁定决策（已与用户确认）

| 项 | 决定 |
|---|---|
| 额外 FFN 形态 | **加深**（第二次走同一 top-1 expert），**不加宽**（避免 top-K>1 路由大改） |
| shared expert | **不动**（照常处理所有 token） |
| uncond token | **不受影响** |
| 守恒 | **`#deepen == #skip == k`**，每步耦合 → `k·0 + (1−2k/N)·1 + k·2 = N` 恒等 |
| step-0 | init **人人恰好 1 次 FFN**（deepen 第二次**零初始化** + 初始不跳）→ 与 base 前向逐比特一致 |

## 3. 分配机制（关键：logits 只用来「排序」，不是 per-token argmax）

**门控输出单个标量 `s_t`**（不是 3 类 argmax——per-token argmax 会让 skip/deepen 数量失控、破坏守恒）。按 `s_t` 在 block 的 cond-token 池里**排序**：top-k → deepen，bottom-k → skip，中间 → normal。**`s_t` 决定"谁"，`k` 决定"多少个"。** 两种 `alloc_mode`（config 开关）：

- **`fixed_q`（稳，v1 兜底）**：固定配额 `q`，top-q/bottom-q。`q·0+(1−2q)·1+q·2=N` 按构造守恒。`q∈(0,0.5)`，`q=0` 退回 base。GPU 友好（静态形状）。
- **`dynamic_reg`（贴用户直觉，v2）**：`k` **动态 = 门控预测的跳过数**，deepen 耦合到同一个 `k`。⚠ **无约束会坍缩**（常见 `k→0` 退回 base：跳任何 token 都略伤 MSE，而"腾算力"的正向梯度信号很弱）→ **必须加软"目标率"正则**（惩罚 `|平均 skip 率 − 目标|`，或 Switch 式占用辅助 loss）锚住 `k`；目标率可从 0 退火上升（顺便满足 step-0）。变长 dispatch（像 MoE 变负载），GPU 可做但不如 `fixed_q` 高效。

## 4. 门控如何学 + step-0

- `s_t` **端到端学出来**（不是预先标注难度）：deepen 第二次 FFN 贡献用 `sigmoid(s_t)` 门控加权，梯度回流——**加深确有用则分被推高**，排序自然把有用的送 top-k（MoD 机制）。top-k/阈值不可导 → 用门控权重乘贡献使可导，必要时加辅助 loss。
- **step-0 逐比特一致**：deepen 第二次 FFN **零初始化**（初始贡献=0）+ 初始 `q`（或目标率）=0（不跳）→ 人人恰好 1 次 FFN = base；之后 `q`/门控渐学，才真正"跳易 / 加难"。

## 5. 待定（设计阶段拍板）

- **排序池**：逐图（每图内排 cond token）vs 批展平（EC-BC 式）—— 倾向逐图更稳。
- `fixed_q` 的 `q` 初值（如 0.25）；`dynamic_reg` 的目标率与退火曲线。
- deepen 第二次是"同一 expert 权重原样再走一遍"（纯加深、零新参数）还是带一个独立小投影（零初始化）；两者 step-0 都要求初始贡献=0。
- 架构 = 自包含变体文件 `models/models_ProMoE_TC_<name>.py` + `alloc_mode`/`q`/`target_rate` 等开关（同前两组约定）；是否与组一/组二叠加 —— 默认先独立。
- 可训练性 & 稳定性细节（软门控 vs straight-through、正则权重）留实现时定。


---

# 改进组四：无损路由负载均衡（Loss-Free Balancing，DeepSeek arXiv 2408.15664）

> 本组**状态：已实现 + 验证；未提交、未训练**。实现 = 自包含 `models/models_ProMoE_TC_lossfree.py`（**无新可训练参数**，只改 `compute_router` + 一个 `expert_bias` buffer）+ 注册 `train.py:57/95` + 3 config（扫 `bias_update_rate u∈{1e-4,1e-3,1e-2}`）+ 3 script/slot（`2026_07_01/` 11.1/11.2/12.1）+ 3 describe.txt。

## 1. 背景与思想
- 论文核心：为均衡用**辅助损失**（Switch 式）会注入**干扰梯度**、伤性能（"小 α 不均衡 / 大 α 伤性能"两难）。**Loss-Free** 不用辅助损失：给每个专家一个**偏置 `b_i`**，加到门控分上、**只用于 top-K 选择**；输出权重用**无偏置分** → **零干扰梯度**。
- `b_i` 每 batch 后按负载**非梯度更新**：`b_i += u·sign(c̄ − c_i)`（欠载抬、过载压）。论文消融：**sign > 幅度**、**加法 > 乘法**、`u=1e-3` 最佳、用历史负载避因果泄漏、sigmoid 门 > softmax。效果 MaxVio 0.5~0.72 → ~0.04，且 ppl 更低。

## 2. 锁定决策（已与用户确认）
| 项 | 决定 |
|---|---|
| 偏置作用 | 加在 cond 的 **identity cos-sim 选择分**上，**只影响 top-1 选择**；输出权重用无偏置 cos-sim |
| 更新规则 | **仅 sign**（论文默认）；加法偏置 |
| count 口径 | **全局 all_reduce**（跨卡一致 + 全局负载；无条件调用避 DDP 死锁） |
| u 扫描 | `{1e-4, 1e-3, 1e-2}` ×3 run |
| 对比损失 | **保留不变**（均衡与"路由准确"正交，这是相对改进组二的干净之处） |
| uncond / step-0 | uncond 不受影响；`b_i` buffer 初始 0 ⇒ step-0 前向逐比特 = base，**零新可训练参数** |

## 3. 验证（已过）
- **step-0 前向 = base 逐比特一致**（`use_lossfree_bias` False/True，eval，max|Δ|=0.0）；额外 key 仅 `expert_bias`。
- **零干扰梯度**：`expert_bias.requires_grad=False`、`.grad=None`；主梯度到 cluster_centers/experts/input 正常。
- **偏置更新方向**：过载 → 降、欠载 → 升。
- **均衡有效**：MaxVio 0.219 →（u=1e-3~1e-2）0.125，明显低于固定无偏置基线；u 过大（0.05/0.2）后期震荡/坍缩（复现论文结论）。

## 4. 待定 / 后续
- 若某个 u 明显更好，可细扫 u。
- 与改进组二（lbcontra）**互斥/对比**：两者都解"负载均衡"——组二用辅助 loss（有干扰梯度），组四用无损偏置（零干扰）；跑完可直接对比谁的均衡/FID 更好。
- 是否要"偏置作用在 softmax 分"的变体（论文说更难调）、或 EMA 平滑 count —— 暂不做。

---

# 四点组合实验（H/R/O/P）：只跑了 HROP

> **状态（2026-09-14）**：组合方式待重新设计。原计划的 8 臂组合矩阵和后来补的两个 `_norm` 臂里，只启动了 `H+R+O+P`；其余 9 个臂从未启动，已连同配置、脚本、队列，以及只有这些臂或从未启动的草稿才用到的模型开关（归一化输出视角、cosine/联合签名、按宽度加权的 capacity LS-Reg）一起删除。原计划在矩阵之后做的 `H-Rcap` 系列依赖已删除的 capacity LS-Reg 代码，也不再保留。

`H+R+O+P` 使用 `configs/004_ProMoE_B_capacity_combo_HROP.yaml`，seed 0、全局 batch 256、从 step 0 训练，四个训练期改动同时打开，推理计算量不变：

- **H**：routed experts 的中间宽度按 1x--3x 线性排列并向下取整，B 规模下为 `[768, 907, 1047, 1186, 1326, 1466, 1605, 1745, 1885, 2024, 2164, 2304]`，平均宽度与 Base 基本一致。
- **R**：历史 token-count diagonal LS-Reg（强度 0.05，EMA β=0.9），只改路由对比损失。
- **O**：六个 MoE block 上，专家输出池化向量两两做 `exp(-L2/0.5)` 排斥，系数 0.5。
- **P**：第 4 个 block（索引 3）上，宽度无关的参数签名两两做 `exp(-L2/0.7)` 排斥，系数 0.5。

300K 结果：CFG 1.0 / 1.5 的 FID 为 31.19 / 10.07，没有超过基线的 30.86 / 9.73，按门禁规则放弃，不续训 500K。


# 2026-08-31 DINO 指导路由实验：技术说明

本节记录 2026-08-31 实际跑过的两组实验：`B_dino_route_uncertainty_s0` 和
`B_dino_route_shuffled_s0`。它们的目标不是把 DINO 当作一个新的图像表征损失，
而是检验一个更窄的问题：**DINO 估计出的“类别难度”能不能帮助 MoE 把 token
分给更合适、并且当前比较空闲的专家。** 因此 DINO 只参与路由，不能把这两组实验
称为 REPA。这里的配置没有开启 `confidence_gate`；9 月后来出现的
`margin_gate`/v2 变体是另外的实验，不能把它们的机制或结果倒灌到本节。

## 1. 先离线得到每个类别的一个数字

代码在 `preprocess/build_dino_route_table.py`，输出表是
`/home/dev/imagenet-1k/dino_route_table_s8.npz`。处理流程如下：

1. ImageNet 的 1000 个类别各取按文件名排序后的前 8 个预先算好的 VAE latent（来自
   `/home/dev/imagenet-1k/sd-vae-ft-mse_Latents_256img_npz`）。
2. 用 SD-VAE 把 latent 解码成 256×256 图像，按 DINO 的 ImageNet 均值/方差归一化
   并缩放到 DINOv2 ViT-B/14 的输入尺寸，再提取 patch feature。把一张图的所有
   patch 求平均并做 L2 归一化，得到这张图的一个 DINO 向量。
3. 对同一类别的 8 个向量求中心 `e_c`，并计算两种不确定性：
   - 类内不稳定程度：`v_c = 1 - mean(image_feature · e_c)`；
   - 类别间难分程度：先找 `e_c` 最相近的两个其他类别，记它们的相似度差为
     `margin_c`。
4. 把两项分别做 0--1 归一化，得到最终类别数字：

   `u_c = 0.5 * (1 - minmax(margin_c)) + 0.5 * minmax(v_c)`，再截断到 `[0, 1]`。

   `u_c` 越大，表示该类别在 DINO 空间里越不稳定或越容易和别的类别混淆。
   训练时只需要这 1000 个数字，不需要保存或传入 DINO 特征。

### 当时版本的限制

8 月 31 日使用的是表版本 v1。v1 的代码先把 latent 的 mode 乘以 `0.18215`，
然后直接调用 `vae.decode()`；而正确做法应当是把已经缩放到扩散模型空间的 latent
再除以 `0.18215` 后解码。也就是说，v1 让 DINO 看到的图像尺度不对。现在的
`build_dino_route_table.py` 已改成正确的解码规则，并生成独立的 v2 表，不能用 v2
表冒充当时的实验。

## 2. 训练时怎样改变 MoE 路由

实现位于 `models/models_ProMoE_TC_dino_route.py`，它先完整建立基础
`ProMoE_TC`，再把每个 routed MoE block 换成带有下面逻辑的 block。B 规模的 DiT 深度
是 12，`interleave=true` 因而其中 6 个 block 是 MoE；每个这样的 block 独立维护
自己的 12 个 routed experts、一个 unconditional expert 和一份负载 EMA。没有新增
可训练参数；类别数字和负载统计都是 checkpoint 里的 buffer。

对一个条件 token，基础路由先计算它和 12 个 routed expert 原型的余弦分数：

`q_i = cosine(token_hidden, cluster_center_i)`。

随后统计本批次每个专家收到的条件 token 数。多卡训练时先 `all_reduce` 汇总，再用
指数移动平均保存历史负载：

`L_i <- 0.99 * L_i + 0.01 * count_i`。

根据历史负载给专家一个偏好：

`p_i = (mean(L) - L_i) / (mean(L) + 1e-6)`。

所以较空闲的专家得到正值，较拥挤的专家得到负值。这个偏好先经过 2000 次更新的
warm-up，再乘 `strength=0.08`，最后限制在 `[-0.20, 0.20]`。对类别 `c` 的 token，
真正加到路由分数上的偏置是：

`b_{c,i} = u_c * p_i`，

最终用来选专家的分数为：

`selection_score_{c,i} = q_i + b_{c,i}`。

每次路由先读取**上一批**留下的 `L_i` 来选专家，选完以后才用当前批次的计数更新
EMA，因此没有把当前批次的答案直接拿来影响当前批次。并且在这次参数下
`p_i` 先被限制在 `[-1, 1]`、再乘 `0.08`，所以实际的 `|b_{c,i}|` 不会超过
`0.08`；`0.20` 只是更宽的最后一道上限，并未成为本次实验的主约束。

配置中的 `top_k=1`，所以只选一个 routed expert。**关键细节是：**选谁使用加过
偏置的分数，但被选专家的输出权重仍从原来的 `q_i` 取得，没有用 `q_i+b_{c,i}`
去放大专家输出。这样实验测的是“改变 assignment 是否有用”，而不是通过增大输出
尺度取得表面收益。

类别为 1000 的 unconditional token 仍然直接走专门的 unconditional expert，不使用
DINO 数字。shared expert 仍照常处理全部 token；原有 routing contrastive loss 也
保留（`lam=1`、temperature `0.07`），但不使用额外的 load-balance auxiliary loss。
偏置和 EMA 更新都不参与反向传播；负载统计是训练期的无梯度状态，并在 checkpoint
中保存，以便采样时复现训练结束时的路由状态。虽然 DINO 偏置本身没有梯度，但它
会直接改变 top-1 assignment：不同 token 会被 dispatch 到不同 routed expert，因而
改变哪些专家参数参与这一步的前向和反向更新；同时，改变后的 assignment 还会被
原有 routing contrastive loss 当作分组标签。也就是说，DINO 的作用不是只改一个
损失标签，而是同时改变专家路径和路由对比学习的分组。

## 3. 两个实验怎样构成对照

两组使用完全相同的基础模型和训练设置：seed 0、全局 batch 256、12 个 routed
experts、shared expert、identity cosine routing、从 step 0 训练到 500K；在 300K
和 500K 分别用 CFG 1.0/1.5、每项 50K 张图评估。

正确对应版本占用 GPU 4--7，打乱对照占用 GPU 0--3。配置中的
`resume_checkpoint: True` 只是让第二阶段接着同一条 300K 轨迹跑到 500K；第一阶段
输出目录为空，日志确认两组都从 step 0 fresh 开始。

- `B_dino_route_uncertainty_s0`：类别 `c` 使用它自己的 `u_c`（`mapping: correct`）。
- `B_dino_route_shuffled_s0`：用固定 seed `20260831` 打乱 1000 个 `u_c` 与类别的
  对应关系（`mapping: shuffled`）。它保留数字的整体分布和计算量，只破坏语义对应，
  因而是检验“真正的 DINO 类别信息”是否有用的控制组。

结果表中的四个评测点为：

| 实验 | 300K CFG1.0 | 300K CFG1.5 | 500K CFG1.0 | 500K CFG1.5 |
|---|---:|---:|---:|---:|
| shuffled | 30.84 / 47.70 | 9.82 / 119.15 | 24.51 / 60.31 | 6.34 / 153.95 |
| correct | 31.10 / 47.74 | 10.01 / 117.95 | 24.73 / 59.60 | 6.48 / 152.12 |

每格是 `FID / IS`。四个点的 FID 中，correct 都比 shuffled 更差；IS 只有 300K
CFG1.0 略高，其余三个点都更低。再加上两组都使用了上面所说的 v1 解码错误，所以
这批结果只能作为历史配对对照，不能据此声称
“DINO 已经改善了 MoE 路由”，也不能严谨地声称“正确 DINO 信息一定无效”。若要
继续研究，必须用修正后的 v2 表让 correct 和 shuffled 都从零训练至少 300K，并
同时报告路由改变比例、路由 margin、负载熵和专家使用率。

## 4. 它和 REPA 的根本区别

- REPA：训练过程中提取 teacher 的特征，把 DiT hidden 和 teacher feature 做
  cosine/MSE 对齐；teacher 信号直接改变 backbone 表征学习。
- 这两组 DINO 路由：DINO 只在训练前离线产生每类一个数字；训练中不提取 DINO
  feature，不计算 DINO--DiT 对齐损失，也没有 DINO 梯度。这个数字只和 MoE 的
  专家负载统计相乘，改变 top-1 expert assignment。

因此它属于“外部语义统计辅助 MoE 路由/负载均衡”的尝试，而不是“借 DINO 做
表征对齐”。

---

# EC 混合训练：在 TC 训练中混入 Expert-Choice（2026-09-14）

> **状态**：代码、配置和脚本已写好，由用户手动启动。模型 `models/models_ProMoE_TC_ecmix.py`，配置 `configs/004_ProMoE_B_ecmix_*.yaml`，运行脚本 `scripts/ecmix/`，启动脚本 `scripts/_run_times/2026_09_14/`。

**动机**：TC 路由下各专家分到的 token 不均匀，可能拖累效果；EC 按构造均衡，但全程 EC 在本项目里比 TC 差（`B_ec_bc_hetero` 300K CFG 1.0 FID 32.66，对应的 TC 异构专家为 29.40）。所以只在训练时混入 EC，推理仍是纯 TC。

| 系列 | 实验 | 做法 |
|---|---|---|
| 一：只改 loss | `loss_w0p05` / `w0p10` / `w0p25` / `w0p50` / `w1p00` | 每步 TC 路由；路由对比损失 = (1−w)·TC loss + w·EC loss |
| 一 | `loss_cos0p50` | w 从 0.5 余弦退火，500K 降到 0（300K 时约 0.17） |
| 二：整步替换 | `step_p0p05` / `p0p10` / `p0p25` / `p0p50` | 比例 p 的 step 是完整 EC step（EC-BC 路由 + EC 对比损失），其余是原版 TC step |
| 二 | `step_cos0p50` | p 从 0.5 余弦退火，500K 降到 0 |

- **不改会议版模型、少耦合**：只有 MoE block 继承会议版 `models_ProMoE_TC.SparseMoeBlock`（构造、TC 路由、TC 前向和 TC 对比损失原样复用），DiT、DiTBlock 在新文件里单独写出；比例为 0 时与会议版逐位一致（由 `models/test_models_ProMoE_TC_ecmix.py` 验证）。
- **EC 的挑法**与 `models_ProMoE_EC_batch_choice.py` 相同：每张卡的 batch 内，每个专家挑 cos-sim 最高的 T/12 个 cond token；EC 对比损失是原型对 12 个专家均值的 InfoNCE。负样本是其他专家的均值，这是和 `proto_choice`（负样本是单个 token，历史结果明显变差）的关键区别。
- **EC step 的位置**由 step 号确定：固定比例严格均匀（5% = 每 20 步 1 步），余弦退火按比例的积分均匀排开；所有卡和续训都一致。
- **训练设置**对齐 `configs/004_ProMoE_B.yaml`（batch 256、lr 1e-4、501K 步），但每个实验 2 卡（每卡 128 张图），不能直接和 4 卡的基线比；2 卡 baseline 以后再定。
- **评测**：按用户决定，这批实验不设 300K 门禁、不做 300K 评测，只在 500K 采样评测；300K checkpoint 保留。
- **日志**：`ecmix_ratio`、`ecmix_ec_step`、按 TC 分配算的负载 CV / 最大份额 / 活跃专家数、两种对比损失。

---

# 工程改进 · 全局类中心：路由对比损失的类中心用整个 global batch 计算（2026-09-14）

> **状态**：代码、配置和脚本已写好，由用户手动启动。模型 `models/models_ProMoE_TC_global_center.py`，配置 `configs/004_ProMoE_B_global_center.yaml`，运行脚本 `scripts/global_center/`，启动脚本在 `scripts/_run_times/2026_09_14/`。

**问题**：会议版路由对比损失在每张卡上各自算"分到专家 j 的 token 平均"作为类中心，每张卡的类中心不同、冷门专家尤其不稳，而且结果随卡数变化（同样 global batch，2 卡和 4 卡算出的类中心不一样）。

**做法**（作为工程改进单独消融，不改会议版文件）：
- 前向时每个专家同步两样数值：本卡分到的 token 之和、token 个数；所有卡用同一组全局类中心，算出同一个对比损失。
- 不跨进程传梯度：别的卡的部分只是数值。
- 本卡 token 那一侧的梯度乘以卡数：每张卡算的是同一个损失，但每个 token 只在自己那张卡上拿到梯度，DDP 又会把梯度除以卡数；乘以卡数后，DDP 平均的结果等于"整个 global batch 算一次损失"。原型那一侧各卡梯度相同，不乘。
- 路由、前向、评测和采样都不变；单卡时与会议版逐位一致。
- `models/test_models_ProMoE_TC_global_center.py` 用 3 个 gloo 进程验证：各卡损失相同，按 DDP 平均后的 token 和原型梯度与整批直接计算一致。

**实验**：4 卡、seed 0，数据顺序固定 seed 0，只差类中心的算法，300K 可直接与基线的 30.86 / 9.73 比；按用户决定 300K 和 500K 都评测，300K 结果不触发停止。

---

# 正则组合消融（2026-10-03）

> **状态**：代码、测试、配置和脚本已写好，未启动。模型 `models/models_ProMoE_TC_regcombo.py`（测试 `models/test_models_ProMoE_TC_regcombo.py`），配置 `configs/004_ProMoE_B_regcombo_*.yaml`，运行脚本 `scripts/regcombo/`，启动脚本与命令表在 `scripts/_run_times/2026_10_03/`。

**用户决定的方案**：五个候选改进是 global center、LS-Reg、专家参数正则、专家输出正则、异构专家。global center 最通用、动机清楚，组合臂一律默认开；异构专家创新性弱、难与参数正则共用、也不利于加速，放在最后；其余三项按 LS-Reg > 参数正则 > 输出正则的优先级，先两两组合再逐步加码（吸取 HROP 一次全开、失败后无法归因的教训）。

**模型**：只有 MoE block 继承会议版 `SparseMoeBlock`。三个开关各自逐行照搬单模块实现——global center（同 `_global_center.py`）、LS-Reg 对角偏移（同 `_lsreg.py` 的 diag 分支）、专家排斥 `mean(exp(-L2/τ))`（同 `_expert_contra.py` 的 param/output 模式）；全关时与 `ProMoE_TC_B` 逐位一致，各开关单开时与对应单模块模型逐位一致（单元测试逐项验证）。新增两种全局机制：`ls_count_scope: global`（计数在 EMA 前 all-reduce，计数无梯度、无需补偿）和 `expert_output_scope: global`（每个专家的输出和与 token 数 all-reduce，本卡 token 侧梯度乘卡数）。组合臂中 LS-Reg 用本卡计数，与 global center 同用时乘卡数的梯度换算是近似的，用户已接受。

| 组 | 实验（`004_ProMoE_B_regcombo_*`） | 卡数 | 变化 |
|---|---|---|---|
| 参数正则组 | `gc_ls0p05_param_b4_tau0p7`（锚点）/ `tau20` / `tau50` / `tau100` | 2 | 专家参数 L2 排斥，只在 DiT block 索引 3（第 2 个 MoE block），λ=0.5，只改 τ |
| 输出正则组 | `gc_ls0p05_output_tau0p5`（锚点）/ `tau1` / `tau2` / `tau5` | 2 | 专家输出 L2 排斥，6 个 MoE block，λ=0.5，只改 τ |
| 全局计数 | `ls0p05_global` | 2 | 只开 LS-Reg（0.05），计数改为全卡汇总；对照 `lsreg_diag_idea1_s0p05`（2 卡） |
| 全局 pooling | `output_tau0p5_global` | 4 | 只开输出排斥（τ=0.5，λ=0.5），pooled 向量改为全卡汇总；对照 `expert_contra_output`（4 卡） |

- **锚点**：系数与单模块实验一致（`param_b4`：τ=0.7、λ=0.5、block 索引 3；`expert_contra_output`：τ=0.5、λ=0.5、6 个 block；LS-Reg 0.05、EMA 0.9），按用户决定照原计划保留。
- **τ 的选取**：按 `global_center` 实验 checkpoint 实测的距离尺度（专家参数 L2：初始化 64 → 300K 132 → 500K 164；专家 pooled 输出 L2 中位数：50K 7.0 → 300K 10.2 → 500K 11.2，每卡 128 张）。
- **训练与评测**：seed 0、global batch 256、lr 1e-4、501K 步、`img_num_workers: 16`、`save_ckpt_interval: 50000`；300K 和 500K 都采样评测（CFG 1.0/1.5、50K 张），300K 结果不触发停止；不做多 seed。8 个组合臂的数据路径按 template 默认，两个全局研究用 `/home/dev/imagenet-1k/...` latent，在本机等卡空出后启动。
- **诊断**：train.py 按 block 记录 `regcombo_*`（LS 偏移、专家正则 loss 及其 log10、两两距离、向量范数）和 `regcombo/grad_norm_preclip`，用于判断各档 τ 的正则项是否在起作用、是否靠放大权重或输出来满足。

