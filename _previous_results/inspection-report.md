# ProMoE-Plus 实验日志与主线源码深度排查报告（2026-10-01 至 2026-12-03）

> **排查基准**：网页监控面板快照 `2026-12-04 05:04:11`（`index.html` + `top3.html`），结合仓库 `repa` 分支 `HEAD = df8f5e7` 源码与 CPU PyTorch 复现验证。
> **核心范围**：2026-10-01 以来全部 **13 个日期批次 + `top3.html`**，共计 **81 条实验记录**（57 组训练完成、8 组训练中、10 组推理重评、1 组中途停止、2 组未启动、3 组 Top-3 对比）与 **80 份网页日志**（主线 `clean_route` / `estimated_route` / `corr_router` 家族 51 份 `training.log` + 10 份 `sample.log`，非主线 18 份 `training.log` + 1 份历史 `loop.log`）。
> **数据边界说明**：监控网页每个日志折叠块保留最后约 59 行（`log_interval = 10`，对应最新 ~590 优化步；`sample.log` 为完整内容）。所有数值统计均严格基于该窗口均值/极值与面板完整 300K/500K 评估结果，所有代码级缺陷均已通过源码精读与独立 CPU 脚本复现证实。

---

## 一、总体结论与异常总览（Executive Summary）

本次排查共识别出 **4 项 P0 级严重缺陷/结构性隐患**、**3 项 P1 级高影响算法与分布异常**、以及 **3 项 P2 级可观测性盲区与历史/评估细节问题**。

其中 **3 项 P0 问题当前仍在直接影响运行中的 `2026_12_03` 批次与待启动的 `2026_12_04` 批次**，**第 4 项 P0 问题直接解释了 10/31 批次中 L 规模掉点与 XL 规模彻底崩溃（FID 343）的根本原因**，并在开启梯度累积（`grad_mix > 1`）时构成高危潜伏雷区：

| 编号 | 级别 | 异常/Bug 摘要 | 关键日志/复现实证 | 当前状态与影响面 |
|---|---|---|---|---|
| **P0-1** | **严重** | `router_weight_mode: identity` 将路由 logit 与线性专家输出门控强耦合，导致大比例 **Top-1 负门控**（翻转专家输出符号）与尺度爆炸 | `12_03` 实时 8 组负门控 **10.0%–15.0%**（峰 16.3%）；SOTA `11_25` 组 **8.06%**；`kl_detach_corr` **33.8%**；`XL` 门控均值飙至 **`+20.01`** 同时仍有 **17.0%** 负门控。**CPU 实测 `2026_12_04` 的 `delta_bound + zero_mean` 仍无法杜绝负门控（反例 `neg_frac = 1.00`）且正向门控最高可达 `4.67`** | **活跃**；影响所有 `corr_router` 实验（含 `12_03` 与 `12_04`） |
| **P0-2** | **严重** | `_reference_velocity` 在训练期误传 `self._no_reference(x)` 而非 `None`，导致在 `null_class` / `no_ref_drop` 中每步对 **100% 条件样本调用两次从未受过训练的 OOD Corrector** 来构造 `x_prev`、`reference_x0` 与 `estimated` teacher 输入 | `zero`-dropout 日志实测 `_no_reference` 改路由率达 **23.1%–41.9%**（`XL` 62.3%，`kl_detach_corr` 76.7%）；CPU 复现 `_reference_velocity` 相对真实 base 路由的速度偏差达 **37.2%–90.0%**；在 `XL` 中构成 `delta -> v -> x0_hat -> delta` 正反馈发散闭环 | **活跃**；污染全部 `corr_router` 训练参考与 `estimated` teacher 输入（含 `12_03`、`12_04`） |
| **P0-3** | **严重** | `zero_reference_at_t1000: true` 在连续 `logit_normal(0, 1)` 采样下是**事实死代码**，50 万步内触发次数恒为 0 | float32 下 `sigmoid(z) == 1.0` 需 $z \ge 16.636$，概率 **$1.9 \times 10^{-62}$**；1000 万样本实测 `max(t) = 994.71`、`count(t==1000) = 0`；全部 14 组开启该开关的实验 826 个日志窗 `ref_frac ≡ 1.0000`、`switch_noref ≡ 0.0000` | **活跃**；29 份 YAML（含 `12_03`、`12_04`）开启却从未生效 |
| **P0-4** | **严重** | L/XL 扩尺三大叠加缺陷：① KL 辅助损失按 MoE 块数累加未归一化（L 放大 **2.0×**、XL **2.33×**）；② `tau=0.07` 对无界 `delta` 产生 **14.3×** logit/梯度放大；③ `AddAuxiliaryLoss` 忽略 `grad_mix` 缩放 | 日志实测 `al/(w*kl)`：B=`6.00`、L=`11.99`、XL=`14.00`；`L`（500K `12.32/4.61`）精准复现 `B_lam5e-3` 坍缩指纹（`teacher_entropy=0.186`）；`XL`（`343/400`）`KL_b0=94.61`、`dA_b13=40.37`、`mse=1.436`；CPU 实测 `grad_mix=4` 时辅助损失梯度被静默放大 **4.0×** | **活跃**；阻断后续 L/XL 扩尺与任何 `grad_mix > 1` 训练 |
| **P1-1** | **高** | `align_detach_base=True` 系统性诱发专家负载严重偏斜，且死专家无恢复梯度 | `detach_base=False` 均值 `s_max=0.176`，开启后升至 `0.375`（`clean zero 0.5` 达 **0.473**）；**运行中 `12_03` `clean + null 0.25` 在 84K 步已高达 `s_max=0.453 / s_dom=0.542`**；`rc_loss` 饱和在 `0.0001` 且跳过零 token 专家 | **活跃**；需紧盯 `12_03` 特别是 `clean + null` 组 |
| **P1-2** | **高** | `estimated` teacher 在高噪 `s4` 桶出现“KL 反降、Agreement 反升”自举效应，与学生共享同一份有偏估算张量 | 全部 12 组 `estimated` 实验 `KL_s` 在 `s3 -> s4` 反降（`0.14 -> 0.08`）、`AG_s` 反升（`0.80 -> 0.86`），与 `clean` teacher 单调趋势相反；未 drop 样本 `teacher_x ≡ reference_x0` 且受 P0-2 污染 | **活跃**；双刃剑（利在压低 `s_max`，弊在受 P0-2 污染与 `s4` 信号过软） |
| **P1-3** | **高** | 训练—采样四重分布偏移：`skip_intervals` 步距 3.75× 失配、`cond` vs `cfg` 速度失配、`reference_embed` 无归一化、`zero`-dropout 引发 23%–28% 无参考路由劫持 | `previous_gap4` 单靠缩步距将 500K FID 从 `22.94/5.87` 降至 `21.64/5.56`；同权重 `cfg_ref` 相对 `cond_ref` 降 CFG 1.5 FID **`-1.06 ~ -1.30`**；`clean zero 0.01` 仅 1% 置零即恶化 CFG 1.0 FID `+0.54` | **活跃**；主线性能天花板与泛化稳定性瓶颈 |
| **P2-1** | **中** | 训练日志 6 处监控盲区：`total_loss ≡ mse_loss`、`grad_norm` 计算后丢弃、缺有符号 `delta_mean`/`delta_max`、缺分块 `gate_neg_frac`/`max_share`/`active_experts`、`null_ref` 与普通参考混报 | 69 份日志 `|total_loss - mse_loss| = 0.0000`（`XL` 辅助损失 `0.816` 被隐藏）；`clean_route_gate_mean` 采用 rank 均值的均值与全局值差 `0.0003–0.0004` | **活跃**；导致此前无法早期拦截 L/XL 崩溃与负门控 |
| **P2-2** | **低** | 采样与评估链整体健康，但有 3 项轻微细节：`11_23` 独立重评未回放前序 CFG RNG（`12_03` `skip_step0` 已修复）、rank 0 双次 `load_vae`、`forward_with_cfg` 遗留死代码 `[:, :3]` 切片 | 全部 10 份 `sample.log` 严格加载 EMA、`missing/unexpected = []`、`scheduler` 对齐误差 `0.0` | 轻微；已定位精确行号 |
| **P2-3** | **归档** | 10 月 1 日以来历史批次异常：`10_30` `warmup200k` 停于 313,320 步、`10_27` `same_noise` 目标泄漏崩毁（FID 120–289）、`10_03` `regcombo` 范数逃逸至 677 及 2 组未启动 | 已逐一核对尾部日志与评估表，确认与当前主线无隐藏代码污染 | 历史归档；避免重踩 |

---

## 二、P0 级严重缺陷与结构性 Bug 详解

### P0-1：`router_weight_mode: identity` 导致 Top-1 负门控翻转专家输出与尺度爆炸（及对 `2026_12_04` 的预警）

#### 1. 网页日志实证
在基础 ProMoE-TC 与纯 `clean_route`（无 corrector，如 #29、#45–46、#62–65）中，路由分数为规范化余弦相似度 $\cos(h, P) \in [-1, 1]$，12 个原型覆盖球面使得 $\max_e \cos(h, P_e)$ 稳定落在 **`0.25–0.30`**，几乎不可能为负。

一旦引入加性修正量 `s + delta` 并沿用 `router_weight_mode: identity`，全量 42 份含 `corr_router` 的训练日志均出现**系统性 Top-1 负门控**与**门控均值大幅漂移**：

| 实验组别 / 代表实验 | 步数 | `gate_mean` | `gate_neg_frac`（均值 / 峰） | `delta_abs` | 300K / 500K FID (CFG 1.0 / 1.5) |
|---|---:|---:|---:|---:|---|
| 纯 `clean_route` 基线（#62/#45） | 300K/500K | `0.257–0.261` | —（无 corrector） | — | 300K `33.31 / 11.03` |
| `12_03` 实时 `clean + null` 5 组（#0–#4） | 81K–86K | `0.399–0.486` | **`10.0% – 15.0%`**（峰 **16.31%**） | `0.387–0.434` | 训练中 |
| `12_03` 实时 `est + null` 3 组（#6–#8） | 79K–85K | `0.384–0.412` | **`10.0% – 13.2%`**（峰 **14.66%**） | `0.322–0.352` | 训练中 |
| `11_25` SOTA `est + null 0.25`（#16） | 500K | `0.624` | **`8.06%`**（峰 8.95%） | `0.488` | 500K **`18.88 / 5.01`** |
| `11_25` `est + null 0.05`（#14） | 500K | `0.622` | **`9.57%`**（峰 10.93%） | `0.459` | 500K `18.51 / 5.37` |
| `11_25` `clean + zero 0.01`（#10） | 500K | `0.585` | **`10.35%`**（峰 11.01%） | `0.615` | 500K `17.56 / 5.51` |
| `11_23` `B_corr_router_no_ref_drop`（#18） | 500K | `0.894` | **`11.35%`**（峰 11.82%） | `1.040`（`b0=2.15`） | 500K `18.42 / 6.04` |
| `11_02` `B_corr_router_current_ref`（#33） | 300K | `0.878` | **`11.57%`**（峰 12.53%） | `0.677`（`b0=1.41`） | 300K `32.15 / 9.24`（失败） |
| `10_27` `B_corr_router_same_noise`（#52） | 300K | **`5.174`** | `3.98%` | **`3.537`**（`b0=9.49`） | 300K **`120.04 / 173.36`**（崩溃） |
| `10_31` `kl_detach_corr`（#40） | 300K | `0.628` | **`33.78%`**（峰 **40.34%**） | **`4.243`**（`b3=6.87`） | 300K **`52.22 / 26.76`**（崩溃） |
| `10_31` `XL_clean_route_corr_router`（#44） | 500K | **`20.007`** | **`16.95%`**（峰 **19.54%**） | **`21.906`**（`b13=40.37`） | 500K **`343.22 / 399.95`**（崩溃） |

#### 2. 源码根因与数学机理
定位：[models_ProMoE_TC_corr_router.py#L470-L471](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_corr_router.py#L470-L471) 与 [models_ProMoE_TC.py#L272](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC.py#L272)：
```python
topk_scores, topk_idx = torch.topk(cos_sim + delta.to(cos_sim.dtype), k=self.top_k, dim=1)
router_weights[cond_positions] = topk_scores.to(router_weights.dtype)
...
weighted_output = expert_output * combined_weights.unsqueeze(1)
```
根本矛盾在于**把两种几何角色完全不同的量混为一谈**：
1. **路由选择与 KL 分布对常数平移不变**：$\operatorname{argmax}_e(s_e + \delta_e + c) = \operatorname{argmax}_e(s_e + \delta_e)$，且 $\operatorname{softmax}((s + \delta + c)/\tau) = \operatorname{softmax}((s + \delta)/\tau)$。因此 KL 蒸馏对 $\delta$ 沿全 1 向量 $\mathbf{1}$ 的分量**梯度恒为 0**。
2. **专家输出门控对平移和符号都极度敏感**：`expert_output * (s_top1 + delta_top1)` 直接把未约束的 `s + delta` 当成线性增益系数。当 `s_top1 + delta_top1 < 0` 时，选中的 routed expert 输出被**直接取反相减**；当 `s_top1 + delta_top1 >> 0.3` 时（如无 KL 组的 `0.9–1.0`、`same_noise` 的 `5.17`、`XL` 的 `20.0`），routed expert 相对 `shared_expert`（固定权重 `1.0`）被放大数倍至数十倍，使 corrector 异化为无约束的“残差流标量增益/反相器”。
3. 这也解释了 `2026_12_03` 在 80K 早期负门控高达 10%–15% 的原因：训练前期路由专家尚未分化充分，FM MSE 损失倾向通过把 `delta` 整体拉负来抑制甚至反转不匹配的 routed FFN 贡献。

#### 3. 对即将启动的 `2026_12_04` 批次（`delta_bound` + `delta_zero_mean`）的关键预警
`2026_12_04` 引入的 `B * tanh(raw / B)` + 逐 token 零均值中心化（[models_ProMoE_TC_corr_router.py#L367-L391](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_corr_router.py#L367-L391)）**可以彻底封死无界爆炸和全局常数平移，但仍存在两项残余风险（已通过 CPU PyTorch 在真实 `SparseMoeBlock` 上复现证实）**：
1. **仍不能从数学上杜绝 Top-1 负门控**：零均值仅保证 $\max_e \delta_e \ge 0$，但当某 token 仅与少数专家呈正余弦（例如 $s = [+0.25, -0.35, \dots, -0.35]$）而 $\delta$ 压低了该正余弦专家（例如 $\delta_{\text{zm}} = [-0.70, +0.064, \dots, +0.064]$，完全满足 $B=1.0$ 且零均值），结果 $\max_e(s_e + \delta_e) = \mathbf{-0.2865 < 0}$！在真实 `SparseMoeBlock(delta_bound=2.0, delta_zero_mean=True)` 上实测 `neg_frac = 1.00`。
2. **正向门控振幅上限仍然过高**：中心化后单专家 $\delta_{\text{zm}}$ 理论最大值达 $2B(1 - 1/E)$：
   - $B=1.0$ 时：$\max \delta_{\text{zm}} = 1.833$，$\max(s + \delta_{\text{zm}}) = \mathbf{2.833}$（基线 `0.26` 的 **10.9×**），对应 softmax 极差 $\Delta/\tau = \mathbf{28.57}$；
   - $B=2.0$ 时：$\max \delta_{\text{zm}} = 3.667$，$\max(s + \delta_{\text{zm}}) = \mathbf{4.667}$（基线 `0.26` 的 **17.9×**），对应 softmax 极差 $\Delta/\tau = \mathbf{57.14}$。

#### 4. 修复建议
- **短期（不打断 `2026_12_04`）**：重点对照 `delta_tanh1_zm` 与 `delta_tanh2_zm` 在 300K/500K 的 `corr_router_gate_neg_frac` 与 `corr_router_gate_mean`，检验零均值约束在实际训练分布下能将负门控压低到什么水平。
- **中期（根本解耦，扩尺 L/XL 前推荐验证）**：将**路由选择/KL 分数**（`score_route = s + delta`）与**专家输出门控权重**（`gate`）解耦——例如选择与 KL 仍用 `s + delta`，而乘到 `expert_output` 的权重改用有界非负映射（如 `torch.sigmoid(s_sel + delta_sel)`、`F.relu(s_sel + delta_sel)`，或使用经 `tanh` 压缩回 `[0, 1]` 的门控，或直接用原余弦 `s_sel` 经非负截断加权），彻底消除负门控与门控振幅漂移。

---

### P0-2：`_reference_velocity` 在训练期误传 `self._no_reference(x)`，100% 样本每步运行两次未训练的 OOD Corrector

#### 1. 源码根因
定位：[models_ProMoE_TC_corr_router.py#L810-L811](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_corr_router.py#L810-L811) 与 [L730-L738](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_corr_router.py#L730-L738)：
```python
def _reference_velocity(self, x, timestep, y, labels):
    return self._velocity(self._run(x, timestep, y, labels, self._no_reference(x)), x)
```
对比 [models_ProMoE_TC_clean_route_corr_router.py#L199](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_clean_route_corr_router.py#L199)（teacher 前向传入 `reference=None` 走纯基础路由）与 [models_ProMoE_TC_corr_router.py#L194](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_corr_router.py#L194) 的注释：
> *"The callable predicts a velocity with no reference."*

这里存在严重的语义与实现背离：
- 传入 `reference = None` 时，`CorrRouterBlockMixin.compute_router` 才会跳过 corrector、执行基础余弦路由（[L440-L441](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_corr_router.py#L440-L441)）。
- 传入 `self._no_reference(x)` 返回的是四元组 `(zeros, ones, False_mask, None)`，`reference is not None` 为 `True`！因此 `_run` 会为所有 MoE 块挂载 `_corr_context`，**完整执行每一层的 `RoutingCorrector`**（输入 `reference_x0 = 0, sigma_ref = 1.0`）！

#### 2. 日志实证与 CPU 复现
1. **日志直接量化了 `_no_reference(x)` 绝非“无修正”**：在所有 `zero`-dropout 日志中，`corr_router_switch_noref` 度量的正是 `self._no_reference(x)` 相对基础路由的 Top-1 改派比例——该比例高达：
   - `clean_route + corr_router`（`detach_base=True`，`zero` 组 #10–13, #21–23, #28, #31）：**23.1% – 27.5%**（几乎与有参考样本的 `switch_ref = 24.4%–29.1%` 一样高！）；
   - 纯 `corr_router` 组（#25–27, #33, #58）：**27.8% – 41.9%**；
   - `L` / `XL` / `kl_detach_corr`（#43, #44, #40）：**34.7% / 62.3% / 76.7%**！
2. **在当前 SOTA 主线 `null_class` 与 `no_ref_drop` 中形成严重的训练期 OOD 污染**：
   - 结合下方 **P0-3**（`zero_reference_at_t1000` 实际 0 次触发），`null_class` 与 `no_ref_drop` 在整个 500K 步学生训练中 **从未对 `(x0_hat = 0, sigma_ref = 1.0)` 施加过一次梯度监督**；
   - 然而每一步训练中，`_reference_velocity` 对 **100% 的 conditional 样本**都运行 **2 次**带 OOD `(0, 1)` 输入的 corrector：
     - 第 1 次：`v = _reference_velocity(x_t, t, y, labels)` 生成回退状态 `x_prev`（连 `null_class` 抽中的样本这一步也是 conditional，必经 OOD corrector！）；
     - 第 2 次：`v_prev = _reference_velocity(x_prev, t_ref, y, labels)` 生成学生参考 `reference_x0` 与 **`estimated` teacher 的全部输入 `teacher_x`**（[L834-L841](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_corr_router.py#L834-L841) 中仅 `null_previous` 切到 `uncond_expert` 避开了 corrector，`cond_velocity` 全部经过 OOD corrector！）。
   - 注意：这与 `skip_step0_500k` 测得的采样首步差异（仅影响 250 步中的 1 步，占 0.4%）完全不同——训练期 `_reference_velocity` 影响的是 **所有噪声级别 $\sigma \in (0, 1)$ 上 100% 训练样本的参考构造与 `estimated` teacher 目标**！
3. **CPU PyTorch 复现结果**：
   - 在 `ProMoE_TC_B_clean_route_corr_router`（`null_class` + `estimated`）上，`_reference_velocity`（传 `_no_reference`）与真实基础路由（传 `reference=None`）输出速度的相对差异高达 **`89.95%`**；
   - 即便切换到即将启动的 `2026_12_04` 配置（`delta_bound=2.0, delta_zero_mean=True, use_reference_dwconv=True`），`_reference_velocity` 仍会在全零图上运行 `corr_ref_dwconv` 与 `RoutingCorrector`，相对真实基础路由的速度差异仍达 **`37.17%`**！
4. **恶性正反馈环路**：当 `delta` 发生膨胀（如 `XL` #44、`same_noise` #49/#52、`kl_detach_corr` #40），`_reference_velocity` 把膨胀中的 corrector 带入 `x_prev` 和 `x0_hat` 生成，而 `_corr_context` 对 `x_embedder(x0_hat)` **没有任何归一化**（[L752](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_corr_router.py#L752)），直接放大下一轮输入范数，形成自激崩溃。

#### 3. 修复建议
- 将 [models_ProMoE_TC_corr_router.py#L811](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_corr_router.py#L811) 改为通过新配置开关（或直接在新版本实验中）在 `_reference_velocity` 中传入 `reference=None`（使用干净无污染的基础路由预测辅助速度，与 `dual_teacher` [L85](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_clean_route_dual_teacher.py#L85) 和 teacher pass 保持一致）；
- 既然推理端已验证 `corr_skip_first_step_corrector: true` 在 B 规模无损（`18.92/5.02` vs `18.88/5.01`），建议训练（`_reference_velocity` 用 `reference=None`）与推理首步（`corr_skip_first_step_corrector: true`）双端统一走基础路由，彻底消灭 `(x0_hat=0, sigma_ref=1)` 这一 OOD 幽灵路径。

---

### P0-3：`zero_reference_at_t1000: true` 在连续时间训练中是事实死代码（触发概率 $1.9 \times 10^{-62}$）

#### 1. 源码根因
- [train.py#L2813-L2830](file:///mnt/miah204/bycao/ProMoE-Plus/train.py#L2813-L2830) 与 [config.py#L208-L215](file:///mnt/miah204/bycao/ProMoE-Plus/config.py#L208-L215)：
  ```python
  u = torch.nn.functional.sigmoid(torch.normal(mean=0.0, std=1.0, ...))
  sigma = u  # shift = 1.0
  timesteps = (sigma * 1000.0).to(dtype=torch.float32)
  ```
- [models_ProMoE_TC_corr_router.py#L867-L873](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_corr_router.py#L867-L873)：
  ```python
  if self.zero_reference_at_t1000:
      not_endpoint = timestep.reshape(-1) != NUM_TRAIN_TIMESTEPS  # 精确浮点判断 t != 1000.0
  ```
- **浮点精度精确核算（CPU 实测）**：
  - IEEE 754 float32 中 `torch.sigmoid(x) == 1.0` 当且仅当 **$x \ge 16.636$**（实测 `sigmoid(16.635) = 0.99999988`，`sigmoid(16.636) = 1.0`）；
  - 标准正态分布尾概率 $P(\mathcal{N}(0, 1) \ge 16.636) \approx \mathbf{1.9 \times 10^{-62}}$；
  - 500K 步 × 256 batch = $1.28 \times 10^8$ 个样本的期望触发次数为 **$2.4 \times 10^{-54}$**；实测 1,000 万个 `logit_normal(0, 1)` 样本中 `max(t) = 994.712`，`count(t == 1000) = 0`，甚至 `count(t >= 996) = 0`！

#### 2. 网页日志实证
全部 **14 组**配置了 `zero_reference_at_t1000: true` 且 `no_reference_prob: 0` 或 `reference_dropout_mode: null_class` 的已运行/运行中实验（`2026_11_19` 1 组、`2026_11_23` 1 组、`2026_11_25` 4 组、`2026_12_03` 8 组，共 826 个 10 步日志窗口）：
- `corr_router_ref_frac` 最小值 = 最大值 = **`1.0000`**；
- `corr_router_switch_noref` 最小值 = 最大值 = **`0.0000`**；
- 此外，即便对 `sigma_ref = min(sigma + gap, 1.0)`，实测被 clamp 到 `1.0` 的概率也仅有 **`0.0278%`**（平均每 14 步仅 1 张图，且仍带有非零 `x0_hat`）。

#### 3. 影响与建议
- [doc/design-todo.md#L35](file:///mnt/miah204/bycao/ProMoE-Plus/doc/design-todo.md#L35)（以及 [L62](file:///mnt/miah204/bycao/ProMoE-Plus/doc/design-todo.md#L62)、[L92](file:///mnt/miah204/bycao/ProMoE-Plus/doc/design-todo.md#L92)、[L120](file:///mnt/miah204/bycao/ProMoE-Plus/doc/design-todo.md#L120)）持续将该规则列为多批次边界契约，但实际上在原始 `logit_normal(0, 1)` 下**从未触发过一次**；现存 29 份 YAML（含即将启动的 `2026_12_04` 4 组）全部开启该标志但毫无作用。
- 既然 `2026_12_03` `skip_step0_500k` 已用严格配对评估证明 B 规模跳过第 0 步 corrector 与不跳过几乎无差（`18.92/5.02` vs `18.88/5.01`），且已知混入哪怕 1% 零参考（`clean zero 0.01`）都会伤害 CFG 1.0（`+0.54` FID）并拉高负门控至 10.35%：
  - **推荐方案**：不要把 `zero_reference_at_t1000` 改成区间阈值（如 `t >= 995`），以免重新引入零参考污染；直接将推理首步设为 `corr_skip_first_step_corrector: true` 并结合 **P0-2** 修复，清理该死代码假设并在文档中如实更正。

---

### P0-4：L / XL 扩尺失败的三大叠加机制与 `AddAuxiliaryLoss` 梯度累积缩放 Bug

#### 1. 机制 A：KL 辅助损失按 MoE 块数累加未归一化（L 放大 2.0×、XL 放大 2.33×）
定位：[models_ProMoE_TC_clean_route.py#L294](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_clean_route.py#L294)、[L405](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_clean_route.py#L405) 与 [models_ProMoE_TC.py#L47](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC.py#L47)：
每个 MoE 块独立通过 `AddAuxiliaryLoss.apply(x_mlp, align_lam * kl_i)` 注入梯度，且 `AddAuxiliaryLoss.backward` 返回 `1.0`，导致总 KL 损失等于**块数求和**而非均值：
$$\mathcal{L}_{\text{align}}^{\text{total}} = \sum_{i=1}^{N_{\text{MoE}}} \lambda_{\text{align}} \cdot \mathrm{KL}(q_i \| p_i) = N_{\text{MoE}} \cdot \lambda_{\text{align}} \cdot \overline{\mathrm{KL}}$$
日志精确核验（及 CPU 复现）：
- **B**（`depth=12`，6 MoE 块）：`clean_route_align_loss / (align_weight * clean_route_kl) = 6.00`
- **L**（`depth=24`，12 MoE 块）：`clean_route_align_loss / (align_weight * clean_route_kl) = 11.99`（**相对 B 放大 2.0×**）
- **XL**（`depth=28`，14 MoE 块）：`clean_route_align_loss / (align_weight * clean_route_kl) = 14.00`（**相对 B 放大 2.33×**）

#### 2. 机制 B：`L` 重演 `B_lam5e-3` 的 `detach_base=False` 坍缩相变，`XL` 发生 `1/tau = 14.3×` 温度放大爆炸
将 `10_31` 批次中 `B_lam1e-3`、`B_lam5e-3`、`L`、`XL` 放在同一张表里，根因一目了然（10/31 批次均在 `align_detach_base=False`、无界 `delta`、`zero 0.50` 条件下训练）：

| 指标 | `B_lam0p001` (#37, 健康) | `B_lam0p005` (#38, 坍缩) | **`L` (#43, 掉点)** | **`XL` (#44, 崩毁)** |
|---|---:|---:|---:|---:|
| MoE 块数 / `al/(w*kl)` | 6 / `6.00` | 6 / `6.00` | **12 / `11.99`** | **14 / `14.00`** |
| 500K FID (CFG 1.0 / 1.5) | `21.47 / 5.23` | 300K `35.76 / 12.18` | **`12.32 / 4.61`**（基线 `11.61/2.79`） | **`343.22 / 399.95`**（基线 `9.44/2.59`） |
| `gate_mean` | `0.592` | **`0.225`** | **`0.222`** | **`20.007`**（`19.50 -> 21.78` 上升） |
| `delta_abs` | `0.400` | **`0.181`** | **`0.208`** | **`21.906`**（`b13 = 40.37`） |
| `gate_neg_frac` | `2.24%` | `2.85%` | `5.06%` | **`16.95%`** |
| `clean_route_kl` | `0.386` | **`1.105`** | **`1.188`** | **`17.149`**（`b0 = 94.61`） |
| `kl_b0` vs 深层 `kl` | `0.07` vs `0.41–0.55` | **`0.09` vs `1.24–1.57`** | **`0.07` vs `1.22–1.53`** | **`94.61` vs `2.68–39.26`** |
| `teacher_entropy` | `1.017` | **`0.415`** | **`0.186`**（严重坍缩） | `0.485` |
| `student_entropy` | `1.397` | `1.517` | `1.350` | **`0.147`**（logits $\pm 315$ 饱和） |
| `student_max_share` | `0.146` | **`0.350`** | **`0.489`** | **`0.472`**（`s_dom = 0.637`） |
| `clean_route_align_loss` | `0.0023` | `0.033` | `0.007` | **`0.120`**（120× 正常） |
| `clean_route_contrastive_loss` | `0.0001` | `0.0007` | `0.0002` | **`0.696`**（峰 `1.99`，7000× 正常） |
| `mse_loss` | `0.751` | `0.763` | `0.743` | **`1.436`**（发散翻倍） |

**核心诊断**：
- **`L` 的真实死因**：2× 累加 KL + 24 层深度累积反传 + `align_detach_base=False`，使 KL 梯度反向扭曲主干特征与原型 `P`，把 `L` 推入了与 `B_lam0p005` 完全同构的“teacher 熵坍缩（`0.186`）+ 门控萎缩（`0.222`）+ 中深层 KL 飙升（`1.53`）+ 单专家负载近半（`0.489`）”的退化相。
- **`XL` 的真实死因**：在 `align_temperature = 0.07` 下，学生 logits 为 `(s + delta) / 0.07 = 14.3 * (s + delta)`。无界 `delta` 一旦漂移至 `20+`，学生 logits 达 $\pm 300$，softmax 彻底硬饱和（`student_entropy = 0.147`），任意一处与 teacher 错位就会产生 `KL ~ 100`（实测 `KL_b0 = 94.61`）。此时 14 块累加 `align_loss = 0.120` 与失控的 `contrastive_loss = 0.696` 在 `clip_grad_norm_(0.5)` 下完全压制 `mse_loss` 梯度，叠加 P0-2 的 `_reference_velocity` 正反馈，最终在 300K→500K 间将扩散模型彻底摧毁（`mse_loss = 1.436`）。

#### 3. 机制 C（潜伏工程 Bug）：`AddAuxiliaryLoss` 忽略 `cfg.grad_mix` 梯度累积缩放
定位：[models_ProMoE_TC.py#L47](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC.py#L47) 与 [train.py#L3393](file:///mnt/miah204/bycao/ProMoE-Plus/train.py#L3393)：
```python
# models_ProMoE_TC.py:
grad_loss = torch.ones(1, dtype=ctx.dtype, device=grad_output.device)
# train.py:
scaler.scale(loss / cfg.grad_mix).backward()
```
`loss / cfg.grad_mix` 仅把主 MSE 损失梯度除以 `grad_mix`，而 `AddAuxiliaryLoss.backward` 无视上游 `grad_output` 的缩放，**永远返回 `1.0`**！
- **CPU 复现证实**：`grad_mix = 1` 时 `(main_grad=4.0, aux_grad=1.0)`；`grad_mix = 4` 时 `(main_grad=4.0, aux_grad=4.0)`——**所有 MoE 辅助损失（KL + 路由对比损失）梯度被静默放大 `grad_mix` 倍！**
- 当前 B/L/XL 均使用 `grad_mix = 1` 尚未触发，但一旦在更大模型或单机小显存上使用梯度累积，KL 等效系数会瞬间放大数倍并重演 `B_lam5e-3` / `XL` 崩溃。

#### 4. 修复建议
1. **重跑 L/XL 的必要前提**：必须切换至当前已验证架构（`align_detach_base: true` + `null_class` + 有界零均值 `delta` + 修复 P0-2）；
2. **KL 块数归一化**：按 `1 / len(moe_blocks)` 归一化每块 KL 损失（或在配置中将 L/XL 的 `align_lam` 按 $6 / N_{\text{MoE}}$ 等比例调小，保持总 KL 权重与 B 一致）；
3. **修复 `AddAuxiliaryLoss` 的 `grad_mix` 兼容性**：改为向 `AddAuxiliaryLoss` 显式传入 `aux_scale = 1.0 / cfg.grad_mix`，或在 `train.py` 收集各块标量辅助损失并直接加到 `loss` 上统一除以 `cfg.grad_mix`（同时一并解决下方 P2-1 中 `total_loss` 不含辅助损失的问题）。

---

## 三、P1 级高影响算法与分布异常

### P1-1：`align_detach_base=True` 系统性诱发专家负载严重偏斜（`12_03` `clean + null 0.25` 84K 步已达 `0.453`）

#### 1. 网页日志分组统计
| 分组（均为 B 规模，12 专家均匀值 `0.083`） | 实验数 | 步数 | `student_max_share` 范围（均值） | `student_image_dominance`（均值） | `switch_ref`（均值） | `gate_neg_frac`（均值） |
|---|---:|---:|---:|---:|---:|---:|
| `detach_base=False`, `clean`, `zero 0.5` | 6 | 500K | `0.146–0.211` (**0.178**) | `0.357` | `0.173` | `3.5%` |
| `detach_base=False`, `est`, `zero 0.5` | 1 | 500K | `0.165` (**0.165**) | `0.346` | `0.145` | `1.9%` |
| `detach_base=True`, `clean`, `zero (0..0.5)` | 6 | 500K | `0.320–0.473` (**0.375**) | **`0.507`** | `0.271` | `5.9%` |
| `detach_base=True`, `est`, `zero (0..0.5)` | 5 | 500K | `0.263–0.379` (**0.292**) | `0.443` | `0.269` | `3.8%` |
| `detach_base=True`, `est`, `null (0.05..0.25)` | 3 | 500K | `0.241–0.281` (**0.262**) | `0.418` | `0.258` | `8.2%` |
| **`12_03` 运行中：`detach_base=True`, `clean`, `null`** | **5** | **81K–86K** | **`0.330–0.453` (0.362)** | **`0.470`（`0.25` 达 0.542）** | `0.251` | **`12.5%`** |
| **`12_03` 运行中：`detach_base=True`, `est`, `null`** | **3** | **79K–85K** | **`0.229–0.244` (0.235)** | `0.394` | `0.216` | **`11.3%`** |

#### 2. 源码机理分析
1. **为何 `detach_base=True` 导致 `max_share` 翻倍**：关闭 base router 的 KL 梯度后，corrector 独自承担缩小 KL 的压力，`delta_abs` 和 `switch_ref` 显著跃升（`0.17 -> 0.27`）。在 `clean` teacher 高噪区（`s3/s4`，`kl = 0.60–0.82`），由于噪声 token 很难准确恢复细粒度清洁路由，corrector 容易学会把不确定 token 批量倾倒向少数高频“通用专家”。
2. **为什么死专家/弱专家无法自愈**：定位 [models_ProMoE_TC.py#L336-L364](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC.py#L336-L364)：
   - `compute_routing_contrastive_loss` 依据**修正后的** `argmax(s + delta)` 归类计算类均值，在 `student` 模式下 6 块总损失很快饱和到 **`0.0001`**（每块仅 `~1.7e-5`），几乎不再推动原型分散；
   - 第 342 行 `if mask.sum() > 0:` 直接跳过零 token 专家，且配置中 `load_balance_loss_coef: 0`，因此**一旦专家边缘化便彻底失去恢复梯度**；
   - 更糟的是，被 corrector 强行改派的 noisy token 会反向拉动 `cluster_centers`（`contrastive_source: student`），连带把 `teacher_max_share` 也一起拉高到 **`0.39–0.41`**（`clean + null 0.25` 在 84K 步 `teacher_max_share = 0.390`、`student_max_share = 0.453`）。
3. **当前观察重点**：`12_03` 中 `clean + null 0.25`（#1）在 84K 步的负载偏斜（`0.453`）明显高于同批次另外 4 组 `clean + null`（`0.330–0.347`）以及 3 组 `est + null`（`0.229–0.244`），需在 300K 时重点核查其是否因负载偏斜输给 `estimated` 或 `0.35/0.50` 组。

---

### P1-2：`estimated` Teacher 在最高噪 `s4` 桶出现“KL 反降、Agreement 反升”的自举效应

#### 1. 网页日志实证（`table_per_sigma`）
- **全部 `clean` teacher 实验**：`KL_s` 随噪声严格递增 `[0.07, 0.19, 0.39, 0.60, 0.80]`，`AG_s` 严格递减 `[0.88, 0.80, 0.69, 0.58, 0.47]`。
- **全部 12 组 `estimated` teacher 实验**（含 `11_02` 至 `12_03`）：`KL_s` 在 `s3` 见顶后到 `s4` **反降** `[0.04, 0.08, 0.13, 0.14, 0.08]`，`AG_s` 在 `s4` **反升** `[0.91, 0.88, 0.83, 0.80, 0.86]`！

#### 2. 源码根因与辩证解读
定位：[models_ProMoE_TC_clean_route_corr_router.py#L176-L195](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_clean_route_corr_router.py#L176-L195) 与 [models_ProMoE_TC_corr_router.py#L915-L921](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_corr_router.py#L915-L921)：
1. 对所有未 drop 的条件样本，teacher 接收的 `teacher_x` 与学生 corrector 接收的 `reference_x0` 是**逐 bit 同一份 `full_estimate`**（均由上一步更噪点 $\sigma_{\text{ref}} = \min(\sigma+\Delta\sigma, 1)$ 一步外推得到）。
2. 在 `s4` 桶（$\sigma \in [0.8, 1.0]$），该一步外推 `x0_hat` 严重模糊、趋近条件类均值（不含真实图像的精细高频空间结构），却以 `t = 0` 喂给期待清晰潜变量的 teacher；学生 corrector 同时直接拿到 `x_embedder(teacher_x)` 与类别条件 `c = t + y`，因而可以几乎“开卷预测”该平滑 teacher 的路由，致使 `KL_s4` 骤降至 `0.08`。
3. **双刃剑评估**：`dual_teacher`（#29，无 corrector）已实测即便对纯 raw router，`estimated_kl = 0.154` 也仅为 `real_kl = 0.555` 的 1/3.6。这种“高噪区目标更温和可达”的特性恰恰帮助 `estimated` 显著压低了负载坍缩（`s_max` 仅 `0.24–0.28` vs `clean` 的 `0.36–0.47`）并拿到当前 500K SOTA（`18.88 / 5.01`）；但同时 `teacher_x` 目前受 **P0-2**（`_reference_velocity` OOD corrector）污染。最终 `clean` vs `estimated` 优劣需等待 `12_03` 同条件 `null_class` 对照 300K/500K 结果，并在修复 P0-2 后复核。

---

### P1-3：训练与采样间的四重分布偏移

1. **参考步距（`gap`）3.75× 失配且缺少显式相对步距特征**：
   - 训练期 `skip_intervals = [1, 4, 5, 10, 20, 50]` 的平均步距 `corr_router_ref_gap = 0.015`（最大 `0.050`），而 250 步采样固定步距为 `0.004`。
   - 日志实证：`11_15` `B_corr_router_previous_gap4`（`gap=0.004`）相比 `10_22` `B_corr_router`（`gap=0.015`），在完全无 KL 的纯 `corr_router` 上将 500K FID 从 `22.94 / 5.87` 改善至 **`21.64 / 5.56`**（`-1.30 / -0.31`）。
   - 虽然为了部署支持任意 NFE（20–250 步）不能硬编码单一步距，但当前 `RoutingCorrector` 仅接收绝对 `t_embedder(sigma_ref * 1000)` 与 `c = t_embedder(t) + y_embedder(y)`，**不直接接收 $\Delta\sigma = \sigma_{\text{ref}} - \sigma$**，需隐式从两个不同投影中相减推算参考新鲜度；且大步距 `20/50` 占比 1/3 稀释了高频小步距的容量。
2. **参考速度 `conditional`（训练）vs `cfg`（推理）失配**：
   - 同一套权重仅改采样参考速度 `cond -> cfg`，CFG 1.5 FID 均出现 **`-1.06` 至 `-1.30`** 的巨幅提升（`6.36 -> 5.30`、`7.17 -> 5.87`、`8.95 -> 7.82`）。
   - 同时 `11_23 / 11_24` `cfg_sweep_300k` 显示 `no_ref_drop` 在 300K 的最优 CFG 在 **`1.70`**（FID `7.29`，IS `161.80`）而非标准 `1.50`（FID `7.82`），说明强依赖条件参考的 corrector 会整体右移有效 CFG 曲线；`null_class` 用无类别速度生成部分参考恰好拓宽了 corrector 对非纯条件参考的鲁棒性。
3. **`reference_embed` 未做任何归一化**：
   - [models_ProMoE_TC_corr_router.py#L752](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_corr_router.py#L752) 直接将 `x_embedder(reference_x0) + pos_embed` 送入 `reference_proj`（而主干每个 DiTBlock 进入 MoE 前均有 `LayerNorm + adaLN`）。当高噪外推 `x0_hat` 出现大范数离群值时，会线性放大 corrector 隐层与 `delta`（尤其是无 `tanh` 约束时）。
4. **`zero`-dropout 的无参考路由劫持**：
   - 全部 `zero`-dropout 组（#10–13, #21–23, #28, #31）在 `has_reference=False` 时 `corr_router_switch_noref` 仍高达 **23.1%–27.5%**；即便只置零 1%（`clean zero 0.01`，#10），也会把 500K `gate_neg_frac` 从 `7.85%` 推高至 `10.35%`、CFG 1.0 FID 从 `17.02` 恶化至 `17.56`（`+0.54`），证实全零参考对 256 维 corrector 容量造成全局干扰。

---

## 四、P2 级可观测性盲区、采样评估审计与历史批次归档

### P2-1：训练日志 6 处关键监控盲区

1. **`total_loss` 永远等于 `mse_loss`**：[train.py#L3385-L3389](file:///mnt/miah204/bycao/ProMoE-Plus/train.py#L3385-L3389) 中因为辅助损失走 `AddAuxiliaryLoss` 而未计入 `loss_dict["loss"]`，全部 69 份训练日志中 `|total_loss - mse_loss| ≡ 0.0000`。即便 `XL` 崩溃时 `align_loss + contrastive_loss = 0.816`（已超正常 MSE），`total_loss` 仍毫无体现。
2. **预裁剪梯度范数 `grad_norm` 计算后被丢弃**：[train.py#L3424-L3429](file:///mnt/miah204/bycao/ProMoE-Plus/train.py#L3424-L3429) 每步都执行 `clip_grad_norm_(model.parameters(), cfg.max_grad_norm)`，但仅对 `REGCOMBO_MODELS` 写 TensorBoard；全部 `clean_route` / `corr_router` 模型既不打日志也不写 TensorBoard，丧失了最直接的发散预警指标。
3. **`corr_router` 缺少关键风险维度**：[models_ProMoE_TC_corr_router.py#L520-L530](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_corr_router.py#L520-L530)
   - 只记 12 专家平均的 `|delta|`（单专家飙到 `+3.0`、其余 11 个为 0 时日志仅显示 `0.25`），**缺少有符号 `delta_mean` 与极值 `delta_abs_max` / `gate_min` / `gate_max`**；
   - **缺少逐块 `gate_neg_frac_b*` 与逐噪声桶 `gate_neg_frac_s*`**（全局 10%–15% 负门控可能意味着某一层或 `s4` 桶高达 30%–50%！）；
   - 在 `null_class` 模式下（[L874-L875](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_corr_router.py#L874-L875)），`use_reference |= null_reference` 导致 `corr_router_switch_ref` 把正常 conditional 参考与 `null_class` 参考混为一谈，无法分别监控两类参考的改派率与负门控率。
4. **缺少死专家计数 `active_experts` 与逐块 `student_max_share_b*`**：[train.py#L1438-L1470](file:///mnt/miah204/bycao/ProMoE-Plus/train.py#L1438-L1470) 仅输出全部 MoE 块的 `max_share` 均值，会掩盖个别层（如 `b0` 或 `b5`）已经出现的单专家死锁。
5. **`clean_route_gate_mean` 口径微小偏差**：[train.py#L1456](file:///mnt/miah204/bycao/ProMoE-Plus/train.py#L1456) 先按 rank 求均再按 rank 等权平均，而非 `_collect_corr_router_stats` 的全局 token 加权平均（在 `XL` / `same_noise` 日志中已观测到 `0.0003–0.0004` 偏差）。
6. **固定 schema 零值占位**：非 `dual_teacher` 模型固定打印 `clean_route_real_kl: 0.0000 clean_route_estimated_kl: 0.0000`，B 模型固定打印 `b6..b13: 0.0000`（属固定 DDP schema 设计，正常但阅读日志时需注意不要误判）。

### P2-2：采样与评估链路审计（10 份 `sample.log` + `sample.py` + `evaluation/run_eval.py`）

经逐份核对全部 10 份 `sample.log` 与源码：
- **核心正确性全部通过**：
  - 全部 10 份采样日志均严格加载 `ema_model_state_dict`，且 `missing key: []`、`unexpected key: []`，参数量均为 `290.093 M`；
  - CPU 验证 `FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)` 的 250 步采样满足 `max|t/1000 - sigma| = 0.0`，`t[0] = 1000.0, sigma[0] = 1.0`，`t[-1] = 4.0, sigma[-1] = 0.0`；
  - `evaluation/run_eval.py` 严格校验 50,000 张 PNG 文件名连续性（`0..49999`）与类别标签范围 `[0, 999]`。
- **发现 3 项轻微细节**：
  1. **历史独立重评的 RNG 非配对差异**：`2026_11_23` / `2026_11_24`（`cond_ref_300k`、`cfg_sweep_300k`、`cfg_sweep_right_300k`）由 [_reference_dropout_300k_sample_eval.sh#L173-L182](file:///mnt/miah204/bycao/ProMoE-Plus/scripts/corr_router/_reference_dropout_300k_sample_eval.sh#L173-L182) 按每个 CFG 单独启动进程，未传入 `_sample_rng_prefix_guide_count`，因此其 CFG 1.5 与原单进程双 CFG 评估使用的是不同的初始噪声/类别样本（仅 CFG 1.0 同种子；`cond_ref_300k` CFG 1.0 `23.10` vs 原 `23.07` 属于跨 GPU `index_add_` 浮点非确定性，幅度 0.03 在正常噪声内）。而 `2026_12_03` 的 `skip_step0_500k` 已在 commit `d5182bf` 中通过 `_sample_rng_prefix_guide_count` 修复并实现严格配对。
  2. **rank 0 重复加载 VAE**：[sample.py#L438-L441](file:///mnt/miah204/bycao/ProMoE-Plus/sample.py#L438-L441) 中 rank 0 先调用一次 `load_vae` 预热缓存，barrier 后又重新调用一次 `load_vae`（故每份 `sample.log` 均有两行 `Loading VAE from local path`），仅造成几秒启动开销，无功能错误。
  3. **遗留死代码隐患**：[models_ProMoE_TC_corr_router.py#L992-L1005](file:///mnt/miah204/bycao/ProMoE-Plus/models/models_ProMoE_TC_corr_router.py#L992-L1005)（及 `models_ProMoE_TC_clean_route.py`、`models_ProMoE_TC.py`）的 `forward_with_cfg` 沿用上游 DiT 的 3 通道切片 `model_out[:, :3]`（而当前潜变量为 4 通道）；当前 `sample.py` 不调用该方法，但若后续分析脚本直接调用会静默出错。

### P2-3：2026-10-01 以来历史批次异常归档

| 批次 | 实验名 | 异常现象与根因 | 对当前主线的启示 |
|---|---|---|---|
| `2026_10_03` | `regcombo` 10 组（8 完 + 2 未启动） | `output` 组 `expert_norm` 膨胀至 `10.1–57.3`，排斥损失衰减至 $10^{-7.5} \sim 10^{-6.5}$；`param_b4` 组 `expert_norm` 飙升至 **`116.9–677.0`**（`dist_min` 达 `954.7`），损失衰减至 $10^{-30} \sim 10^{-4.3}$。另 2 组（`ls0p05_global`、`output_tau0p5_global`）从未启动 | L2 排斥正则未约束权重/输出范数会导致纯范数逃逸；与当前主线无代码耦合 |
| `2026_10_21` | `clean_route` 4 组（#62–#65） | 全部劣于基线（300K `33.31–37.37`）；`contrastive_source: teacher`（#64–#65）`rc_loss` 高达 `0.192 / 0.487`，`s_max` 坍缩至 **`0.579 / 0.582`** | 证明无 corrector 时直接用 clean-route KL 拉扯噪声特征与原型会破坏主干表示 |
| `2026_10_21` | `adepth` 2 组、`image_shared` 等（含 `10_22/10_27/top3`） | 仅记 `mse_loss / total_loss`（平稳在 `0.748–0.759`），推理侧旧 bug 已在 `2026-10-21` commit `b76a3ef` 修复，无主线隐患 | 已非当前主线 |
| `2026_10_27` | `same_noise` 2 组（#49/#52） | 训练 `mse_loss` 显著更低（`0.732 / 0.744` vs 正常 `0.758`），但采样崩毁至 **FID `120–289`**；`gate_mean = 5.17`，`dA_b0 = 9.49` | 目标泄漏借 `identity` 门控建起线性快捷通道——**严禁以训练 MSE 评判路由模块，且警示无界 `identity` 门控天然易沦为旁路增益器** |
| `2026_10_30` | `B_clean_route_student_ratio0_align_warmup200k`（#46） | 中途停在 **`313,320 / 500,001`** 步（最后日志 `2026-11-02 13:27:52`），尾部指标正常（`kl=0.501`, `mse=0.752`）无 NaN/报错，属外部中断 | 该组 300K 已劣于基线（`31.39/10.01`）且无 corrector，无需续训，标记未完结即可 |
| `2026_10_31` | `kl_detach_corr`（#40） | 放任 `delta` 不受 KL 约束仅用 KL 推 base router → `dA=4.24`、`neg_frac=33.8%`、`KL=38.65` → teacher 100% 坍缩（`t_max=0.998`, `t_ent=0.009`），300K FID **`52.22 / 26.76`** | 证明无界 `delta` 与无 `detach_base` 组合的灾难耦合 |
| `2026_11_02` | `align_projector`（#30） & `token_corrector`（#32） | `align_projector` 的 `Sigmoid` 投影将 KL 与实际路由脱钩，`s4` 一致率跌至 **`0.18`**（300K `30.73/9.77`）；`token_corrector` 缺跨步参考无法降浅层 `KL_b0`（`0.60` vs `corr_router` `0.04–0.12`），却仍把 `gate_mean` 推至 `0.566`（300K `31.78/10.37`）且未记录 `corr_router_*` 统计 | 证实了跨步参考在浅层（`b0`）的关键作用，以及无界加性修正必然抬升门控均值 |

---

## 五、当前运行中批次（`2026_12_03`）实时体检与待启动批次（`2026_12_04`）风险评估

### 1. 正在训练的 `2026_12_03` 8 组实验实时体检（截至 `2026-12-04 05:04`）

| 实验（均为 `detach_base=True` + `null_class`） | 当前步数 | `gate_mean` | `neg_frac` | `d_abs` | `kl` | `s_max` | `s_dom` | `ref_frac` | `null_ref_frac` | 风险诊断 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `clean + null 0.10` (#0) | 85,640 | 0.447 | **10.4%** | 0.423 | 0.358 | **0.330** | 0.435 | 1.000 | 0.102 | 中高负门控 + 中度偏斜 |
| `clean + null 0.25` (#1) | 84,360 | 0.486 | **10.0%** | 0.434 | 0.330 | **0.453** | **0.542** | 1.000 | 0.245 | **高危负载偏斜**（84K 即近半 token 进单专家） |
| `clean + null 0.35` (#2) | 81,470 | 0.414 | **14.4%** | 0.387 | 0.361 | **0.347** | 0.456 | 1.000 | 0.351 | **高负门控** + 中度偏斜 |
| `clean + null 0.50` (#3) | 85,190 | 0.436 | **12.9%** | 0.415 | 0.349 | **0.346** | 0.468 | 1.000 | 0.504 | 高负门控 + 中度偏斜 |
| `clean + null 0.75` (#4) | 85,920 | 0.399 | **15.0%** | 0.433 | 0.332 | **0.335** | 0.447 | 1.000 | 0.756 | **最高负门控（峰 16.3%）** + 中度偏斜 |
| `est + null 0.35` (#6) | 84,800 | 0.384 | **13.2%** | 0.327 | 0.082 | 0.233 | 0.384 | 1.000 | 0.350 | 负载健康，但高负门控 + 受 P0-2 影响 |
| `est + null 0.50` (#7) | 82,330 | 0.412 | **10.8%** | 0.352 | 0.091 | 0.244 | 0.404 | 1.000 | 0.497 | 负载健康，但高负门控 + 受 P0-2 影响 |
| `est + null 0.75` (#8) | 78,860 | 0.386 | **10.0%** | 0.322 | 0.086 | 0.229 | 0.395 | 1.000 | 0.748 | 负载健康，但高负门控 + 受 P0-2 影响 |

- **是否需要立刻叫停 `2026_12_03`？不需要。** 8 组当前尾部 590 步趋势平稳（无发散、无 NaN、`mse_loss ~ 0.77` 正常），它们承担着与已完结 `11_25` SOTA 同一代码基线下的 `clean` vs `estimated` & `null_class` 概率扫描对照任务，应按规则跑至 300K 评估门槛后再作取舍。

### 2. 待启动 `2026_12_04` 4 组实验的风险矩阵与建议

4 组实验（`delta_tanh1_zm`、`delta_tanh2_zm`、`delta_tanh2_zm_ref_dwconv3`、`delta_tanh2_zm_token_input`）均以 `11_25` SOTA 为直接父基线：
- **好消息**：与 `11_25` 保持同构（未改 `_reference_velocity` 和门控模式），保证单变量可比性，且 `tanh + zm` 封死了无界漂移；
- **需提前知晓的残余风险**：
  1. 仍受 **P0-2**（`_reference_velocity` 在全零参考上调用 OOD corrector / DWConv / token_proj，CPU 复现相对速度偏移 37%）与 **P0-3**（`zero_reference_at_t1000` 实际永不触发）影响；
  2. 仍受 **P0-1 残余效应**影响：`delta_tanh_zm` 无法从数学上杜绝负门控，且 `B=2.0` 正向门控仍可达 `4.67`。
- **决策选项**：若希望 `2026_12_04` 严格单变量对照 `11_25`（`18.88/5.01`），可直接启动并在下一批集中修复 P0-1/P0-2/P0-4；若尚未启动且希望直接避免 OOD `_reference_velocity` 污染，可先修 P0-2（设为显式 opt-in 开关）再补对比组。

### 3. 分阶段修复优先级路线图

1. **第一优先级（下一批代码修复，改动小、收益确定性最高）**：
   - **修复 P0-2**：给 `corr_router_config` 增加显式开关（或新版本默认）使 `_reference_velocity` 传入 `reference=None`（纯基础路由），同时推理侧统一启用 `corr_skip_first_step_corrector: true`；清理无效的 `zero_reference_at_t1000` 预期文档（P0-3）。
   - **修复 P2-1 监控盲区**：在 `train.py` 与 `models_ProMoE_TC_corr_router.py` 增补预裁剪 `grad_norm`、`delta_mean`、`delta_abs_max`、`gate_min/max`、分块 `gate_neg_frac_b*`、分块 `student_max_share_b*`、`active_experts`，以及将 `null_ref` 切换率与正常参考拆分上报。
2. **第二优先级（架构根治，消融验证）**：
   - **根治 P0-1**：设计并消融“选择/KL 分数与专家输出门控解耦”方案（例如选择与 KL 用 `s + delta`，专家权重改用非负有界门控），对比 `delta_tanh1_zm / delta_tanh2_zm` 的 300K/500K 结果。
   - **缓解 P1-1 / P1-3**：观察 `delta_tanh_zm` 能否同步缓解 `detach_base=True` 的负载偏斜；如仍偏高（`s_max > 0.30`），考虑引入轻量负载均衡偏置；并在 `RoutingCorrector` 中测试显式加入 `reference_embed` LayerNorm 与相对步距 $\Delta\sigma = \sigma_{\text{ref}} - \sigma$ 编码。
3. **第三优先级（重跑 L / XL 扩尺前强制前置项）**：
   - **修复 P0-4**：实现 KL 辅助损失按 `1 / len(moe_blocks)` 归一化 + 修复 `AddAuxiliaryLoss` 忽略 `grad_mix` 的缩放 Bug；在 L/XL 上统一采用 `align_detach_base: true` + `null_class` + 有界门控/解耦门控 + P0-2 修复后再启动扩尺训练。

---

## 附录：2026-10-01 至今全部 51 组主线训练日志核心指标速查表

> 表中日志指标为监控网页尾部 ~590 步窗口均值；`—` 表示该模型无对应指标或尚未完成该步数评估。

| 日期 | 实验名 | 步数 | 300K FID (1.0/1.5) | 500K FID (1.0/1.5) | `gate_m` | `neg_fr` | `d_abs` | `kl` | `s_max` | `t_ent` | `sw_ref` | `sw_no` |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `12_03` | `clean_null_drop0p1` (#0) | 86K | — | — | 0.447 | 0.104 | 0.423 | 0.358 | 0.330 | 1.099 | 0.232 | 0.000 |
| `12_03` | `clean_null_drop0p25` (#1) | 84K | — | — | 0.486 | 0.100 | 0.434 | 0.330 | **0.453** | 1.003 | 0.268 | 0.000 |
| `12_03` | `clean_null_drop0p35` (#2) | 81K | — | — | 0.414 | **0.144** | 0.387 | 0.361 | 0.347 | 1.113 | 0.249 | 0.000 |
| `12_03` | `clean_null_drop0p5` (#3) | 85K | — | — | 0.436 | 0.129 | 0.415 | 0.349 | 0.346 | 1.130 | 0.261 | 0.000 |
| `12_03` | `clean_null_drop0p75` (#4) | 86K | — | — | 0.399 | **0.150** | 0.433 | 0.332 | 0.335 | 1.108 | 0.246 | 0.000 |
| `12_03` | `est_null_drop0p35` (#6) | 85K | — | — | 0.384 | 0.132 | 0.327 | 0.082 | 0.233 | 1.169 | 0.218 | 0.000 |
| `12_03` | `est_null_drop0p5` (#7) | 82K | — | — | 0.412 | 0.108 | 0.352 | 0.091 | 0.244 | 1.146 | 0.225 | 0.000 |
| `12_03` | `est_null_drop0p75` (#8) | 79K | — | — | 0.386 | 0.100 | 0.322 | 0.086 | 0.229 | 1.204 | 0.206 | 0.000 |
| `11_25` | `clean_detach_no_ref_drop` (#9) | 500K | 22.73 / 8.02 | **17.02** / 5.57 | 0.674 | 0.079 | 0.574 | 0.409 | 0.320 | 0.970 | 0.243 | 0.000 |
| `11_25` | `clean_detach_ref_drop0p01` (#10) | 500K | 23.66 / 7.62 | 17.56 / 5.51 | 0.585 | **0.104** | 0.615 | 0.401 | 0.334 | 0.955 | 0.267 | 0.231 |
| `11_25` | `clean_detach_ref_drop0p05` (#11) | 500K | 24.82 / 7.49 | 18.51 / 5.36 | 0.695 | 0.065 | 0.574 | 0.379 | 0.368 | 0.896 | 0.291 | 0.275 |
| `11_25` | `clean_detach_ref_drop0p1` (#12) | 500K | 24.75 / 7.51 | 18.62 / 5.44 | 0.665 | 0.075 | 0.578 | 0.405 | 0.356 | 0.905 | 0.278 | 0.265 |
| `11_25` | `clean_detach_ref_drop0p25` (#13) | 500K | 25.73 / 7.45 | 19.51 / 5.26 | 0.780 | 0.007 | 0.551 | 0.404 | **0.399** | 0.825 | 0.267 | 0.255 |
| `11_25` | `est_detach_null_drop0p05` (#14) | 500K | 24.61 / 7.85 | 18.51 / 5.37 | 0.622 | 0.096 | 0.459 | 0.101 | 0.241 | 1.004 | 0.257 | 0.000 |
| `11_25` | `est_detach_null_drop0p1` (#15) | 500K | 25.29 / 7.75 | 18.95 / 5.18 | 0.644 | 0.069 | 0.465 | 0.104 | 0.262 | 1.023 | 0.256 | 0.000 |
| `11_25` | `est_detach_null_drop0p25` (#16, SOTA) | 500K | 25.32 / 7.67 | **18.88 / 5.01** | 0.624 | 0.081 | 0.488 | 0.112 | 0.281 | 1.022 | 0.260 | 0.000 |
| `11_23` | `corr_router_no_ref_drop` (#18) | 500K | 24.63 / 8.72 | 18.42 / 6.04 | 0.894 | **0.114** | 1.040 | — | — | — | 0.352 | 0.000 |
| `11_23` | `est_detach_ref_drop0p05` (#21) | 500K | 25.18 / 7.74 | 19.09 / 5.53 | 0.638 | 0.076 | 0.483 | 0.100 | 0.275 | 0.981 | 0.265 | 0.246 |
| `11_23` | `est_detach_ref_drop0p1` (#22) | 500K | 26.22 / 8.02 | 19.88 / 5.61 | 0.638 | 0.068 | 0.482 | 0.102 | 0.263 | 0.998 | 0.244 | 0.231 |
| `11_23` | `est_detach_ref_drop0p25` (#23) | 500K | 26.30 / 7.61 | 19.97 / 5.30 | 0.671 | 0.036 | 0.457 | 0.111 | 0.279 | 1.017 | 0.266 | 0.244 |
| `11_19` | `est_detach_no_ref_drop` (#24) | 500K | 23.07 / 7.82 | 17.28 / 5.49 | 0.714 | 0.006 | 0.461 | 0.113 | 0.266 | 0.978 | 0.287 | 0.000 |
| `11_15` | `corr_router_current_history` (#25) | 500K | 30.53 / 8.52 | 23.67 / 5.54 | 0.919 | 0.043 | 0.773 | — | — | — | 0.357 | 0.369 |
| `11_15` | `corr_router_current_refined` (#26) | 300K | 31.16 / 8.67 | — | 0.951 | 0.033 | 0.712 | — | — | — | 0.340 | 0.419 |
| `11_15` | `corr_router_previous_gap4` (#27) | 500K | 29.36 / 8.97 | 21.64 / 5.56 | 1.035 | 0.043 | 0.669 | — | — | — | 0.388 | 0.357 |
| `11_15` | `est_detach_zero0p5` (#28) | 500K | 27.39 / 7.77 | 21.31 / 5.18 | 0.722 | 0.003 | 0.441 | 0.139 | **0.379** | 0.846 | 0.284 | 0.240 |
| `11_02` | `clean_route_dual_teacher` (#29) | 300K | 33.81 / 11.47 | — | 0.272 | — | — | 0.354 | 0.203 | 1.001 | — | — |
| `11_02` | `clean_route_align_projector` (#30) | 300K | 30.73 / 9.77 | — | 0.394 | — | — | 0.358 | 0.191 | 0.661 | — | — |
| `11_02` | `clean_detach_zero0p5` (#31) | 500K | 26.81 / 7.60 | 20.54 / 5.15 | 0.726 | 0.027 | 0.516 | 0.411 | **0.473** | 0.794 | 0.281 | 0.274 |
| `11_02` | `clean_route_token_corrector` (#32) | 300K | 31.78 / 10.37 | — | 0.566 | — | — | 0.410 | 0.169 | 0.980 | — | — |
| `11_02` | `corr_router_current_ref` (#33) | 300K | 32.15 / 9.24 | — | 0.878 | **0.116** | 0.677 | — | — | — | 0.365 | 0.354 |
| `11_02` | `est_corr_router` (#34) | 500K | 28.82 / 8.26 | 21.90 / 5.22 | 0.613 | 0.019 | 0.372 | 0.057 | 0.165 | 1.037 | 0.145 | 0.135 |
| `10_31` | `clean_corr_delay100k` (#35) | 500K | 29.15 / 8.53 | 22.39 / 5.64 | 0.529 | 0.053 | 0.431 | 0.438 | 0.200 | 1.022 | 0.173 | 0.163 |
| `10_31` | `clean_corr_lam0p0001` (#36) | 500K | 27.45 / 7.98 | 21.07 / 5.31 | 0.628 | 0.046 | 0.491 | 0.398 | 0.211 | 0.982 | 0.167 | 0.161 |
| `10_31` | `clean_corr_lam0p001` (#37) | 500K | 27.56 / 7.91 | 21.47 / 5.23 | 0.592 | 0.022 | 0.400 | 0.386 | 0.146 | 1.017 | 0.158 | 0.151 |
| `10_31` | `clean_corr_lam0p005` (#38) | 300K | **35.76 / 12.18** | — | **0.225** | 0.029 | 0.181 | **1.105** | 0.350 | **0.415** | 0.249 | 0.246 |
| `10_31` | `clean_corr_warmup200k` (#39) | 500K | 28.81 / 8.48 | 22.41 / 5.61 | 0.614 | 0.058 | 0.479 | 0.442 | 0.175 | 0.915 | 0.162 | 0.155 |
| `10_31` | `clean_corr_kl_detach_corr` (#40) | 300K | **52.22 / 26.76** | — | 0.628 | **0.338** | **4.243** | **38.65** | **0.523** | **0.009** | 0.757 | 0.767 |
| `10_31` | `clean_corr_no_ref_embed` (#41) | 300K | 34.45 / 11.90 | — | 0.488 | 0.003 | 0.307 | 0.512 | 0.164 | 0.945 | 0.159 | 0.160 |
| `10_31` | `clean_corr_no_score_input` (#42) | 500K | 28.68 / 8.23 | 22.32 / 5.28 | 0.598 | 0.023 | 0.388 | 0.283 | 0.168 | 1.078 | 0.210 | 0.211 |
| `10_31` | `L_clean_corr_router` (#43) | 500K | 13.96 / 5.12 | **12.32 / 4.61** | **0.222** | 0.051 | 0.208 | **1.188** | **0.489** | **0.186** | 0.387 | 0.347 |
| `10_31` | `XL_clean_corr_router` (#44) | 500K | 10.59 / 4.91 | **343.2 / 400.0** | **20.01** | **0.170** | **21.91** | **17.15** | **0.472** | 0.485 | 0.684 | 0.623 |
| `10_30` | `clean_route_delay100k` (#45) | 500K | 32.16 / 10.53 | 26.28 / 7.06 | 0.257 | — | — | 0.566 | 0.228 | 0.888 | — | — |
| `10_30` | `clean_route_warmup200k` (#46, 停止) | 313K | 31.39 / 10.01 | — | 0.247 | — | — | 0.508 | 0.199 | 0.992 | — | — |
| `10_27` | `clean_corr_same_noise` (#49) | 300K | **220.4 / 289.4** | — | **1.405** | 0.054 | **1.665** | 0.399 | 0.311 | 0.937 | 0.285 | 0.250 |
| `10_27` | `corr_router_same_noise` (#52) | 300K | **120.0 / 173.4** | — | **5.174** | 0.040 | **3.537** | — | — | — | 0.509 | 0.186 |
| `10_22` | `clean_corr_router` (#57, `cfg_ref`) | 500K | 28.62 / 8.17 | 22.05 / 5.30 | 0.613 | 0.007 | 0.413 | 0.354 | 0.168 | 1.064 | 0.167 | 0.161 |
| `10_22` | `corr_router` (#58, `cfg_ref`) | 500K | 29.38 / 8.81 | 22.94 / 5.87 | 0.959 | 0.099 | 0.695 | — | — | — | 0.289 | 0.278 |
| `10_21` | `clean_route_student_ratio0` (#62) | 300K | 33.31 / 11.03 | — | 0.261 | — | — | 0.465 | 0.234 | 0.939 | — | — |
| `10_21` | `clean_route_student_ratio0p5` (#63) | 300K | 33.57 / 11.45 | — | 0.258 | — | — | 0.363 | 0.245 | 0.987 | — | — |
| `10_21` | `clean_route_teacher_ratio0` (#64) | 300K | 36.91 / 13.03 | — | 0.279 | — | — | 0.416 | **0.579** | 0.794 | — | — |
| `10_21` | `clean_route_teacher_ratio0p5` (#65) | 300K | 37.37 / 13.18 | — | 0.299 | — | — | 0.175 | **0.582** | 0.885 | — | — |
