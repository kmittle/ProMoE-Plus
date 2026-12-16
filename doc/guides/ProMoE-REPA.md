# ProMoE-Plus 服务器运行指南

> 本文档面向**训练服务器上的执行 Agent 与人工操作者**。目标很简单：**拿到新机器或拉完最新代码后，按顺序看一遍就能直接把环境装好、把实验跑起来、知道怎么续训和排障。**
>
> 当前主线分支为 **`repa`**，核心方法是 **ProMoE-TC 跨步路由矫正（`corr_router`）+ 干净/估计图教师 KL 蒸馏（`clean_route`）**；早期 REPA / MoS-REPA 路线已归档，仅在文末保留速查。

---

## 1. 上机四步走（新机器 / 切分支后直接照做）

### 第 1 步：同步最新代码

```bash
git fetch origin
git checkout repa
git pull origin repa
```

### 第 2 步：一键安装或更新环境（幂等，可重复跑）

```bash
bash scripts/setup_env.sh
# 常用选项：
#   --train-only                只装/更新训练环境 promoe_gemm（不覆盖旧版 promoe）
#   --eval-only                 只装/更新评估环境 fid_eval
#   --cuda cu126                老驱动切 cu126（默认 cu128）
#   --pip-index-url <镜像URL>    指定 PyPI 镜像
#   --envs-dir <目录>            手动指定 conda envs 目录
#   --dry-run                   先预览命令，不实际改动
```

这一个脚本会配好两套环境：

- **`promoe_gemm`**（Python 3.10 + PyTorch 2.9.1 + CUDA 12.8 + Triton 3.5.1）：训练与采样用（与旧版 PyTorch 2.6 的 `promoe` 隔离共存，互不覆盖）。同一套环境无缝兼容 **A800/A100（SM80，自动走 Triton 无填充 BF16 Grouped GEMM）** 和 **H800/H100/B200（SM90/100，自动走 CUTLASS `torch._grouped_mm`）**，换卡不用重装。
- **`fid_eval`**（Python 3.9 + TensorFlow 2.6.0）：FID / IS / sFID / Precision / Recall 评估用（保持原名，已有评估环境可直接复用）。

路径说明：

- 如果服务器存在且可写 `/mnt/data2/yujie/.conda`，脚本会自动装到 `/mnt/data2/yujie/.conda/envs/{promoe_gemm,fid_eval}`，与 `scripts/_python_env.sh` 严格匹配。
- 非标准机器如果装在其它目录，默认实验脚本会拒跑防误用；只有在明确审核过的本地/临时机器上，才通过 `PROMOE_ALLOW_LOCAL_FALLBACK=1` 放行。

### 第 3 步：确认预编码 Latent 数据集位置

当前主线实验全部使用预编码 VAE Latent（`use_encoded_latents: true`），不需要加载原始 JPEG。

- 脚本默认路径：`/mnt/data2/yujie/code/Dataset/ImageNet/sd-vae-ft-mse_Latents_256img_npz`
- 如果这台机器的数据盘路径不同，**不要改仓库里的 YAML**，直接用环境变量覆盖：

```bash
export PROMOE_LATENT_PATH=/你机器上的/sd-vae-ft-mse_Latents_256img_npz
```

- 如果是全新空机器还没有 latent，**单进程跑一次**数据准备脚本（不要多个任务并发跑）：

```bash
bash preprocess/prepare_imagenet.sh
```

  如果机器上已有 ImageNet parquet 分片，它会自动直接编码出 latent 到 `/lustre01/yujie/dataset/imagenet/sd-vae-ft-mse_Latents_256img_npz`；跑完后再把 `PROMOE_LATENT_PATH` 指过去即可。

### 第 4 步：在 `tmux` 中按批次表启动实验

1. 打开最新日期目录的启动总表，例如 `scripts/_run_times/2026_12_09/commands.md`（历史批次见 `scripts/_run_times/2026_12_06/commands.md` 等）。每个实验旁边都有同名 `*-describe.txt` 说明改动细节。
2. **所有长任务必须放在 `tmux` 中启动**，每个实验单独一个窗口：

```bash
tmux new -s exp1
bash scripts/_run_times/2026_12_09/<实验名>.sh
```

3. **GPU 分配规则**：
   - 脚本内置 `scripts/_run_times/claim_gpus.sh`，自动挑选显存占用 `< 100 MiB` 且未被其它启动锁占用的空闲卡（4 卡机、8 卡机直接通用）。
   - 手动指定卡（数量必须与 YAML 一致，例如 4 卡）：
     ```bash
     PROMOE_GPU_IDS_OVERRIDE="4,5,6,7" bash scripts/_run_times/2026_12_09/<实验名>.sh
     ```
   - 排除不想用的卡：
     ```bash
     PROMOE_GPU_EXCLUDE="0,1" bash scripts/_run_times/2026_12_09/<实验名>.sh
     ```

---

## 2. 续训（Resume）怎么做

排队到期、机器重启或切到新加速栈后，按以下方式续训：

1. **优先用现成的 `*_resume.sh`**：如果对应日期目录里已有 `*_resume.sh`（例如 `scripts/_run_times/2026_12_09/*_resume.sh`），直接执行它即可。它会自动检查该实验自己的最新非空 `ckpt_step_*.pth`、以 `PROMOE_RESUME=1` 接续原输出目录并开启全套加速。
2. **普通脚本手动续训**：任何主线启动脚本都支持直接带环境变量续训：
   ```bash
   PROMOE_RESUME=1 bash scripts/_run_times/2026_12_09/<实验名>.sh
   ```
3. **两条红线**：
   - **只能续训自己的权重**：严禁把 A 实验的 checkpoint 复制/加载给 B 实验继续训，只允许同一实验输出桶内断电续训或 300K → 500K 延续。
   - **不要手改覆盖已有输出目录**：`PROMOE_RESUME=0`（默认）遇到非空输出目录会自动报错停止，防止误覆盖；如果改了模型代码要重跑，需在开发侧升级 `_vN` 命名新开桶，不要删旧目录硬跑。

---

## 3. 默认开启的训练加速与计时监控

当前代码默认已开启以下加速与监控能力，启动即可生效（无需改配置）：

| 环境变量 | 默认值 | 作用说明 |
| --- | --- | --- |
| `PROMOE_MOE_GROUPED_GEMM` | `1`（开） | 开启 MoE 分组矩阵乘；设为 `0` 可退回逐专家循环做对照 |
| `PROMOE_MOE_GROUPED_GEMM_BACKEND` | `auto` | SM80（A800/A100）自动走 Triton 无填充 BF16 kernel；SM90+（H800/H100/B200）自动走 CUTLASS `torch._grouped_mm` |
| `PROMOE_LATENT_RAM_CACHE` | `1`（开） | 将 latent 缓存在 `/dev/shm/promoe_latent_ram_cache_<uid>`（约需 ~78 GiB `/dev/shm`，同机多实验共享）；若 `/dev/shm` 不足可设 `0` 关闭，或用 `PROMOE_LATENT_RAM_CACHE_DIR` 改目录 |
| `PROMOE_HW_MONITOR` | `1`（开） | 在 `training.log` 和 TensorBoard 输出吞吐/MFU（`Perf/*`）以及每次前向、反向与单步更新耗时（`[StepTiming]`、`Perf/step_timing_*`） |

补充说明：

- **Clean teacher 自动融合**：`teacher_input: clean` 会自动把 teacher 前向合并到最后一次参考前向，每 step 从 4 次前向降为 3 次；`teacher_input: estimated` 保持 4 次前向。
- **采样评估保持全 FP32**：`sample.py` 默认使用 FP32 去噪和 VAE 解码（与 DiT / ProMoE 原文一致），不要擅自降精度采样。

---

## 4. 自动流水线与 300K 门槛规则

每条标准主线启动脚本都会自动跑完整个闭环，不需要人工守在中间切阶段：

```text
从 0 训到 300K -> 300K 采样评估 (250步, CFG 1.0 & 1.5 各 50K 图)
  -> 判定是否继续 -> 从自身 300K 权重续训到 500K -> 500K 采样评估
```

不同规模的续训判定规则：

- **B-scale（Base）标准门槛**：300K 评估的两个 FID **必须同时严格小于** 固定 ProMoE-TC B 基线（**CFG 1.0 `< 30.86` 且 CFG 1.5 `< 9.73`**）才会自动续训到 500K；任一项持平或更差则正常结束于 300K；指标缺失/异常会直接报错退出。
- **L-scale / XL-scale 无 300K 停训门槛**：因缺少同规模 300K 基线，只要 300K 评估指标完整有效，脚本会**一律自动续训到 500K** 并完成 500K 评估（500K 论文参考：L 为 `11.61 / 2.79`，XL 为 `9.44 / 2.59`）。

执行纪律：

- **不要看前期 loss 提前杀任务**：必须走到 300K 完整 50K 采样评估再看结论。
- **输出必须留在仓库内**：统一落在 `outputs/<model_name>/<config_stem>/`（真实目录，禁止建软链接，禁止写到 `/tmp` 或 `/home/dev`）。

---

## 5. 输出目录、看日志与常见排障

### 输出目录结构

```text
outputs/<model_name>/<config_stem>/
├── checkpoints/ckpt_step_*.pth          # 每 50K 保存一次权重
├── training.log                         # 训练 loss、路由诊断、[StepTiming]、MFU
├── tensorboard/                         # TensorBoard 事件文件
└── sample/step<step>/
    └── img256_cfg{1.0,1.5}_seed0_FID50K_bs128_ema[_corr_ref_cfg]/
        ├── images/                      # 50,000 张 img*_class<id>.png
        ├── images.npz                   # 可选，仅 --save-npz 或 --no-eval 时打包
        └── images_eval_openai.txt       # 最终 FID / IS / sFID / Precision / Recall
```

### 常用检查命令

```bash
# 1. 看训练进度与耗时日志
tail -f outputs/<model_name>/<config_stem>/training.log

# 2. 看当前卡占用和 GPU 锁文件
nvidia-smi
ls -la /tmp/promoe_gpu_claims

# 3. 测新机器的 MoE Grouped GEMM 算子正确性与加速比
/mnt/data2/yujie/.conda/envs/promoe_gemm/bin/python scripts/bench_moe_grouped_gemm.py

# 4. 校验配置文件输出桶是否冲突（新建或重跑实验前必跑）
/mnt/data2/yujie/.conda/envs/promoe_gemm/bin/python scripts/check_output_dir.py --config <yaml>
```

### 常见报错速查

- **`required experiment-server interpreters are unavailable`**
  先跑 `bash scripts/setup_env.sh` 装好 `/mnt/data2/yujie/.conda/envs/{promoe_gemm,fid_eval}`。
- **`ERROR: need N idle GPU(s), found M`**
  用 `nvidia-smi` 看是否真有卡被占；如果确定是已死进程残留的锁，脚本会自动按 PID 覆盖，也可用 `PROMOE_GPU_IDS_OVERRIDE` 手动指定空闲卡。
- **`training-from-scratch output bucket is not empty`**
  说明该实验已经跑过一部分。要续训请加 `PROMOE_RESUME=1`；要重跑请确认是否已升级 `_vN` 配置。
- **采样目录为什么有的带 `_corr_ref_cfg`，有的不带？**
  所有 `corr_router` 模型采样强制使用 CFG 融合参考速度（`corr_reference_velocity: cfg`），`sample.py` 会自动加 `_corr_ref_cfg` 后缀；纯基线模型（如 `L_baseline`）不带该后缀。
- **评估报错或样本数不对**
  `evaluation/run_eval.py` 依赖 50,000 张连续 `img*_class<id>.png`，不要重命名生成图片；缺失官方参考批次时脚本会自动下载。

---

## 6. 手动单步命令与历史入口速查

大多数情况下直接跑 `scripts/_run_times/` 下的包装脚本即可。如需手动单步调试、离线指定权重或查阅历史实验路线，可参考下表：

### 入口文件

| 文件 | 用途 |
| --- | --- |
| `train.py` | **当前主线**（ProMoE-TC 基线、`clean_route`、`corr_router` 及所有非 REPA 变体） |
| `train_with_repa.py` | 历史归档：标准 REPA / DYNA / Router-REPA 变体 |
| `train_with_MoS_repa.py` | 历史归档：MoS-REPA / Multi-Align / Teacher-Affinity / SRSR / TCEG / FDRR |
| `train_with_mae.py` | 历史归档：MAE / group-align 变体 |
| `sample.py` | 统一采样入口（自动合并以上全部 4 个训练脚本的模型注册表） |
| `evaluation/run_eval.py` | OpenAI 风格 FID / IS / sFID / Precision / Recall 评估入口（用 `fid_eval` 环境） |

### 手动单步示例与离线权重路径

```bash
# 训练（当前主线）
python train.py --config <yaml> [--vae-path /path/to/sd-vae-ft-mse]

# 采样（支持覆盖步数、CFG、样本数与本地 VAE）
python sample.py --config <yaml> \
  --step_list_for_sample 300000,500000 \
  --guide_scale_list 1.0,1.5 \
  --num_fid_samples 50000 \
  [--vae-path /path/to/sd-vae-ft-mse]

# 评估（在 fid_eval 环境中运行）
python evaluation/run_eval.py /path/to/images --count 50000 --eval-device auto

# 可选，提前生成参考集缓存，后续评估自动读取
python evaluation/run_eval.py --prepare-ref-cache
```

默认直接按编号从 PNG 目录读取，校验并评估前 `--count` 张，保留原有的
`images_eval_openai.txt`。需要额外保留 `images.npz` 时加 `--save-npz`，
仅打包时用 `--no-eval`。已有 NPZ 仍可直接交给 `evaluation/evaluator.py`。

参考集的特征、流形半径和统计量默认缓存在参考文件旁的
`<ref_stem>_eval_cache_<device>.npz`（区分 `gpu`/`cpu` 与 TensorFlow 版本）。可用 `--ref-cache <path>` 指定路径，或用
`--no-ref-cache` 禁用。缓存正在由其他进程创建或无法写入时，本次评估直接计算。
同机持锁进程已退出或锁龄超过 `PROMOE_REF_CACHE_LOCK_STALE_SEC`（默认 900 秒）时可恢复。
缓存元信息校验参考集文件名、字节数、`mtime`、样本数、设备与 TensorFlow 版本，避免跨参考集误命中。

- **离线/本地权重缓存**：
  - 所有训练脚本和 `sample.py` 都支持 `--vae-path`；默认自动缓存至 `pretrained_ckpt/vae/<hf_repo>/`（如 `pretrained_ckpt/vae/stabilityai--sd-vae-ft-mse/`）。
  - 历史 REPA 脚本（`train_with_repa.py`、`train_with_MoS_repa.py`）额外支持 `--repa-enc-path`，默认缓存至 `pretrained_ckpt/encoder/<hub_name>/state_dict.pth`；注意历史 REPA 训练即使开了预编码 latent，仍需同时准备原始 ImageNet 图片（`PROMOE_DATA_PATH` / `config.py`）供教师编码器提取特征。
- **手动建环境参考**：主线依赖见 `requirements.txt`，评估依赖见 `evaluation/requirements.txt`（仍建议优先用 `bash scripts/setup_env.sh`）。
- **延伸文档**：完整研究背景、历史里程碑与规则见 `GEMINI.md`、`doc/roadmap/design-todo.md`、`doc/roadmap/todo.md` 和 `CLAUDE.md`（更多归档文档见 `doc/README.md`）。
