# ProMoE-Plus XL 2×4 多机多卡训练与采样实现计划（v4）

> **状态**：v4 · **已落地归档（2026-12-22）**——已按计划完成全部实现并通过 8 轮并行 2×3 `check 1`（6/6 `ALL_CLEAN`，181/181 CPU/Gloo 单测），交付已推送至 `origin/repa`（commit `22673bbb`）；实际运行说明以 [`doc/guides/ProMoE-REPA.md`](../guides/ProMoE-REPA.md#xl-2x4) 为准
> **基准提交**：`repa` 分支 `HEAD = b4bd54da`
> **参考输入**：用户提供的 PAI-DLC 双机启动示例 `scripts/XL_clean_route_student_ratio0_corr_router_kl_detach_base_ref_null_drop1p0_ref_vel_no_corr_s1_null.sh`（本地未入库只读参考，不修改亦不提交）

---

## 1. 目标、范围与硬性约束

### 1.1 目标
在**不复制 `train_multinode.py`**、**不修改任何模型代码（`models/*.py` 零改动）**的前提下，为 ProMoE-Plus 增加原生、可靠、可复现的 **2×4 多机多卡训练 + 8 卡分布式采样 + 单节点评估** 能力，首版明确支持 `1×4`、`1×8`、`2×4` 三种拓扑（暂不泛化到任意 N 节点），使现有 `2026_12_16` 两组 XL 及后续新版 `{e, h, Δσ}` XL 可在两台 4 卡 PAI-DLC 节点上与单机 `1×8` 共用同一 YAML、同一输出桶和同一套标准 v2 checkpoint。

### 1.2 硬性约束与边界说明
1. **单机 100% 零回归**：`1×4` / `1×8` 单机路径保留原有 `mp.spawn`、全部 CLI、输出目录结构、Bash 函数 stub 与既有回归测试，且**单机路径绝不加载任何双机模块**（兼容只复制少数脚本的隔离测试）。
2. **协议与可比性对齐（不夸大逐 bit 承诺）**：`2×4` 与 `1×8` 保证相同的 `world_size = 8`、`total_train_batch_size = 256`（每卡 `32`）、`grad_mix = 1`、`lr = 1e-4`、数据排序与采样器状态、全局 rank 随机流、采样输入序列与 50K 评估口径（生成 50,176 张、评估前 50,000 张）。由于跨机 NCCL 归约拓扑与浮点累加顺序差异（及 MoE Top-1 离散路由放大效应），**不承诺完整训练轨迹逐 bit 一致**，目标为严格同协议可比。
3. **跨拓扑互通续训范围**：保证当前 XL 使用的**标准 v2 checkpoint** 在 `1×8 (mp.spawn)` 与 `2×4 (torchrun)` 之间双向可恢复（不泛化到绑定单机设备 UUID 的 B 规模 strict provenance 体系，[train.py:334–366](../../train.py#L334-L366) 维持现状）。
4. **DLC 外层环境隔离**：在 4 节点（或任意 N 节点）PAI-DLC 作业中仅取 1 台或 2 台跑实验时，彻底屏蔽宿主注入的 `RANK` / `WORLD_SIZE` / `LOCAL_RANK` / `LOCAL_WORLD_SIZE` / `GROUP_RANK` / `ROLE_RANK` / `ROLE_WORLD_SIZE` 及 DLC 大作业 `MASTER_ADDR` / `MASTER_PORT`。
5. **输出与安全红线**：
   - 所有实验持久化输出严格留在仓库 `outputs/` 和 `logs/` 下，不写 `/tmp` 或仓库外路径，不使用符号链接；临时发现目录 `scripts/_run_times/.two_node_sessions/` 与实验互斥锁目录 `scripts/_run_times/.experiment_locks/` 均位于输出桶之外并统一加入 `.gitignore`（避免污染 `git_provenance.py` 工作区检测，锁文件长期保留不在释放时 unlink）。
   - **首次多机默认关闭 BF16 通信压缩**（`PROMOE_DDP_COMM_HOOK=none`），提供 opt-in `bf16` 开关供后续按机间带宽实测启用。
   - 本机仅做实现与 CPU 单测，**严禁启动任何 GPU 训练/采样/评估**，**未经用户明确授权严禁 `git commit/push`**。

---

## 2. 总体架构：单常驻控制器 + 双平面通讯 + 明确资源所有权

### 2.1 三种双机入口与旧 XL 双模式兼容

| 启动方式 | 用户命令示例 | 行为 |
|---|---|---|
| 旧 XL 无参（向后兼容） | `bash scripts/_run_times/2026_12_16/XL_xxx.sh` | 保持历史 `1×8` 单机模式（`promoe_claim_gpus 8`），满足全部既有单测 |
| 单端 SSH 启动（推荐主入口） | `bash scripts/_run_times/2026_12_16/XL_xxx.sh --peer worker-1` | 本机任 Node 0，通过免密 SSH 拉起对端 Node 1（每机占 4 卡） |
| 双端自动配对 | 两台机各自执行 `bash .../XL_xxx.sh --auto` | 共享盘 `discovery.lock` + `rendezvous.json` 发现彼此并直连 `P+1` 完成握手（每机占 4 卡） |
| 手工直启 | 两端设 `PROMOE_NNODES=2 NODE_RANK=0/1 MASTER_ADDR=... MASTER_PORT=...` | 显式直连 `P+1` 控制面，不经自动配对或 SSH |
| 新 `--nodes 2` wrapper（未来 XL） | `new_run.sh --script ... --gpus 8 --nodes 2` | 默认双机 wrapper；**在导出 `PROMOE_NNODES=2` 前**先判定：若无 CLI 参数且用户未显式设置 `PROMOE_NNODES=2` 则直接打印用法并以退出码 `2` 退出（防止宿主 DLC `NODE_RANK` 误入直启），对应 `commands.md` 写明 `--peer` 或 `--auto` |

### 2.2 核心进程拓扑（每节点唯一常驻控制器，绝不再 `exec` 回 wrapper）

调用链严格单向交接：

```text
日期 wrapper（scripts/_run_times/<date>/<desc>.sh）
    │
    ├─ 单机路径（旧 XL 无参且 PROMOE_NNODES != 2）
    │     ├─ promoe_claim_gpus 8 → export PROMOE_GPU_IDS_OVERRIDE=...
    │     ├─ echo "[...] <desc>: using GPU(s) ${PROMOE_GPU_IDS_OVERRIDE}"
    │     └─ exec bash "${REPO_ROOT}/scripts/corr_router/run_XL_..._train_sample_eval.sh" "$@"
    │
    └─ 双机路径（传入 CLI 参数，或显式 PROMOE_NNODES=2）
          ├─ export PROMOE_TWO_NODE_MODE=1
          ├─ export PROMOE_NNODES=2
          ├─ export PROMOE_WRAPPER_PATH="${HERE}/$(basename "${BASH_SOURCE[0]}")"
          └─ 落入末尾唯一一条：
             exec bash "${REPO_ROOT}/scripts/corr_router/run_XL_..._train_sample_eval.sh" "$@"
                │  （现有语义脚本零改动：设 CONFIG/LOG 并 source 共享管线，自动透传 "$@"）
                ▼
          _L_corr_router_train_sample_eval.sh（严格按以下优先级分派）
                │
                ├─ 1) 若 _PROMOE_PIPELINE_ACTION 非空 → 仅执行该内部子命令，写 JSON 到 fd 3 后立即退出（永不递归）
                ├─ 2) 若 PROMOE_TWO_NODE_MODE=1 或 PROMOE_NNODES=2 →
                │     export CONFIG LOG REPO_ROOT CFG1_300K_FID_GATE_LIMIT PROMOE_WRAPPER_PATH
                │     exec "$PROMOE_TRAIN_PYTHON" "${REPO_ROOT}/scripts/_run_times/two_node.py" "$@"
                └─ 3) 否则 → 单机入口（Bash 内置 unset 清 DLC 变量 + 可选 XL 互斥锁 + 原有单机循环）
```

> **边界闭环说明**：
> 1. 双机分支在 `exec bash` 之前**必须显式 `export`** `PROMOE_TWO_NODE_MODE`、`PROMOE_NNODES` 与绝对路径 `PROMOE_WRAPPER_PATH`（避免跨 `exec` 丢失，且 `$0` 进入语义脚本后已变化）。
> 2. 旧 wrapper 原第 20 行展开 `${PROMOE_GPU_IDS_OVERRIDE}` 的日志**移入单机分支内部**，防止双机跳过 claim 后在 `set -u` 下报未定义变量退出。
> 3. 日期 wrapper 中仅保留**唯一一条** `exec bash "${REPO_ROOT}/scripts/corr_router/run_XL_..._train_sample_eval.sh" "$@"`，完全兼容 [test_XL_scale_clean_route_corr_router.py:132–141](../../test/test_XL_scale_clean_route_corr_router.py#L132-L141) 的全部正则断言；`new_run.sh` 未加引号 heredoc 中将 `"$@"` 转义写为 `"\$@"`。

### 2.3 双平面通讯与资源职责表

| 通道 / 资源 | 端口 / 位置 | 职责与生命周期 |
|---|---|---|
| 计算/数据面 | `MASTER_PORT = P`（默认 `29623`，`1..65534`）+ NCCL | `sys.executable -m torch.distributed.run`（完整显式参数见 §3.E.2）管理 8 个 worker；单阶段结束后退出并释放 `P` |
| 阶段控制面 | `COORD_PORT = P + 1`（纯标准库 Python TCP + 逐行 JSON） | 全程常驻、只 bind 一次；单读线程 + 串行写锁；承载握手校验、锁、GPU claim 同步、阶段计划、端口复用协调、评估期心跳、错误 `ABORT` 与结束 ACK |
| GPU claim holder | 本地常驻 Bash 子进程（`start_new_session=True`，`source claim_gpus.sh && promoe_claim_gpus 4`） | 在 TCP `HELLO/VERIFY` 通过后启动；隔离前台 Ctrl-C；保持恒定 PID 与 `EXIT` trap；仅在全部计算/评估进程退出后关闭管道触发释放；手动 `PROMOE_GPU_IDS_OVERRIDE` 时不建不删 |
| 实验互斥锁 | `scripts/_run_times/.experiment_locks/<sha256(realpath(output_base))>.lock` | 独立于发现记录、位于输出桶外、绝不 `os.replace`、加入 `.gitignore`；双机由 Node 0 以 `flock(LOCK_EX \| LOCK_NB)` 贯穿全程持有；单机 XL 在 Bash 内分句执行 `mkdir -p` / `exec {experiment_lock_fd}>>"$lock_file"` / `flock -n "$experiment_lock_fd" \|\| exit 1`（保持父子 PID，零 Python 依赖） |
| `--auto` 发现记录 | `scripts/_run_times/.two_node_sessions/<job_scope>/<experiment_key>/{discovery.lock,rendezvous.json}` | 加入 `.gitignore`；`discovery.lock`（`flock`）控制发布权与崩溃自动释放，仅负责节点发现，不替代实验互斥锁 |
| 持久化输出与日志 | `outputs/<model>/<cfg>/`、`logs/log_*.log`（Node 1 写 `.node1.log`） | `training.log` / `sample.log` / TensorBoard / checkpoint / `expert_load_stats.npz` 仅全局 `RANK == 0` 写入；`/dev/shm` RAM cache 节点独立 |

### 2.4 环境变量作用域与编号铁律

- **DLC 变量触发隔离**：旧 XL wrapper 绝不以裸 `NODE_RANK` 触发双机，仅响应显式 CLI 参数或 `PROMOE_NNODES=2`。双机 `two_node.py` 入口立即清理 `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `LOCAL_WORLD_SIZE`, `GROUP_RANK`, `ROLE_RANK`, `ROLE_WORLD_SIZE`。单机分支在 `_L_corr_router_train_sample_eval.sh` 中直接用 Bash 内置 `unset` 清理上述变量及 `MASTER_ADDR`, `MASTER_PORT`, `NODE_RANK` 后 `export PROMOE_LAUNCHER=spawn PROMOE_NNODES=1`（**禁止用外部 `env -u` 包装 `"$PYTHON"`**，避免破坏 Bash 函数 stub 测试与父子 PID 断言）。
- **端口继承隔离**：`--auto` 与 `--peer` 不继承 DLC 宿主 `MASTER_PORT=23456`，仅在用户显式传 `--port` 或 `PROMOE_MASTER_PORT` 时采用指定值，否则从 `29623` 起探测连续空闲对 `(P, P+1)`。手工直启（`PROMOE_NNODES=2` + `NODE_RANK=0|1`）读取显式 `MASTER_PORT`（默认 `29623`，`1..65534`）。
- **编号铁律**：`LOCAL_RANK` → CUDA 设备、DDP `device_ids=[gpu]`（`gpu == local_rank`）、本地节点缓存；`RANK`（`0..7`）→ `DistributedSampler`、训练/采样 seed、`_corr_router_generator`、采样图片 `global_index`、`RANK == 0` 唯一落盘；`NODE_RANK`（`0/1`）→ 阶段主控与 `.node1.log`。

---

## 3. 分模块精确改动契约

### 模块 A：`distributed_runtime.py`（新增，P0）
1. **数据结构**：`DistributedRuntime(launcher, node_rank, num_nodes, local_rank, local_world_size, global_rank, world_size, master_addr, master_port, is_worker)`。
2. **启动模式识别优先级与同构拓扑强校验**：
   - `PROMOE_LAUNCHER=torchrun`：强制校验 `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `LOCAL_WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT` 全部存在且满足 `0 <= local_rank < local_world_size <= world_size`、`0 <= global_rank < world_size`、`world_size % local_world_size == 0`、`num_nodes = world_size // local_world_size`、`node_rank = global_rank // local_world_size`、`global_rank == node_rank * local_world_size + local_rank`；若 `NODE_RANK`/`GROUP_RANK` 存在须等于 `node_rank`；训练路径若 YAML 有 `gpu_ids` 列表须满足 `world_size == len(gpu_ids)`（**绝不覆写 `CUDA_VISIBLE_DEVICES`**）。
   - `PROMOE_LAUNCHER=spawn`：强制单机 `mp.spawn`，忽略宿主残留 `RANK`/`WORLD_SIZE`，固定 `num_nodes=1, node_rank=0`，本地 `MASTER_ADDR='localhost'` + `find_free_port()`。
   - `PROMOE_LAUNCHER` 未设置：仅当上述 6 个变量全部完整存在、且含 `torchrun` 特有标识（`ROLE_RANK` 或 `TORCHELASTIC_RUN_ID` 或 `GROUP_RANK`）并通过同构拓扑校验时识别为 `torchrun`；若 `LOCAL_RANK` 存在但变量残缺/冲突则直接抛 `ValueError`；否则走既有单机 `mp.spawn`。
3. **`mp.spawn` 子进程重建**：提供 `runtime_for_spawn_worker(parent_runtime, gpu)`，在 `worker(gpu, cfg)` 入口根据 `gpu` 构造子进程专属 runtime（`local_rank=gpu`, `global_rank=parent.node_rank * parent.local_world_size + gpu`, `is_worker=True`）。
4. **进程组初始化与共享 VAE 三分支安全预热**：
   - `init_distributed_process_group(runtime, backend=None, timeout_seconds=None)`：默认 `nccl`（CPU 测试可传 `gloo`）；`nccl` 先 `torch.cuda.set_device(runtime.local_rank)`；`torchrun` 走默认 `env://` 并断言 `dist.get_rank() == runtime.global_rank` 与 `dist.get_world_size() == runtime.world_size`；支持 `PROMOE_DIST_TIMEOUT_SEC`（默认 `18000`）。
   - `prepare_vae_cache(vae_id, vae_path, runtime, load_vae_fn)`（`train.py` 与 `sample.py` 共用）：
     1. 显式只读 `vae_path`：直接校验并加载，零写入；
     2. 自动共享缓存（默认 `pretrained_ckpt/vae/...`）：仅全局 `global_rank == 0` 在跨实验锁文件保护下先写入同级唯一临时目录、校验 `config.json` + 权重文件完整后原子发布（已有非空残缺旧目录先移走再替换）；
     3. 自动节点本地缓存（仅当缓存目录位于显式本地路径如 `/tmp` 或 `/dev/shm`）：每机 `local_rank == 0` 持本机锁同上发布；
     - 预热完成后先通过 `dist.all_gather_object` 同步错误再 `dist.barrier()`，任一初始化 rank 失败时全员立刻退出。

---

### 模块 B：`config.py` 与 `utils.py`（P0）
1. **[config.py:7–11](../../config.py#L7-L11)**：删除 import 阶段执行的 `pmi_world_size`、`gpus_per_machine`、`world_size`（全仓静态核验零依赖）。
2. **[utils.py:19–34](../../utils.py#L19-L34)**：
   - `configure_training_threads(local_world_size)` 改由调用方传本机卡数；`two_node_control.py` 在拉起 `torchrun` 前，若用户未显式设置 `OMP_NUM_THREADS`/`MKL_NUM_THREADS`，按本机 `max(1, min(4, cpu_count // local_world_size))` 预先导出，避免 `torchrun` 默认强压成 `1`。
   - 新增 `register_ddp_comm_hook_if_requested(ddp_model)`：`PROMOE_DDP_COMM_HOOK` 默认 `""`/`"none"` 不注册；`"bf16"` 时（仅 `dist.is_initialized() and dist.get_world_size() > 1` 且模型在 CUDA 上）注册 `default_hooks.bf16_compress_hook` 并打 `INFO` 日志；非法值抛 `ValueError`。

---

### 模块 C：`train.py`（P0）
1. **接入 `distributed_runtime.py`（[train.py:3228–3275](../../train.py#L3228-L3275)）**：
   - `torchrun` 模式不覆盖 `CUDA_VISIBLE_DEVICES`、不调用 `mp.spawn`，直接调用 `worker(runtime.local_rank, cfg)`；`spawn` 模式维持原状并在 `worker(gpu, cfg)` 用 `runtime_for_spawn_worker` 重建子进程 runtime。
   - 保持字面语句 `model = DistributedDataParallel(model, device_ids=[gpu], **training_ddp_kwargs())` 原样不变（严格兼容 [test_eager_triton_accel.py:511](../../test/test_eager_triton_accel.py#L511)），紧随其后调用 `register_ddp_comm_hook_if_requested(model)`。
   - `configure_training_threads(runtime.local_world_size)`；显式校验 `cfg.total_train_batch_size % cfg.world_size == 0`；保持 `cfg.seed = global_seed * cfg.world_size + cfg.rank` 与 `_corr_router_generator(..., cfg.rank, ...)` 使用全局 `cfg.rank`。
2. **历史数据集指纹协议兼容（[train.py:503–612](../../train.py#L503-L612)）**：
   - 对 `train.py` 内置数据集类（`LatentFolder`、`CustomImageFolder`、`SeededImageFolder`，且 `__module__ in ("__main__", "__mp_main__", "train")`），**`mp.spawn` 与 `torchrun` 统一持久化写入历史生产标识 `"__mp_main__.<qualname>"`**，确保 [analyses/run_learning_credit_balance_cross_checkpoint.py:88](../../analyses/run_learning_credit_balance_cross_checkpoint.py#L88) 及测试零回归；外部类（如 `tests.FixedDataset`）维持原 `f"{module}.{qualname}"`。
   - `_validate_sampler_contract(saved_contract, current_contract, *, dataset=None)`：先走原精确相等快速路径；仅当唯一差异在 `dataset` 且 `saved_contract['dataset']['type']` 为当前内置类已知历史别名（`__mp_main__.<q>`, `__main__.<q>`, `train.<q>`）时，用 `dataset_type_override=saved_type` 重算完整样本列表 SHA-256 并要求完整字典逐字段相等。
   - 沿完整调用链透传可选关键字参数 `dataset=None`（保留原位置参数）：`worker()`（[3544](../../train.py#L3544)）→ `load_latest_checkpoint()`（[2927](../../train.py#L2927)）→ `_resume_state_from_checkpoint()`（[2416](../../train.py#L2416) / [2515](../../train.py#L2515)）→ `_validate_sampler_contract()`（[593](../../train.py#L593)）。
3. **两处缓存并发修复**：
   - `LatentFolder`（[train.py:864](../../train.py#L864)）：同目录 `tempfile.NamedTemporaryFile(..., suffix=".part", delete=False)` + `os.replace`，异常清理。
   - `CustomImageFolder`（[train.py:689–696, 713–716](../../train.py#L689-L716)）：新生成缓存排序后同目录唯一 `tempfile` + `os.replace` 原子发布；读取已有有效缓存保持原顺序不变。
4. **DataLoader 明确采用 `spawn`（[train.py:3423–3467](../../train.py#L3423-L3467)）**：
   - 两处共用 `_training_dataloader_kwargs(cfg, runtime)`：`num_workers > 0` 时设 `persistent_workers=True`, `prefetch_factor=cfg.prefetch_factor`，且 `runtime.launcher == "torchrun"` 时显式指定 `multiprocessing_context="spawn"`；`num_workers == 0` 省略三者；单机不变，不调全局 `set_start_method()`。
5. **跨 rank 恢复一致性 + `resume_checkpoint_step` 安全核验**：
   - 仅在实际恢复分支内读取 `resume_step = getattr(cfg, "resume_checkpoint_step", None)`（兼容 `resume_checkpoint: false` 无该属性的配置，[train.py:3542–3544](../../train.py#L3542-L3544)）；指定 `resume_step` 时，若共享盘暂不可见则有界等待（默认 60s），恢复后强制断言 `resume_state['next_step'] == int(resume_step) + 1`；
   - 进入训练主循环前经 `dist.all_gather_object` 核验全部 rank 的 `(run_id, next_step, sampler_epoch, sampler_batch_offset, global_seed, world_size, sampler_contract_sha256, comm_hook)` 完全一致；绝不用临时控制 `PROMOE_SESSION_ID` 覆盖持久 `PROMOE_RUN_ID`。

---

### 模块 D：`sample.py`（P0）
1. **接入 `distributed_runtime.py`（[sample.py:387–444](../../sample.py#L387-L444)）**：
   - `torchrun` 下不覆写 `CUDA_VISIBLE_DEVICES`/`MASTER_ADDR`/`MASTER_PORT`，不硬编码 `pmi_world_size = 1`，不再 `mp.spawn`；单机 `spawn` 下屏蔽外层 DLC `RANK`。
2. **保留历史采样 seed 公式（[sample.py:431](../../sample.py#L431)）**：`cfg.seed = cfg.global_seed + cfg.rank`（全局 rank `0..7`）。
3. **保留输出桶安全检查时机 + 进程组初始化后广播 checkpoint（[sample.py:175–189, 400, 434](../../sample.py#L175-L189)）**：
   - 严格执行顺序（防止非法 `corr_reference_separate_output` 配置先写脏源训练桶，同时保留 `resolve_sampling_checkpoints()` 公开契约）：
     `1) 配置与输出桶重叠预检（纯内存/路径检查，不写盘）` → `2) init_distributed_process_group()` → `3) rank 0 解析 checkpoint（双机流水线显式指定 step 时直接按规范文件名 ckpt_step_<step>.pth 构造目标列表，不做宽松 glob，有界等待可见非空）并 broadcast_object_list` → `4) 全员有界等待并 all_gather_object 核验列表一致且可读（缺失全员报错）` → `5) setup_logging()` → `6) prepare_vae_cache() / 模型加载 / 采样`。
   - 不借用 `sample_checkpoint_dir`（保留原 `strict` 语义）。
4. **修复异步写 PNG + `.part` 原子写入 + Pre-collective 错误同步（[sample.py:578–608](../../sample.py#L578-L608)）**：
   - `save_image(img_array, path)` 使用同目录 `tempfile.NamedTemporaryFile(dir=image_dir, prefix=".tmp_", suffix=".part", delete=False)` + `img.save(tmp, format="PNG")` + `close()` + `os.replace(tmp_name, path)`（**绝不使用 `.png` 后缀**，兼容 [evaluation/png_batches.py:23, 33–36](../../evaluation/png_batches.py#L23-L36)）。
   - 有界 `pending_futures` 双端队列：仅达上限（如 `4 * n`）时回收头部，当前 CFG 结束后统一 drain 剩余 futures 并 `shutdown(wait=True)`。
   - **Pre-collective 错误同步**：任一 rank 采样或写图异常记入 `local_error`，在 `SampleExpertLoad.finish()` 与 `dist.barrier()` **之前**经 `dist.all_gather_object` 汇总；任一 rank 失败则全员报错退出，避免其余 rank 卡死在 `all_reduce`。
   - 保留 `broadcast_buffers=False`、跳过全部 batch 的 rank 参与 collective、`SampleExpertLoad` 现有合并规则与 50,176 生成 / 50,000 评估契约。

---

### 模块 E：`scripts/_run_times/two_node.py` 与 `two_node_control.py`（新增，P0）

#### E.1 `two_node.py`（每节点唯一常驻入口进程）
由 `_L_corr_router_train_sample_eval.sh` 双机分支通过 `exec "$PROMOE_TRAIN_PYTHON" "${REPO_ROOT}/scripts/_run_times/two_node.py" "$@"` 启动，并导入 `two_node_control`：

1. **`--peer <role>`（本机 Node 0）**：
   - 解析本机对 `<role>` 可达的 `MASTER_ADDR`（`--master-addr`/`PROMOE_MASTER_ADDR` → 到 `<role>` 路由出站源 IP → 可解析主机地址；拒 loopback/通配地址）；
   - 选定连续空闲对 `(P, P+1)`（`--port`/`PROMOE_MASTER_PORT` 优先，否则从 `29623` 起探测），**先绑定 `P+1` 监听**，计算规范化相对路径 `wrapper_rel = os.path.relpath(PROMOE_WRAPPER_PATH, REPO_ROOT)`（校验在仓库内），生成 `PROMOE_SESSION_ID`；
   - 通过 `ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3`（全参数 `shlex.quote` 转义）在远端执行：`cd <quoted_repo_root> && exec env <whitelist_vars> bash <quoted_wrapper_rel>`；
   - **显式环境变量透传白名单**：
     - 强制写入：`PROMOE_NNODES=2`, `PROMOE_TWO_NODE_MODE=1`, `NODE_RANK=1`, `MASTER_ADDR=<addr>`, `MASTER_PORT=<P>`, `PROMOE_SESSION_ID=<sid>`；
     - 条件透传（仅当本机存在）：`PROMOE_RESUME`, `PROMOE_PIN_RESUME_CHECKPOINT`, `PROMOE_RUN_ID`, `PROMOE_DDP_COMM_HOOK`, `PROMOE_DDP_BUCKET_CAP_MB`, `PROMOE_HW_MONITOR`, `PROMOE_LATENT_PATH`, `PROMOE_ALLOW_LOCAL_FALLBACK`, `CFG1_300K_FID_GATE_LIMIT`，以及用户显式设置的 `NCCL_*`；
     - **严禁透传**：`CUDA_VISIBLE_DEVICES`, `PROMOE_GPU_IDS_OVERRIDE`, `PROMOE_CLAIMED_GPUS` 与 DLC 原有 `RANK`/`WORLD_SIZE`/`LOCAL_RANK` 等；
   - 后台监控线程监听 SSH 进程：若远端在连接建立前非零退出，立刻触发 `abort_event` 中止监听（不等 300s）。
2. **`--auto`（双端各自运行）**：
   - 目录：`scripts/_run_times/.two_node_sessions/<job_scope>/<experiment_key>/`（`<experiment_key> = sha256(wrapper_rel + config_rel)[:16]`），内含 `discovery.lock` 与 `rendezvous.json`；
   - 第一个取得 `discovery.lock` 非阻塞排他 `flock` 的节点成为 Node 0，先绑定 `P+1` 监听（**全程保持同一个 socket**），再原子发布 `rendezvous.json`（含 `session_id, experiment_key, node0_host, master_addr, master_port, control_port, created_at, heartbeat_at, state="waiting"`）；
   - 未取得 `discovery.lock` 的节点有界等待有效 `rendezvous.json` 并连入 `master_addr:control_port`；Node 0 接受唯一 Node 1 后将 `state` 原子更新为 `"paired"` 并停止接受新连接（拒绝第三节点）；正常退出时由持锁者校验 `session_id` 后清理自己的 `rendezvous.json`（持锁者崩溃时内核自动释放 `discovery.lock` 供下次接管）。
3. **手工直启（`PROMOE_NNODES=2` + `NODE_RANK=0|1` + `MASTER_ADDR` + `MASTER_PORT`）**：校验后 Node 0 绑定 `P+1`（若未传 `PROMOE_SESSION_ID` 则由 Node 0 生成并在首次 `HELLO` 响应中下发给 Node 1，后续全消息校验一致），Node 1 直连 `P+1`。
4. **缺参兜底**：对新 `--nodes 2` wrapper，无参判定前置在 wrapper 导出 `PROMOE_NNODES=2` 之前（无 CLI 参数且用户未显式设 `PROMOE_NNODES=2` 时直接打印用法并退出 `2`）；`two_node.py` 入口亦保留同等兜底校验（无 `--peer`/`--auto` 且未设合法 `NODE_RANK` 或 `MASTER_ADDR` 时打印用法并退出 `2`）。

#### E.2 `two_node_control.py`（`P+1` 状态机、异步快速失败与精确进程回收）
1. **通信与异步失败驱动**：
   - 单一 TCP 读线程 + 串行写锁发送逐行 JSON（携带 `protocol: 1, session_id, phase_id, seq, type, payload`）；
   - 独立心跳线程每 `5s` 发 `HEARTBEAT`，`60s` 无响应置位共享 `abort_event`（评估期间心跳持续运行不阻塞；心跳用于检测对端失联/崩盘，NCCL 活锁仍由 `PROMOE_DIST_TIMEOUT_SEC` 兜底）；
   - **严禁主控制线程无限阻塞于 `Popen.wait()`**：对 `torchrun`、SSH、`claim_holder`、`evaluation` 的所有等待均结合共享 `abort_event`（对端 `ABORT` / `CLAIM_FAILED` / 非零 `DONE` / TCP 异常 EOF / 本地 `SIGINT`/`SIGTERM` / `claim_holder` 意外退出均立即置位 `abort_event`，秒级唤醒并终止本地阻塞子进程）。
2. **完整状态机**：
   1. `HELLO / VERIFY`：互换并强校验 `(experiment_key, config_sha256, yaml_gpu_count, resume, pin_resume, comm_hook, git_head, run_id_value)`（**直接比对 `PROMOE_RUN_ID` 具体值**，而不只是布尔值）；不一致立即 `ABORT`。
   2. `LOCK`（Node 0）：在输出桶之外获取 `scripts/_run_times/.experiment_locks/<sha256(realpath(output_base))>.lock` 非阻塞排他 `flock`（失败立即向 Node 1 发 `ABORT`）。
   3. `CLAIM`（双端）：握手通过后，若未手动设 `PROMOE_GPU_IDS_OVERRIDE`，各自以 `start_new_session=True`（隔离前台 Ctrl-C）启动本地 Bash `claim_holder` 子进程调用 `promoe_claim_gpus 4`，管道回传 `GPU_IDS` 后阻塞等待 stdin EOF；互报 `CLAIM_OK` / `CLAIM_FAILED`，任一端失败秒级 `ABORT` 并释放已占 GPU。**`CLAIM` 成功后，立即以实际拿到的本机 `GPU_IDS` 更新本地运行态设备信息（特别是 Node 0 的 `EVAL_GPU = local_gpu_ids[0]`，绝不沿用 `CLAIM` 前 `metadata` 阶段从 YAML 八卡占位读到的 GPU `0`）。**
   4. `PREFLIGHT`（仅 Node 0）：调用 Shell 内部操作 `preflight`（空桶/断点检查 + 仅此一次计算 `resuming_after_300k`），广播 `PREFLIGHT_OK` / `ABORT`。
   5. `PLAN(step)` 循环（对 `step_list_for_sample` 每个 `step`）：
      - 仅 Node 0 调用 Shell 内部操作 `plan`（含 `step > 300000` 唯一门控，返回 `0/1/2` 转为 `action`）并广播 `PLAN`；
      - `stop_gate` → 互发 `STOP_ACK` 后有序释放资源并以退出码 `0` 退出；`skip` → 下一 step；
      - `train_sample_eval`：双端 `log_version` → Python 为本阶段创建本节点唯一 `temp_dir` 并构造 `TEMP_CONFIG = os.path.join(temp_dir, os.path.basename(CONFIG))`（确保 [train.py:4041](../../train.py#L4041) 推导的 `custom_cfg_name` 与输出桶完全不变），调 `render_config` 写入该路径并互验 `temp_config_sha256` 一致 → `run_distributed_phase("train")` → Python `finally` 清理 `temp_dir` → `run_distributed_phase("sample")` → Node 0 `wait_for_sample_visibility()` + `evaluate`（显式传入实际 claim 的 `EVAL_GPU = local_gpu_ids[0]`）；
      - `sample_eval`：双端 `log_version` → `run_distributed_phase("sample")` → Node 0 `wait_for_sample_visibility()` + `evaluate`（显式传入实际 claim 的 `EVAL_GPU = local_gpu_ids[0]`）。
   6. **统一 `run_distributed_phase(kind)` 契约**（覆盖 `300K train → 300K sample → 500K train → 500K sample` 全部转换）：
      - 确认上一阶段双端 launcher 已退出 → Node 0 有界检查 `P` 可重新 bind → `PREPARE / READY / START` → 双方以明确 argv 拉起：
        ```python
        # 训练：entrypoint = "train.py",  entrypoint_args = ["--config", temp_config]
        # 采样：entrypoint = "sample.py", entrypoint_args = ["--config", config, "--step_list_for_sample", str(step)]
        argv = [
            sys.executable, "-m", "torch.distributed.run",
            "--nnodes=2", "--nproc-per-node=4",
            f"--node-rank={node_rank}",
            f"--master-addr={master_addr}",
            f"--master-port={master_port}",
            "--rdzv-backend=static", "--max-restarts=0",
            entrypoint, *entrypoint_args,
        ]
        ```
        并显式设置阶段环境：`PROMOE_LAUNCHER=torchrun`、`PROMOE_NNODES=2`、`NODE_RANK=<0|1>`、`CUDA_VISIBLE_DEVICES=<本机4卡>`、`PROMOE_COMPUTE_SESSION_ID=<sid>`（计算进程专用标记）及预计算本机 `OMP_NUM_THREADS`/`MKL_NUM_THREADS` → 异步监控子进程与 `abort_event` → 互报 `DONE(rc)`。
   7. `FINISH`：双端互发 `FINISH_ACK` 后有序清理退出。
3. **角色隔离的精确回收顺序（适配 PyTorch 2.9 `start_new_session=True`）**：
   - 分别记录 `launcher`、`evaluator`、`ssh`、`claim_holder` 的 PID 与角色；仅给 `torchrun` 和 `evaluator` 注入 `PROMOE_COMPUTE_SESSION_ID=<sid>`（绝不注入 `claim_holder` 和 `ssh`！）。
   - 终止顺序：`1) 发 ABORT` → `2) 终止本地 torchrun / evaluator（先 SIGTERM 等 30s，超时再仅对残留的带 PROMOE_COMPUTE_SESSION_ID 的计算进程 SIGKILL，绝不误杀 claim_holder/SSH，严禁宽泛 pkill）` → `3) 确认全部计算与评估进程完全退出后，关闭 claim_holder stdin 触发其 EXIT trap 释放 4 张 GPU` → `4) Node 0 回收 SSH 子进程、释放实验互斥锁并汇总非零退出码`。

---

### 模块 F：`_L_corr_router_train_sample_eval.sh`、`new_run.sh`、旧 XL wrapper 与文档（P0）

1. **`_L_corr_router_train_sample_eval.sh` 内部动作契约（单一真相源，防递归，零 `preexec_fn`）**：
   - **分派优先级写死**：`加载基础环境与函数定义` → `1) 若 _PROMOE_PIPELINE_ACTION 非空：立即进入内部 action 分派` → `2) 若 PROMOE_TWO_NODE_MODE=1 或 PROMOE_NNODES=2：导出上下文并 exec two_node.py "$@"` → `3) 否则进入单机流程`。
   - **JSON 通道与严格模式**：Python 直接以 `["bash", "-euo", "pipefail", str(shared_pipeline_script)]` 调用内部 action（同时在内部 action 入口块内显式执行 `set -euo pipefail`，避免因 `_L` 权限 `644` 且无头部严格模式而漏报 evaluator / checkpoint 失败）；入口先执行 `exec 3>&1 1>&2`（普通日志自动流向 stderr，仅最终一行结构化 JSON `printf '%s\n' "$json" >&3` 写回 Python 捕获的 stdout），无需再经 wrapper/语义脚本，且完全无需多线程下有死锁风险的 `preexec_fn`。
   - **内部 action 清单**（严禁自行二次分派 `two_node.py`、加实验锁、占 GPU、截断 `$LOG` 或跑无关步骤）：
     - `metadata`（双端）：解析 YAML，输出元数据、`yaml_gpu_count`、`config_sha256`、`output_base`、`sample_base`、`sample_folders`；若提供本地卡列表则校验 `len(local_gpu_ids) * nnodes == yaml_gpu_count`。
     - `preflight`（Node 0）：执行原 [121–135](../../scripts/corr_router/_L_corr_router_train_sample_eval.sh#L121-L135) 空桶/断点检查 + 一次性计算 `resuming_after_300k`（[248–254](../../scripts/corr_router/_L_corr_router_train_sample_eval.sh#L248-L254)）。
     - `plan`（Node 0）：按原 [260–298](../../scripts/corr_router/_L_corr_router_train_sample_eval.sh#L260-L298) 逻辑判定；`step > 300000` 调 `promoe_300k_cfg1_fid_gate` 捕获 `0/1/2` 而不直接 `exit 0`，返回 `{action, step, target_num_steps, resume_step, gate_status}`（单机循环直接复用同一函数并映射 `stop_gate → exit 0`, `error → exit 2`）。
     - `render_config`（双端）：写入 Python 指定的目标 `TEMP_CONFIG = temp_dir / basename(CONFIG)` 路径（**不设删除 `TEMP_DIR` 的 `EXIT` trap**），双机保留全局 8 卡 `gpu_ids` 逻辑占位，返回 `{temp_config, temp_config_sha256}`。
     - `evaluate`（Node 0）：使用 Python 传入的 `EVAL_GPU`（即实际 claim/override 的第一张本地 GPU，绝不沿用 YAML 占位 GPU `0`），复用原 [206–220](../../scripts/corr_router/_L_corr_router_train_sample_eval.sh#L206-L220) 评估循环与 `step_already_evaluated`；**不内置 `validated_png_files()` 预检**，双机专属的 `wait_for_sample_visibility()` 由 Node 0 控制器在调 `evaluate` 前单独执行（确保单机隔离测试 [test_corr_router_detach_inputs_2026_12_22.py:711–743](../../test/test_corr_router_detach_inputs_2026_12_22.py#L711-L743) 与 [test_minimal_ref_token_delta_sigma_2026_12_19.py:330–368](../../test/test_minimal_ref_token_delta_sigma_2026_12_19.py#L330-L368) 无需 `evaluation/png_batches.py` 与真实 PNG 即可全绿）。
     - `log_version`（双端）：记录原 `log_code_version` + 节点元信息到各自日志（Node 1 自动写 `${LOG%.log}.node1.log`）。
   - **单机 XL 实验互斥锁**：仅在单机路径且 YAML `yaml_gpu_count == 8`（目标 XL 路径）时，于元数据解析后、空桶检查和日志截断前，在当前 Bash 内拆成三条独立语句获取锁（**严禁写成 `exec ... && flock ...`，避免 `set -e` 的 `&&` 例外在打开锁文件失败时静默绕过互斥**）：
     ```bash
     mkdir -p "$(dirname "$lock_file")"
     exec {experiment_lock_fd}>>"$lock_file"
     flock -n "$experiment_lock_fd" || exit 1
     ```
     保持父子 PID 关系，零双机模块加载。
   - **复用现有 `claim_gpus.sh`（零改动）**：既然现有 1×4 单机在当前 DLC 节点上直接用 `promoe_claim_gpus 4` 找 4 张空闲卡已跑通，双机每台节点完全沿用同一套 `promoe_claim_gpus 4` 各自找 4 张空闲卡（无需关心两机具体物理 GPU 编号是否相同，`CUDA_VISIBLE_DEVICES` 会自动映射到本机 `LOCAL_RANK=0..3`），`claim_gpus.sh` 保持原样零改动。
2. **`scripts/_run_times/new_run.sh`**：
   - 新增 `--nodes` 参数，首版**严格仅允许 `1` 或 `2`**：
     - `--nodes 1`（默认）：逐字保持现有行为；
     - `--nodes 2`：**在修改 YAML 之前**强制校验 `--gpus 8`（拒绝 `--nodes 2 --gpus 4` 且不改写 YAML）及语义脚本 `source` 了 `_L_corr_router_train_sample_eval.sh`；YAML 写 8 卡占位；heredoc 中转义 `"\$@"`；生成的 wrapper **在导出 `PROMOE_NNODES=2` 前**先检查 `if [[ $# -eq 0 && "${PROMOE_NNODES:-}" != "2" ]]`（未显式授权双机则打印用法并直接 `exit 2`，防止宿主 DLC `NODE_RANK` 误触发手工直启），通过后再导出 `PROMOE_TWO_NODE_MODE=1`、`PROMOE_NNODES=2`、`PROMOE_WRAPPER_PATH` 并 `exec bash "${REPO_ROOT}/${SEM_REL}" "$@"`。
3. **现有两个 `2026_12_16/XL_*_s1_null.sh` wrapper**：
   - 保留 `# Date group: 2026_12_16   GPUs needed: 8`、保留单机分支内独立一行 `promoe_claim_gpus 8` 与 `using GPU(s) ${PROMOE_GPU_IDS_OVERRIDE}`、保留末尾唯一一条 `exec bash "${REPO_ROOT}/scripts/corr_router/run_XL_..._train_sample_eval.sh" "$@"`；
   - 传入 CLI 参数或显式 `PROMOE_NNODES=2` 时跳过单机 8 卡 claim 并导出 `PROMOE_TWO_NODE_MODE=1`、`PROMOE_NNODES=2`、`PROMOE_WRAPPER_PATH`；无参时 100% 维持 `1×8` 单机行为；`2026_12_16/commands.md` 第 7、8 行保持不变。
4. **文档同步**：更新 `.gitignore`、`AGENTS.md`（明确双机对 override 数量、临时 YAML `gpu_ids` 与 `claim_holder` 的规范例外）、`CLAUDE.md`、`GEMINI.md`（`< 24 KB`）、`doc/guides/ProMoE-REPA.md`、`doc/roadmap/design-todo.md`。

---

## 4. 分期优先级划分

| 阶段 | 范围 | 是否纳入本次实施 |
|---|---|---|
| **P0（本次交付）** | 模块 A–F 全部内容、`.gitignore`、文档同步、全套 CPU 验收单测与回归测试 | **是** |
| **P1（实跑后按需增强）** | `hw_monitor.py` 节点级观测（`node0/node1` GPU 利用率、`step_ms_max`、`ram_cache_fill_pct/node{0,1}`）、`sample.py` rank-0 扫目录广播 bitmap、训练进度 watchdog | 否（待首次真实 2×4 集群实测后按需推进） |

---

## 5. CPU 验收单测矩阵与 2×2 `check 1` 纪律

### 5.1 新增 / 扩展 CPU 测试套件
1. **`test/test_distributed_runtime.py`（新增）**：单机 4/8 卡 `spawn`、DLC 4 节点变量污染隔离、`torchrun` rank 映射与 `global_rank == node_rank * local_world_size + local_rank`、不覆写 `CUDA_VISIBLE_DEVICES`、非零 `global_seed=42` 历史训练/采样 seed、`configure_training_threads(local_world_size)`、`PROMOE_DDP_COMM_HOOK`（`none`/`bf16`/非法值）、`total_train_batch_size % world_size != 0` 报错、`runtime_for_spawn_worker`、`prepare_vae_cache` 共享唯一发布者与失败同步。
2. **`test/test_multinode_gloo_compat.py`（新增，CPU Gloo 模拟两节点 launcher 加入同一全局进程组）**：通过可测试的纯 CPU/Gloo 入口覆盖 `2×2` 与 `2×4` 跨进程 rank 映射、AllReduce、RNG gather、checkpoint 落盘与双向恢复（验证 `__mp_main__`/`__main__`/`train` 历史别名兼容，且路径顺序或标签变化仍严格拒绝）、`resume_checkpoint_step` 不存在属性兼容与 `next_step == resume_step + 1` 核验、`LatentFolder` 与 `CustomImageFolder` 并发原子缓存（含新缓存确定排序）、已打开 mmap 的 `LatentFolder + SharedLatentRamCache` 传入 `DataLoader(num_workers=2, persistent_workers=True, multiprocessing_context="spawn")` 跨 epoch 与恢复、Node 1 暂缺 checkpoint 有界等待与缺失全员报错、`sample.py` 配置预检先于 `setup_logging()`。
3. **`test/test_two_node_control.py`（新增）**：配对后 Node 1 claim 失败 → Node 0 秒级释放；`--auto` 全程只绑定一次 `P+1` + `discovery.lock` 崩溃回收 + 正常清理 `rendezvous.json`；`--peer` 远端启动失败立即退出（不等 300s）、白名单与 `shlex.quote` 转义、握手校验 `PROMOE_RUN_ID` 具体值；双端同时收 `SIGINT`/`SIGTERM` 时无 claim 泄漏与受管子进程遗留（验证 `claim_holder` 不被误杀）；同一输出桶不同配对组或单/双机混启均被实验互斥锁拦截；评估期心跳保活；一端 launcher 阻塞而另一端立即失败时阻塞端快速回收。
4. **`test/test_two_node_corr_router_pipeline.py`（新增）**：
   - 真正经过生成的 wrapper 确认 `--peer` 参数、`PROMOE_TWO_NODE_MODE`/`PROMOE_WRAPPER_PATH` 跨 `exec` 完整透传；
   - `_PROMOE_PIPELINE_ACTION=metadata` 继承双机环境仅执行一次、不递归且 JSON/日志经 fd 3 干净分离；
   - `render_config` 子进程退出后临时 YAML 仍存活直至 launcher 退出后由 Python 清理；
   - fake `torchrun` 逐项断言 argv 中的 `--node-rank`、`--master-addr`、`--master-port` 及环境中的 `PROMOE_LAUNCHER`、`PROMOE_NNODES`、`NODE_RANK`、`CUDA_VISIBLE_DEVICES`；
   - 覆盖 fresh 300K→500K、250K/300K 未评/400K/500K 各类 resume（含 500K 已存在仍先复核 300K 门控）、门控失败双端退出码 `0`、无门控 XL FID > 14.29 仍续训、Node 1 写 `.node1.log` 且不调 evaluator、`new_run.sh --nodes 2 --gpus 8` 及明确拒绝 `--nodes 2 --gpus 4`（且不修改 YAML）与非 `_L` 语义脚本。
5. **扩展 `test/test_sample_expert_load.py`**：2×4 分片编号与 1×8 一致、非零 seed 一致、部分 rank 全跳过不死锁、残留 `.part` 文件下实际调用 `evaluation.png_batches.validated_png_files()` 仍通过、单 rank 写 PNG 失败通过 pre-collective 同步全员退出而不进入错误 collective、全局 rank 0 为唯一统计写入者。

### 5.2 必须全绿的既有回归测试清单
- `test.test_XL_scale_clean_route_corr_router`
- `test.test_L_scale_unified_null_cond_2x2`（单机函数 stub 与父子 PID）
- `test.test_minimal_ref_token_delta_sigma_2026_12_19`（无 `png_batches.py` 隔离测试）
- `test.test_corr_router_detach_inputs_2026_12_22`（`cpu_stub` 函数与空图片目录隔离测试）
- `test.test_centered_mse_2026_12_22`、`test.test_centered_l1_2026_12_22`、`test.test_kl_lam_sweep_2026_12_22`
- `test.test_300k_fid_gate`、`test.test_sample_expert_load`、`test.test_corr_router_sampling_scripts`
- `test.test_models_ProMoE_TC_corr_router`（含 `SamplingCheckpointTests`）
- `test.test_optimizer_resume_compat`、`test.test_eager_triton_accel`（含 DDP 字面构造断言）
- `test.test_hw_monitor`、`test.test_latent_ram_cache`、`test.test_training_schedule_scripts`
- `analyses.denoising_regret.test_train_resume`
- `analyses.timestep_utility.test_credit_balance_cross_checkpoint_runner`

### 5.3 代码审查纪律（用户明确例外）
全部实现与上述 CPU 单测通过后，按用户锁定规则执行 **且仅执行 1 次并行 2×2 `check 1`**（Win4 Codex 明确调度 2 位独立审阅者 + Antigravity 2 位独立审阅者，共 4 视角并行审查，作为针对默认 3 审阅者 `$check` 技能的本次显式例外），全员 clean 后向用户汇报。

---

## 6. 已确认的集群条件（用户已拍板）

1. **NAS 共享存储**：两台 DLC 节点通过集群 NAS 同路径共享仓库、数据集、`outputs/`、`logs/` 与 VAE 权重。为兼容部分集群 NAS/NFS 的 `flock` 可能仅本机生效的情况，实验互斥锁与 `--auto` 发现锁采用 **`flock` + `O_CREAT | O_EXCL` 原子租约元数据（含心跳/TCP 活性校验）** 双保险（输出桶外目录，加入 `.gitignore`）。
2. **每节点自动找 4 张空闲卡**：完全沿用现有 1×4 正在跑的 `claim_gpus.sh`（零改动），Node 0 与 Node 1 各自调 `promoe_claim_gpus 4` 自动认领 4 张空闲卡，不依赖两机物理 GPU 编号一致（Node 0 评估自动取本机认领列表的第一张卡）。
3. **VAE 在 NAS 上**：两机直接共享 NAS 上的 VAE 目录（已存在完整目录直接只读加载；仅缺失时由全局 `rank == 0` 原子写入同级临时目录再发布并跨 rank 同步状态）。
