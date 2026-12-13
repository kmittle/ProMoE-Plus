"""Zero-side-effect training hardware efficiency monitor (MFU, NVML GPU util, timing).

Designed for ProMoE-Plus ``train.py``:
- Measures per-GPU useful training FLOPs once at startup via PyTorch
  ``FlopCounterMode`` inside an isolated calibration context (restoring all
  RNG states, module buffers, transient diagnostic attributes, and clearing
  gradients so live training weights/RNG/outputs are 100% bit-identical).
- Reads live physical GPU SM utilization and HBM memory bandwidth utilization
  directly from ``libnvidia-ml.so.1`` via ``ctypes`` (zero ``pynvml`` pip
  dependency, zero ``nvidia-smi`` subprocess spawning, safe with
  ``CUDA_VISIBLE_DEVICES`` remapping via GPU UUID lookup).
- Aggregates metrics across all DDP ranks only on ``log_interval`` steps with
  zero extra ``torch.cuda.synchronize()`` calls on non-log steps.
"""

from __future__ import annotations

import contextlib
import copy
import ctypes
import logging
import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist

from models.moe_grouped_gemm import get_cached_grouped_gemm_status, moe_grouped_gemm_override

ENV_HW_MONITOR_ENABLED = "PROMOE_HW_MONITOR"
ENV_GPU_PEAK_TFLOPS = "PROMOE_GPU_PEAK_TFLOPS"

# Dense (non-sparse) Tensor Core peak TFLOPS per GPU:
# (bf16_or_fp16_tflops, tf32_tflops, fp32_ieee_tflops)
# Ordered from most specific substring to least specific.
_GPU_PEAK_TFLOPS_TABLE: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("B200", (2250.0, 1125.0, 75.0)),
    ("B100", (1750.0, 875.0, 60.0)),
    ("H200", (989.5, 494.7, 66.9)),
    ("H100 PCIE", (756.5, 378.2, 51.2)),
    ("H100 NVL", (835.5, 417.7, 60.0)),
    ("H100", (989.5, 494.7, 66.9)),
    ("H800 PCIE", (756.5, 378.2, 51.2)),
    ("H800", (989.5, 494.7, 66.9)),
    ("H20", (148.0, 74.0, 44.0)),
    ("A100", (312.0, 156.0, 19.5)),
    ("A800", (312.0, 156.0, 19.5)),
    ("L40S", (362.05, 181.05, 91.6)),
    ("L40", (181.05, 90.5, 90.5)),
    ("RTX 5090", (209.5, 104.8, 104.8)),
    ("RTX 4090", (165.2, 82.6, 82.6)),
    ("RTX 3090", (71.0, 35.6, 35.6)),
    ("A6000", (149.7, 74.8, 38.7)),
    ("A40", (149.7, 74.8, 38.7)),
    ("A10", (125.0, 62.5, 31.2)),
    ("V100-SXM", (125.0, 15.7, 15.7)),
    ("V100", (112.0, 15.7, 15.7)),
)


def is_hw_monitor_enabled() -> bool:
    raw = os.environ.get(ENV_HW_MONITOR_ENABLED, "1").strip()
    if raw not in {"0", "1"}:
        raise ValueError(f"{ENV_HW_MONITOR_ENABLED} must be '0' or '1', got {raw!r}")
    return raw == "1"


def lookup_gpu_peak_tflops(
    gpu_name: str | None,
    param_dtype: torch.dtype = torch.bfloat16,
    use_amp: bool = True,
    allow_tf32: bool | None = None,
) -> float | None:
    """Return dense theoretical peak TFLOPS for ``gpu_name`` and active precision."""
    env_override = os.environ.get(ENV_GPU_PEAK_TFLOPS, "").strip()
    if env_override:
        val = float(env_override)
        if not math.isfinite(val) or val <= 0:
            raise ValueError(f"{ENV_GPU_PEAK_TFLOPS} must be a positive finite number, got {env_override!r}")
        return val

    if not gpu_name:
        return None
    upper = " ".join(gpu_name.upper().split())
    if allow_tf32 is None:
        allow_tf32 = bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
    low_prec = bool(use_amp and param_dtype in (torch.bfloat16, torch.float16))

    for key, (bf16_peak, tf32_peak, fp32_peak) in _GPU_PEAK_TFLOPS_TABLE:
        if key in upper:
            if low_prec:
                return bf16_peak
            return tf32_peak if allow_tf32 else fp32_peak
    return None


def detect_gpu_peak_tflops(
    device=None,
    param_dtype: torch.dtype = torch.bfloat16,
    use_amp: bool = True,
) -> tuple[float | None, str | None]:
    """Detect ``(peak_tflops, gpu_name)`` for ``device``."""
    gpu_name = None
    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(device)
        except Exception:
            gpu_name = None
    peak = lookup_gpu_peak_tflops(gpu_name, param_dtype=param_dtype, use_amp=use_amp)
    return peak, gpu_name


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class _NvmlReader:
    """Lightweight ctypes NVML reader for physical GPU utilization (zero pip deps)."""

    def __init__(self, logical_device_index: int = 0):
        self._lib = None
        self._handle = None
        self._initialized = False
        self._available = False
        if not torch.cuda.is_available():
            return
        self._init_nvml(logical_device_index)

    def _init_nvml(self, logical_device_index: int) -> None:
        lib = None
        for lib_name in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
            try:
                lib = ctypes.CDLL(lib_name)
                break
            except OSError:
                continue
        if lib is None:
            return
        try:
            lib.nvmlInit_v2.argtypes = []
            lib.nvmlInit_v2.restype = ctypes.c_int
            lib.nvmlShutdown.argtypes = []
            lib.nvmlShutdown.restype = ctypes.c_int
            lib.nvmlDeviceGetHandleByUUID.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            lib.nvmlDeviceGetHandleByUUID.restype = ctypes.c_int
            lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
            lib.nvmlDeviceGetCount_v2.argtypes = [ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetCount_v2.restype = ctypes.c_int
            lib.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlUtilization)]
            lib.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int
        except AttributeError:
            return

        if lib.nvmlInit_v2() != 0:
            return
        self._lib = lib
        self._initialized = True

        handle = self._resolve_handle(lib, logical_device_index)
        if handle is None:
            self.close()
            return
        self._handle = handle
        self._available = True

    @staticmethod
    def _resolve_handle(lib, logical_device_index: int):
        handle = ctypes.c_void_p()

        # 1. Exact GPU UUID lookup from PyTorch device properties (immune to
        #    CUDA_VISIBLE_DEVICES remapping, PCI ordering, and MIG).
        try:
            props = torch.cuda.get_device_properties(logical_device_index)
            raw_uuid = getattr(props, "uuid", None)
            if raw_uuid is not None:
                uuid_str = str(raw_uuid).strip()
                if uuid_str:
                    if not uuid_str.startswith(("GPU-", "MIG-")):
                        uuid_str = f"GPU-{uuid_str}"
                    if lib.nvmlDeviceGetHandleByUUID(uuid_str.encode("utf-8"), ctypes.byref(handle)) == 0:
                        return handle
        except Exception:
            pass

        # 2. Explicit UUID entry in CUDA_VISIBLE_DEVICES. When CUDA_VISIBLE_DEVICES
        #    is set (even to empty string), never fall through to raw NVML index
        #    fallback; numeric entries are NOT translated to NVML indices because
        #    FASTEST_FIRST ordering or container remapping can diverge from NVML.
        raw_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if raw_visible is not None:
            entries = [e.strip() for e in raw_visible.split(",") if e.strip()]
            if 0 <= logical_device_index < len(entries):
                entry = entries[logical_device_index]
                if entry.startswith(("GPU-", "MIG-")):
                    if lib.nvmlDeviceGetHandleByUUID(entry.encode("utf-8"), ctypes.byref(handle)) == 0:
                        return handle
            return None

        # 3. Direct index fallback ONLY on an unambiguous single-GPU host/container
        #    (CUDA_VISIBLE_DEVICES unset, logical index 0, and both CUDA and NVML
        #    report exactly 1 GPU). On multi-GPU hosts, omit NVML metrics if UUID
        #    resolution fails rather than risking index mismatch.
        if int(logical_device_index) != 0:
            return None
        try:
            cuda_count = int(torch.cuda.device_count())
        except Exception:
            return None
        if cuda_count != 1:
            return None
        nvml_count_fn = getattr(lib, "nvmlDeviceGetCount_v2", None)
        if nvml_count_fn is None:
            return None
        nvml_count = ctypes.c_uint(0)
        if nvml_count_fn(ctypes.byref(nvml_count)) != 0 or int(nvml_count.value) != 1:
            return None
        if lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) == 0:
            return handle
        return None

    @property
    def available(self) -> bool:
        return self._available

    def sample(self) -> tuple[float, float] | None:
        if not self._available or self._lib is None or self._handle is None:
            return None
        util = _NvmlUtilization()
        try:
            rc = self._lib.nvmlDeviceGetUtilizationRates(self._handle, ctypes.byref(util))
        except Exception:
            return None
        if rc != 0:
            return None
        return float(util.gpu), float(util.memory)

    def close(self) -> None:
        self._available = False
        self._handle = None
        if self._initialized and self._lib is not None:
            try:
                self._lib.nvmlShutdown()
            except Exception:
                pass
        self._initialized = False
        self._lib = None

    def __del__(self):
        self.close()


@contextlib.contextmanager
def _suppress_distributed_collectives():
    """Temporarily isolate single-rank calibration from torch.distributed collectives."""
    orig = {
        "is_initialized": dist.is_initialized,
        "get_world_size": dist.get_world_size,
        "get_rank": dist.get_rank,
        "all_reduce": dist.all_reduce,
        "all_gather": dist.all_gather,
        "broadcast": dist.broadcast,
    }

    def _noop(*_args, **_kwargs):
        return None

    def _single_all_gather(tensor_list, tensor, *_args, **_kwargs):
        if tensor_list:
            tensor_list[0].copy_(tensor)
        return None

    dist.is_initialized = lambda: False
    dist.get_world_size = lambda *a, **kw: 1
    dist.get_rank = lambda *a, **kw: 0
    dist.all_reduce = _noop
    dist.all_gather = _single_all_gather
    dist.broadcast = _noop
    try:
        yield
    finally:
        for name, fn in orig.items():
            setattr(dist, name, fn)


def infer_model_input_spec(model: torch.nn.Module) -> tuple[int, int, int, int]:
    """Infer ``(in_channels, height, width, num_classes)`` from a DiT/ProMoE module."""
    in_ch = getattr(model, "in_channels", None)
    x_embedder = getattr(model, "x_embedder", None)
    if in_ch is None and x_embedder is not None:
        proj = getattr(x_embedder, "proj", None)
        in_ch = getattr(proj, "in_channels", None)
    in_ch = int(in_ch if in_ch is not None else 4)

    img_size = getattr(x_embedder, "img_size", None) if x_embedder is not None else None
    if img_size is None:
        img_size = getattr(model, "input_size", 32)
    if isinstance(img_size, (tuple, list)):
        height, width = int(img_size[0]), int(img_size[-1])
    else:
        height = width = int(img_size)

    num_cls = getattr(model, "num_classes", None)
    if num_cls is None:
        y_embedder = getattr(model, "y_embedder", None)
        num_cls = getattr(y_embedder, "num_classes", None)
    num_cls = int(num_cls if num_cls is not None else 1000)
    return in_ch, height, width, num_cls


def calibrate_step_flops_per_gpu(
    model: torch.nn.Module,
    *,
    local_batch_size: int,
    grad_mix: int = 1,
    param_dtype: torch.dtype = torch.bfloat16,
    use_amp: bool = True,
    forward_fn=None,
    cal_batch_size: int | None = None,
) -> float | None:
    """Measure exact per-GPU useful training FLOPs per optimizer step with zero side effects.

    Runs a single small synthetic forward+backward pass on an isolated deepcopy
    of ``model`` inside ``torch.utils.flop_counter.FlopCounterMode`` with
    distributed collectives suppressed, while preserving all CPU/CUDA/NumPy/
    Python RNG streams so the live model's weights, buffers, attributes, and
    existing gradients remain 100% untouched.
    """
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None

    first_param = next(model.parameters(), None)
    if first_param is None:
        return None
    device = first_param.device
    local_batch_size = max(1, int(local_batch_size))
    grad_mix = max(1, int(grad_mix))
    target_cal_bs = min(local_batch_size, 10) if cal_batch_size is None else max(1, int(cal_batch_size))
    candidate_sizes = [target_cal_bs] if target_cal_bs <= 2 else [target_cal_bs, 2]

    py_rng = random.getstate()
    np_rng = np.random.get_state()
    fork_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    cal_model = None

    try:
        cal_model = copy.deepcopy(model)
        cal_model.train()
        with (
            torch.random.fork_rng(devices=fork_devices),
            _suppress_distributed_collectives(),
            moe_grouped_gemm_override(False),
        ):
            for bs in candidate_sizes:
                try:
                    torch.default_generator.manual_seed(20261208)
                    if device.type == "cuda":
                        torch.cuda.manual_seed(20261208)
                    cal_model.zero_grad(set_to_none=True)
                    with FlopCounterMode(display=False) as fc:
                        with torch.amp.autocast(
                            device.type,
                            dtype=param_dtype,
                            enabled=bool(use_amp and device.type == "cuda"),
                        ):
                            if forward_fn is not None:
                                loss = forward_fn(cal_model, bs, device)
                            else:
                                in_ch, height, width, num_cls = infer_model_input_spec(cal_model)
                                x = torch.randn(bs, in_ch, 1, height, width, device=device)
                                t = torch.linspace(100.0, 900.0, bs, device=device)
                                y = torch.arange(bs, device=device) % max(1, num_cls)
                                out = cal_model(x, t, context=y, use_gradient_checkpointing=False)
                                pred = out[0] if isinstance(out, tuple) else out
                                if pred.shape[1] != in_ch:
                                    pred, _ = pred.chunk(2, dim=1)
                                loss = pred.float().square().mean()
                        loss.backward()
                    total_flops = float(fc.get_total_flops())
                    if math.isfinite(total_flops) and total_flops > 0.0:
                        flops_per_sample = total_flops / float(bs)
                        return flops_per_sample * float(local_batch_size) * float(grad_mix)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and bs != candidate_sizes[-1]:
                        cal_model.zero_grad(set_to_none=True)
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        continue
                    raise
    except Exception as exc:
        logging.warning(
            "Hardware monitor: FLOPs calibration skipped (%s: %s); MFU will be omitted.",
            type(exc).__name__,
            exc,
        )
        return None
    finally:
        if cal_model is not None:
            del cal_model
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return None


def format_hw_metrics(hw_metrics: dict[str, float | str]) -> str:
    """Render compact hardware metrics for ``training.log`` (visible on web dashboard)."""
    parts = []
    if "mfu_pct" in hw_metrics:
        parts.append(f"mfu: {hw_metrics['mfu_pct']:.1f}%")
    if "gpu_util_pct" in hw_metrics:
        parts.append(f"gpu_util: {hw_metrics['gpu_util_pct']:.1f}%")
    if "gpu_mem_util_pct" in hw_metrics:
        parts.append(f"gpu_mem_util: {hw_metrics['gpu_mem_util_pct']:.1f}%")
    if "achieved_tflops" in hw_metrics:
        parts.append(f"tflops: {hw_metrics['achieved_tflops']:.1f}")
    if "step_ms" in hw_metrics:
        parts.append(f"step_ms: {hw_metrics['step_ms']:.1f}")
    if "data_ms" in hw_metrics:
        parts.append(f"data_ms: {hw_metrics['data_ms']:.1f}")
    if "imgs_per_sec" in hw_metrics:
        parts.append(f"imgs/s: {hw_metrics['imgs_per_sec']:.1f}")
    if "ram_cache_fill_pct" in hw_metrics:
        parts.append(f"ram_cache: {hw_metrics['ram_cache_fill_pct']:.1f}%")
    if "moe_gemm" in hw_metrics:
        parts.append(f"gemm: {hw_metrics['moe_gemm']}")
    return " ".join(parts)


def write_hw_metrics_to_tensorboard(writer, hw_metrics: dict[str, float | str], step: int) -> None:
    if writer is None or not hw_metrics:
        return
    key_map = (
        ("mfu_pct", "Perf/mfu_pct"),
        ("gpu_util_pct", "Perf/gpu_util_pct"),
        ("gpu_mem_util_pct", "Perf/gpu_mem_util_pct"),
        ("achieved_tflops", "Perf/achieved_tflops_per_gpu"),
        ("step_ms", "Perf/step_ms"),
        ("data_ms", "Perf/data_ms"),
        ("imgs_per_sec", "Perf/imgs_per_sec"),
        ("ram_cache_fill_pct", "Perf/ram_cache_fill_pct"),
    )
    for src_key, tb_tag in key_map:
        if src_key in hw_metrics:
            writer.add_scalar(tb_tag, float(hw_metrics[src_key]), step)


class TrainingHardwareMonitor:
    """Tracks window-averaged MFU, NVML GPU utilization, step latency, and RAM cache fill."""

    def __init__(
        self,
        *,
        device,
        rank: int,
        world_size: int,
        global_batch_size: int,
        step_flops_per_gpu: float | None = None,
        peak_tflops_per_gpu: float | None = None,
        gpu_name: str | None = None,
        enabled: bool = True,
        nvml_reader=None,
    ):
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.global_batch_size = max(1, int(global_batch_size))
        self.step_flops_per_gpu = step_flops_per_gpu
        self.peak_tflops_per_gpu = peak_tflops_per_gpu
        self.gpu_name = gpu_name
        self.enabled = bool(enabled)

        if nvml_reader is not None:
            self._nvml = nvml_reader
        elif self.enabled and self.device.type == "cuda":
            logical_idx = 0 if self.device.index is None else int(self.device.index)
            self._nvml = _NvmlReader(logical_idx)
        else:
            self._nvml = None

        self._window_start: float | None = None
        self._window_steps: int = 0
        self._window_data_sec: float = 0.0
        self._window_excluded_sec: float = 0.0
        self._gpu_util_sum: float = 0.0
        self._mem_util_sum: float = 0.0
        self._nvml_samples: int = 0
        self._ram_cache_full: bool = False

    def reset_window(self) -> None:
        self._window_start = None
        self._window_steps = 0
        self._window_data_sec = 0.0
        self._window_excluded_sec = 0.0
        self._gpu_util_sum = 0.0
        self._mem_util_sum = 0.0
        self._nvml_samples = 0

    def record_data_time(self, elapsed_sec: float) -> None:
        if not self.enabled or self._window_start is None:
            return
        if elapsed_sec > 0.0:
            self._window_data_sec += float(elapsed_sec)

    def exclude_elapsed(self, elapsed_sec: float) -> None:
        if not self.enabled or self._window_start is None:
            return
        if elapsed_sec > 0.0:
            self._window_excluded_sec += float(elapsed_sec)

    def _sample_nvml(self) -> None:
        if self._nvml is None:
            return
        sample = self._nvml.sample()
        if sample is not None:
            gpu_u, mem_u = sample
            self._gpu_util_sum += gpu_u
            self._mem_util_sum += mem_u
            self._nvml_samples += 1

    def record_step_complete(self, step: int, log_interval: int) -> None:
        if not self.enabled:
            return
        log_interval = max(1, int(log_interval))
        if self._window_start is None:
            # Exclude the very first step (JIT/warmup/allocator init) from steady-state timing.
            # One-time device sync guarantees async warmup work completes before the timer starts
            # even when resuming at a non-log_interval step.
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            self._window_start = time.perf_counter()
            self._window_steps = 0
            self._window_data_sec = 0.0
            self._window_excluded_sec = 0.0
            if step % log_interval == 0:
                self._sample_nvml()
            return

        self._window_steps += 1
        sample_stride = max(1, log_interval // 4)
        if step % sample_stride == 0 or step % log_interval == 0:
            self._sample_nvml()

    def collect_window_metrics(self, ram_cache=None) -> dict[str, float | str]:
        """Collect window-averaged metrics at a ``log_interval`` boundary.

        Must be called on all ranks at the same ``log_interval`` step when
        distributed training is active so the NVML all-reduce stays in lockstep.
        """
        if not self.enabled:
            return {}

        if self._nvml_samples == 0:
            self._sample_nvml()

        if self._nvml_samples > 0:
            local_gpu = self._gpu_util_sum / self._nvml_samples
            local_mem = self._mem_util_sum / self._nvml_samples
            local_valid = 1.0
        else:
            local_gpu = 0.0
            local_mem = 0.0
            local_valid = 0.0
        self._gpu_util_sum = 0.0
        self._mem_util_sum = 0.0
        self._nvml_samples = 0

        if dist.is_available() and dist.is_initialized() and self.world_size > 1:
            stats = torch.tensor(
                [local_gpu, local_mem, local_valid],
                dtype=torch.float64,
                device=self.device,
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            total_gpu, total_mem, total_valid = stats.tolist()
        else:
            total_gpu, total_mem, total_valid = local_gpu, local_mem, local_valid

        metrics: dict[str, float | str] = {}
        if total_valid > 0.0:
            metrics["gpu_util_pct"] = total_gpu / total_valid
            metrics["gpu_mem_util_pct"] = total_mem / total_valid

        now = time.perf_counter()
        if self._window_start is not None and self._window_steps > 0:
            elapsed = (now - self._window_start) - self._window_excluded_sec
            steps = self._window_steps
            data_sec = self._window_data_sec
            self._window_start = now
            self._window_steps = 0
            self._window_data_sec = 0.0
            self._window_excluded_sec = 0.0

            if elapsed > 1e-6:
                dt_per_step = elapsed / float(steps)
                metrics["step_ms"] = dt_per_step * 1000.0
                metrics["data_ms"] = (data_sec / float(steps)) * 1000.0
                metrics["imgs_per_sec"] = float(self.global_batch_size) / dt_per_step
                if self.step_flops_per_gpu is not None and self.step_flops_per_gpu > 0.0:
                    achieved_tflops = (self.step_flops_per_gpu / dt_per_step) / 1e12
                    metrics["achieved_tflops"] = achieved_tflops
                    if self.peak_tflops_per_gpu is not None and self.peak_tflops_per_gpu > 0.0:
                        metrics["mfu_pct"] = 100.0 * achieved_tflops / self.peak_tflops_per_gpu
        elif self._window_start is None or self._window_steps == 0:
            self._window_start = now

        if self.rank == 0 and ram_cache is not None and getattr(ram_cache, "num_samples", 0) > 0:
            if self._ram_cache_full:
                metrics["ram_cache_fill_pct"] = 100.0
            else:
                try:
                    cached = ram_cache.cached_count()
                    if cached >= ram_cache.num_samples:
                        self._ram_cache_full = True
                        metrics["ram_cache_fill_pct"] = 100.0
                    else:
                        metrics["ram_cache_fill_pct"] = 100.0 * float(cached) / float(ram_cache.num_samples)
                except OSError:
                    pass

        if self.device.type == "cuda":
            metrics["moe_gemm"] = get_cached_grouped_gemm_status(self.device)

        return metrics

    def close(self) -> None:
        if self._nvml is not None:
            self._nvml.close()
            self._nvml = None


STEP_TIMING_FWD_KEYS: tuple[str, ...] = (
    "ref_prev",
    "ref_est",
    "ref_refine",
    "ref_teacher",
    "teacher",
    "student",
)


def detect_teacher_kind(model) -> str | None:
    """Identify the clean/estimated teacher mechanism of ``model`` (or ``None``)."""
    raw_model = getattr(model, "module", model)
    teacher_input = getattr(raw_model, "teacher_input", None)
    if teacher_input in ("clean", "estimated", "estimated_null"):
        return str(teacher_input)
    if getattr(raw_model, "is_dual_route_model", False):
        return "dual"
    if getattr(raw_model, "is_clean_route_model", False):
        return "clean"
    return None


def _classify_run_pass(
    raw_model,
    *,
    grad_enabled: bool,
    ref_pass_idx: int,
    run_kwargs: dict,
) -> str:
    """Classify one internal ``DiT._run(...)`` call into a fixed timing slot."""
    moe_blocks = raw_model.moe_blocks() if hasattr(raw_model, "moe_blocks") else ()
    first_moe = moe_blocks[0] if moe_blocks else None
    phase = getattr(first_moe, "_phase", None)
    if grad_enabled or phase == "student":
        return "student"
    if phase == "teacher":
        offset = getattr(first_moe, "_teacher_batch_offset", 0)
        if offset > 0 or run_kwargs.get("output_batch_limit") is not None:
            return "ref_teacher"
        return "teacher"
    ref_mode = getattr(raw_model, "reference_mode", "previous")
    prev_mode = getattr(raw_model, "previous_state_mode", "model_velocity")
    if prev_mode == "same_noise" or ref_mode == "current":
        return "ref_est"
    if ref_mode == "current_refined":
        return "ref_est" if ref_pass_idx == 0 else "ref_refine"
    if ref_mode == "current_history":
        if ref_pass_idx == 0:
            return "ref_prev"
        if ref_pass_idx == 1:
            return "ref_est"
        return "ref_refine"
    return "ref_prev" if ref_pass_idx == 0 else "ref_est"


class StepForwardTimer:
    """Zero-overhead-on-non-log-steps timer for per-forward, backward, and total step cost.

    Activated only on ``log_interval`` steps for clean/estimated teacher models.
    On CUDA devices, records asynchronous ``torch.cuda.Event`` pairs around each
    internal ``_run(...)`` pass, backward pass, optimizer/EMA update, and per-microbatch
    compute span, synchronizing once at step end so the GPU pipeline is never stalled
    mid-step and async work from the previous step never contaminates ``step_total_ms``.
    """

    def __init__(
        self,
        *,
        device,
        rank: int = 0,
        world_size: int = 1,
        teacher_kind: str | None = None,
        enabled: bool = True,
        event_factory=None,
        sync_fn=None,
    ):
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.teacher_kind = teacher_kind
        self.enabled = bool(enabled and teacher_kind is not None)
        if event_factory is not None:
            self._use_events = True
            self._event_factory = event_factory
            self._record_event = lambda ev: ev.record()
            self._sync_fn = sync_fn
        elif self.enabled and self.device.type == "cuda" and torch.cuda.is_available():
            self._use_events = True
            self._event_factory = lambda: torch.cuda.Event(enable_timing=True)
            self._record_event = lambda ev: ev.record(
                torch.cuda.current_stream(self.device)
            )
            self._sync_fn = lambda: torch.cuda.synchronize(self.device)
        else:
            self._use_events = False
            self._event_factory = None
            self._record_event = None
            self._sync_fn = sync_fn

        self._active: bool = False
        self._reset_step_buffers()

    @property
    def active(self) -> bool:
        return self._active

    def _reset_step_buffers(self) -> None:
        self._fwd_spans: dict[str, list[tuple]] = {k: [] for k in STEP_TIMING_FWD_KEYS}
        self._bwd_spans: list[tuple] = []
        self._opt_spans: list[tuple] = []
        self._mb_spans: list[tuple] = []
        self._open_mb_start = None
        self._data_sec: float = 0.0

    def _mark(self):
        if self._use_events:
            ev = self._event_factory()
            self._record_event(ev)
            return ev
        return time.perf_counter()

    def _elapsed_ms(self, start, end) -> float:
        if self._use_events:
            return max(0.0, float(start.elapsed_time(end)))
        return max(0.0, (float(end) - float(start)) * 1000.0)

    def begin_step(self, *, active: bool) -> None:
        self._reset_step_buffers()
        self._active = bool(self.enabled and active)

    def record_data_time(self, elapsed_sec: float) -> None:
        if not self._active:
            return
        if elapsed_sec > 0.0:
            self._data_sec += float(elapsed_sec)

    def begin_microbatch_compute(self) -> None:
        if not self._active:
            return
        if self._open_mb_start is not None:
            self._mb_spans.append((self._open_mb_start, self._mark()))
        self._open_mb_start = self._mark()

    def end_microbatch_compute(self) -> None:
        if not self._active or self._open_mb_start is None:
            return
        self._mb_spans.append((self._open_mb_start, self._mark()))
        self._open_mb_start = None

    @contextlib.contextmanager
    def instrument_model(self, model):
        if not self._active:
            yield
            return
        raw_model = getattr(model, "module", model)
        if not hasattr(raw_model, "_run"):
            start = self._mark()
            try:
                yield
            finally:
                self._fwd_spans["student"].append((start, self._mark()))
            return

        had_instance_attr = "_run" in raw_model.__dict__
        orig_instance_val = raw_model.__dict__.get("_run")
        orig_run = raw_model._run
        ref_pass_idx = 0

        def timed_run(*args, **kwargs):
            nonlocal ref_pass_idx
            slot = _classify_run_pass(
                raw_model,
                grad_enabled=torch.is_grad_enabled(),
                ref_pass_idx=ref_pass_idx,
                run_kwargs=kwargs,
            )
            if slot in ("ref_prev", "ref_est", "ref_refine"):
                ref_pass_idx += 1
            start = self._mark()
            try:
                return orig_run(*args, **kwargs)
            finally:
                self._fwd_spans[slot].append((start, self._mark()))

        raw_model._run = timed_run
        try:
            yield
        finally:
            if had_instance_attr:
                raw_model._run = orig_instance_val
            else:
                raw_model.__dict__.pop("_run", None)

    @contextlib.contextmanager
    def measure_backward(self):
        if not self._active:
            yield
            return
        start = self._mark()
        try:
            yield
        finally:
            self._bwd_spans.append((start, self._mark()))

    @contextlib.contextmanager
    def measure_optimizer(self):
        if not self._active:
            yield
            return
        start = self._mark()
        try:
            yield
        finally:
            self._opt_spans.append((start, self._mark()))

    def finish_step(self, *, grad_mix: int = 1) -> dict[str, float | int | str] | None:
        if not self._active:
            return None
        grad_mix = max(1, int(grad_mix))
        try:
            if self._open_mb_start is not None:
                self._mb_spans.append((self._open_mb_start, self._mark()))
                self._open_mb_start = None
            if self._sync_fn is not None:
                self._sync_fn()

            fwd_ms = [
                sum(self._elapsed_ms(s, e) for s, e in self._fwd_spans[k])
                for k in STEP_TIMING_FWD_KEYS
            ]
            fwd_counts = [float(len(self._fwd_spans[k])) for k in STEP_TIMING_FWD_KEYS]
            fwd_total_ms = sum(fwd_ms)
            bwd_ms = sum(self._elapsed_ms(s, e) for s, e in self._bwd_spans)
            opt_ms = sum(self._elapsed_ms(s, e) for s, e in self._opt_spans)
            data_ms = self._data_sec * 1000.0
            if self._mb_spans:
                compute_ms = sum(self._elapsed_ms(s, e) for s, e in self._mb_spans)
            else:
                compute_ms = fwd_total_ms + bwd_ms + opt_ms
            step_total_ms = data_ms + compute_ms

            # Fixed-schema reduction keeps all DDP ranks in lockstep even when ranks
            # take different dropout branches (e.g., all-dropped zero-reference fallback).
            payload = [
                *fwd_ms,
                *fwd_counts,
                fwd_total_ms,
                bwd_ms,
                opt_ms,
                data_ms,
                step_total_ms,
            ]
            if dist.is_available() and dist.is_initialized() and self.world_size > 1:
                vec = torch.tensor(payload, dtype=torch.float64, device=self.device)
                dist.all_reduce(vec, op=dist.ReduceOp.SUM)
                vec /= float(self.world_size)
                payload = vec.tolist()

            n_keys = len(STEP_TIMING_FWD_KEYS)
            reduced_ms = payload[:n_keys]
            reduced_counts = payload[n_keys : 2 * n_keys]
            r_fwd_total, r_bwd, r_opt, r_data, r_total = payload[2 * n_keys :]

            metrics: dict[str, float | int | str] = {
                "teacher_kind": str(self.teacher_kind),
                "grad_mix": grad_mix,
                "fwd_passes_total": float(sum(reduced_counts)),
                "fwd_passes_per_microbatch": float(sum(reduced_counts)) / float(grad_mix),
                "fwd_total_ms": float(r_fwd_total),
                "bwd_ms": float(r_bwd),
                "opt_ms": float(r_opt),
                "data_ms": float(r_data),
                "step_total_ms": float(r_total),
            }
            for idx, key in enumerate(STEP_TIMING_FWD_KEYS):
                metrics[f"fwd_{key}_ms"] = float(reduced_ms[idx])
                metrics[f"count_{key}"] = float(reduced_counts[idx])
            return metrics
        finally:
            self._active = False
            self._reset_step_buffers()


def format_step_timing_log(step: int, timing: dict[str, float | int | str]) -> str:
    """Render a compact, parseable ``[StepTiming]`` line for ``training.log``."""
    teacher = str(timing.get("teacher_kind", "unknown"))
    grad_mix = max(1, int(timing.get("grad_mix", 1)))
    passes_per_mb = float(timing.get("fwd_passes_per_microbatch", 0.0))
    if abs(passes_per_mb - round(passes_per_mb)) < 1e-6:
        passes_str = str(int(round(passes_per_mb)))
    else:
        passes_str = f"{passes_per_mb:.2f}"
    parts = [f"[StepTiming] step={int(step)}", f"teacher={teacher}", f"fwd_passes={passes_str}"]
    if grad_mix > 1:
        parts.append(f"grad_mix={grad_mix}")
    fwd_idx = 1
    for key in STEP_TIMING_FWD_KEYS:
        if float(timing.get(f"count_{key}", 0.0)) > 0.0:
            parts.append(f"fwd{fwd_idx}_{key}_ms={float(timing[f'fwd_{key}_ms']):.2f}")
            fwd_idx += 1
    parts.append(f"fwd_total_ms={float(timing['fwd_total_ms']):.2f}")
    parts.append(f"bwd_ms={float(timing['bwd_ms']):.2f}")
    parts.append(f"opt_ms={float(timing['opt_ms']):.2f}")
    parts.append(f"data_ms={float(timing['data_ms']):.2f}")
    parts.append(f"step_total_ms={float(timing['step_total_ms']):.2f}")
    return " ".join(parts)


def write_step_timing_to_tensorboard(writer, timing: dict[str, float | int | str], step: int) -> None:
    if writer is None or not timing:
        return
    for key in STEP_TIMING_FWD_KEYS:
        if float(timing.get(f"count_{key}", 0.0)) > 0.0:
            tag_name = "student_fwd" if key == "student" else key
            writer.add_scalar(f"Perf/step_timing_{tag_name}_ms", float(timing[f"fwd_{key}_ms"]), step)
    for src_key, tb_tag in (
        ("fwd_passes_per_microbatch", "Perf/step_timing_fwd_passes"),
        ("fwd_total_ms", "Perf/step_timing_fwd_total_ms"),
        ("bwd_ms", "Perf/step_timing_bwd_ms"),
        ("opt_ms", "Perf/step_timing_opt_ms"),
        ("data_ms", "Perf/step_timing_data_ms"),
        ("step_total_ms", "Perf/step_timing_step_total_ms"),
    ):
        if src_key in timing:
            writer.add_scalar(tb_tag, float(timing[src_key]), step)
