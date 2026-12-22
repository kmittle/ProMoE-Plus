"""Shared launch, checkpoint visibility and VAE initialization for train and sample."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
import fcntl
import os
from pathlib import Path
import tempfile
import time
import uuid

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistributedRuntime:
    launcher: str
    node_rank: int
    num_nodes: int
    local_rank: int
    local_world_size: int
    global_rank: int
    world_size: int
    master_addr: str
    master_port: str
    is_worker: bool


def resolve_distributed_launch(local_gpu_ids=None, *, expected_world_size=None):
    """Resolve once in main. Only a single-host parent may change device visibility."""
    env = os.environ
    launcher = env.get("PROMOE_LAUNCHER")
    if launcher is None:
        launcher = "spawn"
        if "LOCAL_RANK" in env:
            if not any(k in env for k in ("ROLE_RANK", "TORCHELASTIC_RUN_ID", "GROUP_RANK")):
                raise ValueError("Ambiguous LOCAL_RANK, set PROMOE_LAUNCHER=spawn or torchrun")
            launcher = "torchrun"
    if launcher == "spawn":
        from utils import find_free_port

        # An outer elastic job may have exported its own TCPStore policy.
        # Spawn rank zero has to create a new store at the local free port.
        for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "NODE_RANK",
                    "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE", "TORCHELASTIC_USE_AGENT_STORE"):
            env.pop(key, None)
        if local_gpu_ids is not None:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, local_gpu_ids))
            count = len(local_gpu_ids)
        else:
            count = torch.cuda.device_count()
        if count < 1:
            raise ValueError("At least one local GPU is required")
        env["MASTER_ADDR"] = "localhost"
        env["MASTER_PORT"] = str(find_free_port())
        return DistributedRuntime(launcher, 0, 1, 0, count, 0, count,
                                  env["MASTER_ADDR"], env["MASTER_PORT"], False)
    if launcher != "torchrun":
        raise ValueError(f"Unknown PROMOE_LAUNCHER={launcher!r}")

    required = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
    missing = [k for k in required if not env.get(k, "").strip()]
    if missing:
        raise ValueError(f"Incomplete torchrun environment, missing {missing}")
    rank, size, local_rank, count = (int(env[k]) for k in required[:4])
    if not (0 <= local_rank < count <= size and 0 <= rank < size and size % count == 0):
        raise ValueError(f"Invalid torchrun topology: {rank}/{size}, local {local_rank}/{count}")
    node = rank // count
    if rank != node * count + local_rank:
        raise ValueError("RANK and LOCAL_RANK disagree")
    for key, expected in (("GROUP_RANK", node), ("NODE_RANK", node), ("PROMOE_NNODES", size // count)):
        if key in env and int(env[key]) != expected:
            raise ValueError(f"{key} conflicts with torchrun topology")
    if not 0 < int(env["MASTER_PORT"]) <= 65535:
        raise ValueError("Invalid MASTER_PORT")
    if expected_world_size is not None and size != expected_world_size:
        raise ValueError(f"WORLD_SIZE={size} disagrees with gpu_ids count {expected_world_size}")
    return DistributedRuntime(launcher, node, size // count, local_rank, count,
                              rank, size, env["MASTER_ADDR"], env["MASTER_PORT"], True)


def runtime_for_spawn_worker(parent_runtime, gpu):
    if parent_runtime.is_worker or not 0 <= gpu < parent_runtime.local_world_size:
        raise ValueError("Invalid spawn parent or local GPU index")
    return replace(parent_runtime, is_worker=True, local_rank=gpu,
                   global_rank=parent_runtime.node_rank * parent_runtime.local_world_size + gpu)


def init_distributed_process_group(runtime, backend=None, timeout_seconds=None):
    backend = backend or "nccl"
    if backend == "nccl":
        torch.cuda.set_device(runtime.local_rank)
    if timeout_seconds is None:
        timeout_seconds = int(os.environ.get("PROMOE_DIST_TIMEOUT_SEC", "18000"))
    if timeout_seconds <= 0:
        raise ValueError("PROMOE_DIST_TIMEOUT_SEC must be positive")
    options = {}
    if runtime.launcher == "spawn":
        options.update(rank=runtime.global_rank, world_size=runtime.world_size)
    dist.init_process_group(backend=backend, timeout=timedelta(seconds=timeout_seconds), **options)
    if (dist.get_rank(), dist.get_world_size()) != (runtime.global_rank, runtime.world_size):
        raise RuntimeError("Process group disagrees with requested rank/world size")


def worker_runtime(cfg, gpu):
    runtime = cfg.runtime
    if not runtime.is_worker:
        runtime = runtime_for_spawn_worker(runtime, gpu)
    cfg.runtime = runtime
    cfg.gpu = runtime.local_rank
    cfg.rank = runtime.global_rank
    cfg.world_size = runtime.world_size
    cfg.gpus_per_machine = runtime.local_world_size
    cfg.pmi_rank, cfg.pmi_world_size = runtime.node_rank, runtime.num_nodes
    return runtime


def require_agreement(phase, value):
    if dist.is_initialized() and dist.get_world_size() > 1:
        values = [None] * dist.get_world_size()
        dist.all_gather_object(values, value)
        if any(item != values[0] for item in values):
            raise RuntimeError(f"{phase} differs across ranks: {values}")


@contextmanager
def collective_guard(phase):
    """Finish local work and report failures before entering the next collective."""
    error = None
    try:
        yield
    except Exception as exc:
        if not dist.is_initialized() or dist.get_world_size() == 1:
            raise
        error = f"{type(exc).__name__}: {exc}"
    if dist.is_initialized() and dist.get_world_size() > 1:
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
        failures = [f"rank {i}: {e}" for i, e in enumerate(errors) if e is not None]
        if failures:
            raise RuntimeError(f"{phase} failed: " + " | ".join(failures))


def wait_readable(path, timeout=60):
    deadline = time.monotonic() + timeout
    while True:
        try:
            with open(path, "rb") as stream:
                if stream.read(1):
                    return
        except FileNotFoundError:
            pass
        if time.monotonic() >= deadline:
            raise FileNotFoundError(f"Missing or empty checkpoint: {path}")
        time.sleep(0.1)


def _vae_complete(path):
    try:
        return (path / "config.json").stat().st_size > 0 and any(
            f.stat().st_size > 0 for f in path.iterdir() if f.suffix in (".bin", ".safetensors")
        )
    except FileNotFoundError:
        return False


def _publish_vae(vae_id, target, load_vae_fn):
    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent / (target.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _vae_complete(target):
            return
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".vae-") as stage:
            load_vae_fn(vae_id, local_root=stage)
            ready = Path(stage) / target.name
            if not _vae_complete(ready):
                raise RuntimeError(f"Incomplete VAE cache for {vae_id}")
            if _vae_complete(target):
                return
            if target.exists():
                target.rename(target.with_name(target.name + ".incomplete-" + uuid.uuid4().hex))
            try:
                ready.rename(target)
            except OSError:
                if not _vae_complete(target):
                    raise


def prepare_vae_cache(vae_id, vae_path, runtime, load_vae_fn, *, local_root="pretrained_ckpt/vae",
                      node_local=False, timeout=60):
    """Use an existing NAS directory read-only. Publish only on the designated leader."""
    explicit = vae_path is not None
    target = Path(vae_path) if explicit else Path(local_root) / vae_id.replace("/", "--")
    leader = runtime.local_rank == 0 if node_local else runtime.global_rank == 0
    with collective_guard("VAE publication"):
        if explicit and not _vae_complete(target):
            raise FileNotFoundError(f"Incomplete explicit VAE directory: {target}")
        if not explicit and leader and not _vae_complete(target):
            _publish_vae(vae_id, target, load_vae_fn)
    if dist.is_initialized():
        dist.barrier()
    with collective_guard("VAE load"):
        deadline = time.monotonic() + timeout
        while not _vae_complete(target):
            if time.monotonic() >= deadline:
                raise FileNotFoundError(f"VAE not visible: {target}")
            time.sleep(0.1)
        return load_vae_fn(vae_id, vae_path=str(target))
