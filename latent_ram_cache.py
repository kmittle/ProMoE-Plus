"""Shared, lazy-filled RAM cache for pre-encoded ``.latent.npz`` datasets.

During epoch 0 each sample is decoded from its ``.latent.npz`` file on demand
and written (both ``latent`` and ``latent_flip``) into a shared sparse data
file paired with a physically pre-allocated state file under
``/dev/shm/promoe_latent_ram_cache_<uid>`` (or ``PROMOE_LATENT_RAM_CACHE_DIR``).
Subsequent epochs read directly from memory-mapped RAM with zero NAS metadata
RPCs, zero zlib decompression, zero per-sample syscalls, and 100% bit-identical
outputs.

Concurrency, versioning, and crash safety across ``mp.spawn`` ranks, forked
DataLoader workers, and multiple jobs sharing one machine:
- Dataset isolation hashes the resolved root, normalized relative paths,
  per-file ``(size, mtime_ns, ino)`` metadata, and full-file SHA-256 digests of
  deterministically probed samples, while verifying ``sample_shape`` and
  ``dtype`` directly against source ``.latent.npz`` files on every startup.
- Initialization is serialized with an exclusive ``fcntl.flock`` on
  ``<cache_root>/init.lock``, accounts for sibling sparse caches' unallocated
  commitments, reserves headroom for DataLoader ``/dev/shm`` queues, and
  publishes immutable generation-versioned files (``data.<gen>.bin``,
  ``state.<gen>.bin``) atomically via ``meta.json``.
- ``state.<gen>.bin`` is physically pre-allocated (zero-filled) before publish,
  and ``data.<gen>.bin`` is only read at indices where ``state[idx] == 2``
  (already populated via ``os.pwrite``), eliminating sparse-page ``SIGBUS``
  risk even if tmpfs fills later.
- Cold-path writes acquire a non-blocking per-sample byte-range lock
  (``fcntl.lockf(LOCK_EX | LOCK_NB, 1, idx)``) on ``state.<gen>.bin``, check
  a periodic free-space safety floor (protecting PyTorch DataLoader ``/dev/shm``
  IPC even under external jobs), and write payload bytes via ``os.pwrite``
  before setting ``state[idx] = 2``.  Any ``OSError`` (e.g., ``ENOSPC``)
  disables further cache writes in that process and falls back transparently
  to direct ``.npz`` reads.
- Contract: pre-encoded ``.latent.npz`` datasets are treated as immutable for
  the duration of a training run (allowing epochs 1+ to run with zero NAS RPCs).
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import logging
import math
import mmap
import os
import struct
import threading
import uuid

import numpy as np

CACHE_FORMAT_VERSION = 2
STATE_EMPTY = 0
STATE_READY = 2

DEFAULT_RAM_CACHE_ROOT = f"/dev/shm/promoe_latent_ram_cache_{getattr(os, 'getuid', lambda: 0)()}"
ENV_RAM_CACHE_ENABLED = "PROMOE_LATENT_RAM_CACHE"
ENV_RAM_CACHE_DIR = "PROMOE_LATENT_RAM_CACHE_DIR"

_GIB = 1024 ** 3
_MIB = 1024 ** 2
_MAX_CONTENT_PROBES = 32
_COLD_WRITE_SPACE_CHECK_STRIDE = 256
_HEX_CHARS = frozenset("0123456789abcdef")


def resolve_latent_ram_cache_settings(cfg=None):
    """Resolve ``(enabled, cache_root)`` from env overrides and ``cfg``.

    Default is enabled (``True``) under ``DEFAULT_RAM_CACHE_ROOT`` (UID-scoped
    under ``/dev/shm``).
    ``PROMOE_LATENT_RAM_CACHE=0|1`` overrides ``cfg.latent_ram_cache``.
    ``PROMOE_LATENT_RAM_CACHE_DIR`` overrides ``cfg.latent_ram_cache_dir``.
    """
    cfg_enabled = True if cfg is None else getattr(cfg, "latent_ram_cache", True)
    if not isinstance(cfg_enabled, bool):
        raise ValueError(
            f"latent_ram_cache must be a boolean, got {cfg_enabled!r} ({type(cfg_enabled).__name__})"
        )
    env_enabled = os.environ.get(ENV_RAM_CACHE_ENABLED, "").strip()
    if env_enabled:
        if env_enabled not in {"0", "1"}:
            raise ValueError(
                f"{ENV_RAM_CACHE_ENABLED} must be '0' or '1', got {env_enabled!r}"
            )
        enabled = env_enabled == "1"
    else:
        enabled = cfg_enabled

    env_dir = os.environ.get(ENV_RAM_CACHE_DIR, "").strip()
    cfg_dir = None if cfg is None else getattr(cfg, "latent_ram_cache_dir", None)
    if env_dir:
        cache_root = env_dir
    elif cfg_dir is not None:
        if not isinstance(cfg_dir, (str, os.PathLike)) or not str(cfg_dir).strip():
            raise ValueError(f"latent_ram_cache_dir must be a non-empty path or None, got {cfg_dir!r}")
        cache_root = str(cfg_dir).strip()
    else:
        cache_root = DEFAULT_RAM_CACHE_ROOT
    return enabled, cache_root


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_generation(gen) -> bool:
    return isinstance(gen, str) and len(gen) == 16 and all(c in _HEX_CHARS for c in gen)


def _probe_indices(num_samples: int, max_probes: int = _MAX_CONTENT_PROBES) -> list[int]:
    if num_samples <= 0:
        return []
    if num_samples <= max_probes:
        return list(range(num_samples))
    seen = set()
    indices = []
    for i in range(max_probes):
        idx = int(round(i * (num_samples - 1) / (max_probes - 1)))
        if idx not in seen:
            seen.add(idx)
            indices.append(idx)
    return indices


def _paths_fingerprint(
    latent_dir: str,
    latent_paths: list[str],
    file_stats: list[tuple[int, int, int]] | None = None,
) -> str:
    """Compute a dataset version SHA-256 over paths, file stats, and probed bytes."""
    digest = hashlib.sha256()
    resolved_root = os.path.realpath(latent_dir)
    num_samples = len(latent_paths)
    digest.update(struct.pack("<II", CACHE_FORMAT_VERSION, num_samples))
    digest.update(resolved_root.encode("utf-8"))
    digest.update(b"\0")

    # Normalize each entry relative to latent_dir (raw, absolute, or realpath)
    # using pure string ops so symlinked roots hash identically between run 1
    # (os.scandir) and run 2 (Path.resolve() via latent_paths_cache.txt).
    raw_root = os.path.normpath(latent_dir)
    abs_root = os.path.normpath(os.path.abspath(latent_dir))
    prefix_set = {
        candidate.rstrip(os.sep) + os.sep
        for candidate in (resolved_root, abs_root, raw_root)
    }
    prefixes = tuple(sorted(prefix_set, key=len, reverse=True))

    use_precollected_stats = file_stats is not None and len(file_stats) == num_samples
    for idx, path in enumerate(latent_paths):
        rel = None
        for prefix in prefixes:
            if path.startswith(prefix):
                rel = path[len(prefix):]
                break
        if rel is None:
            norm_p = os.path.normpath(os.path.abspath(path))
            for prefix in prefixes:
                if norm_p.startswith(prefix):
                    rel = norm_p[len(prefix):]
                    break
            if rel is None:
                rel = norm_p
        elif "//" in rel or "/." in rel or rel.startswith(".") or rel.startswith(os.sep):
            rel = os.path.normpath(rel.lstrip(os.sep))

        if use_precollected_stats:
            st_size, st_mtime_ns, st_ino = file_stats[idx]
        else:
            st = os.stat(path)
            st_size, st_mtime_ns, st_ino = int(st.st_size), int(st.st_mtime_ns), int(st.st_ino)

        encoded = rel.encode("utf-8")
        digest.update(struct.pack("<I", len(encoded)))
        digest.update(encoded)
        digest.update(struct.pack("<QqQ", st_size, st_mtime_ns, st_ino))

    # Hash full raw bytes of deterministically spaced files so in-place
    # re-encoding (even with preserved mtime/size) always gets a new cache.
    for idx in _probe_indices(num_samples):
        file_digest = hashlib.sha256()
        total_bytes = 0
        with open(latent_paths[idx], "rb") as f:
            while True:
                chunk = f.read(1 << 16)
                if not chunk:
                    break
                total_bytes += len(chunk)
                file_digest.update(chunk)
        digest.update(struct.pack("<IQ", idx, total_bytes))
        digest.update(file_digest.digest())

    return digest.hexdigest()


def _mem_available_bytes() -> int | None:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        return None
    return None


def _is_tmpfs_path(path: str) -> bool:
    real = os.path.realpath(path)
    if real == "/dev/shm" or real.startswith("/dev/shm/"):
        return True
    try:
        best_mount = ""
        best_fstype = ""
        with open("/proc/mounts", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mount_point, fstype = parts[1], parts[2]
                if (
                    real == mount_point
                    or (mount_point == "/" and real.startswith("/"))
                    or real.startswith(mount_point.rstrip("/") + "/")
                ):
                    if len(mount_point) >= len(best_mount):
                        best_mount = mount_point
                        best_fstype = fstype
        return best_fstype in {"tmpfs", "ramfs"}
    except OSError:
        return False


def _validate_sample_shape(shape) -> tuple[int, ...]:
    if not isinstance(shape, (list, tuple)) or len(shape) == 0:
        raise ValueError(f"Invalid latent sample_shape: {shape!r}")
    dims = []
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or int(dim) <= 0:
            raise ValueError(f"Invalid non-positive dimension in sample_shape: {shape!r}")
        dims.append(int(dim))
    return tuple(dims)


def _validate_sample_dtype(dtype) -> np.dtype:
    dt = np.dtype(dtype)
    if (
        dt.hasobject
        or dt.names is not None
        or dt.subdtype is not None
        or dt.itemsize <= 0
        or dt.kind not in {"f", "i", "u", "b"}
    ):
        raise ValueError(f"Unsupported latent dtype for RAM cache: {dt!r}")
    return dt


def _probe_sample_spec(latent_path: str) -> tuple[tuple[int, ...], str]:
    with np.load(latent_path) as npz_data:
        if "latent" not in npz_data or "latent_flip" not in npz_data:
            raise KeyError(
                f"Expected both 'latent' and 'latent_flip' in {latent_path}"
            )
        latent = npz_data["latent"]
        latent_flip = npz_data["latent_flip"]
        if latent.shape != latent_flip.shape or latent.dtype != latent_flip.dtype:
            raise ValueError(
                f"Mismatched latent/latent_flip spec in {latent_path}: "
                f"{latent.shape}/{latent.dtype} vs {latent_flip.shape}/{latent_flip.dtype}"
            )
        shape = _validate_sample_shape(latent.shape)
        dtype = _validate_sample_dtype(latent.dtype)
        return shape, dtype.str


def _read_single_key(latent_path: str, latent_key: str) -> np.ndarray:
    with np.load(latent_path) as npz_data:
        return np.array(npz_data[latent_key], copy=True)


def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        n = os.pwrite(fd, view[written:], offset + written)
        if n <= 0:
            raise OSError(errno.EIO, "Short pwrite to latent RAM cache")
        written += n


def _preallocate_zero_file(fd: int, size: int) -> None:
    """Physically allocate and zero-fill ``size`` bytes so reads never hit sparse holes."""
    if size <= 0:
        return
    if hasattr(os, "posix_fallocate"):
        try:
            os.posix_fallocate(fd, 0, size)
            return
        except OSError as exc:
            if exc.errno not in {errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL}:
                raise
    zero_chunk = bytes(min(size, 1 << 20))
    offset = 0
    while offset < size:
        to_write = min(len(zero_chunk), size - offset)
        _pwrite_all(fd, zero_chunk[:to_write], offset)
        offset += to_write


def _cleanup_stale_cache_dir(cache_dir: str) -> None:
    try:
        entries = list(os.scandir(cache_dir))
    except OSError:
        return
    for entry in entries:
        name = entry.name
        if (
            name in {"meta.json", "data.bin", "state.bin"}
            or name.endswith(".tmp")
            or (name.startswith("data.") and name.endswith(".bin"))
            or (name.startswith("state.") and name.endswith(".bin"))
        ):
            try:
                os.unlink(entry.path)
            except FileNotFoundError:
                pass


def _sibling_unallocated_bytes(cache_root: str, exclude_cache_dir: str) -> int:
    """Estimate unallocated logical bytes already committed by sibling sparse caches."""
    total = 0
    exclude_real = os.path.realpath(exclude_cache_dir)
    try:
        entries = list(os.scandir(cache_root))
    except OSError:
        return 0
    for entry in entries:
        if not entry.name.startswith("latents_"):
            continue
        try:
            if not entry.is_dir(follow_symlinks=False):
                continue
            if os.path.realpath(entry.path) == exclude_real:
                continue
            meta_path = os.path.join(entry.path, "meta.json")
            if not os.path.isfile(meta_path):
                continue
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if not isinstance(meta, dict):
                continue
            gen = meta.get("generation")
            if not _is_valid_generation(gen):
                continue
            for prefix in ("data", "state"):
                p = os.path.join(entry.path, f"{prefix}.{gen}.bin")
                if os.path.isfile(p):
                    st = os.stat(p)
                    total += max(0, st.st_size - st.st_blocks * 512)
        except (OSError, ValueError, TypeError):
            continue
    return total


class SharedLatentRamCache:
    """Process-safe lazy-filled shared RAM cache backed by generation-bound mmap files."""

    def __init__(
        self,
        cache_dir: str,
        num_samples: int,
        sample_shape: tuple[int, ...],
        dtype_str: str,
        paths_sha256: str,
        generation: str,
        data_ino: int,
        state_ino: int,
        reused_existing: bool = False,
        initial_cached: int = 0,
    ):
        if not _is_valid_generation(generation):
            raise ValueError(f"Invalid cache generation id: {generation!r}")
        self.cache_dir = cache_dir
        self.generation = generation
        self.data_path = os.path.join(cache_dir, f"data.{generation}.bin")
        self.state_path = os.path.join(cache_dir, f"state.{generation}.bin")
        self.meta_path = os.path.join(cache_dir, "meta.json")
        self.data_ino = int(data_ino)
        self.state_ino = int(state_ino)
        self.num_samples = int(num_samples)
        self.sample_shape = _validate_sample_shape(sample_shape)
        self.dtype = _validate_sample_dtype(dtype_str)
        self.dtype_str = self.dtype.str
        self.paths_sha256 = paths_sha256
        self.reused_existing = reused_existing
        self.initial_cached = int(initial_cached)

        self.sample_elems = math.prod(self.sample_shape)
        self.sample_nbytes = self.sample_elems * self.dtype.itemsize
        self.pair_nbytes = 2 * self.sample_nbytes
        self.total_data_nbytes = self.num_samples * self.pair_nbytes
        self.total_state_nbytes = self.num_samples
        total_needed = self.total_data_nbytes + self.total_state_nbytes
        self.min_free_floor_bytes = min(4 * _GIB, max(16 * _MIB, int(total_needed * 0.05)))

        # Per-process runtime handles; never shared across fork/spawn.
        self._owner_pid: int | None = None
        self._data_fd: int | None = None
        self._state_fd: int | None = None
        self._data_mm: mmap.mmap | None = None
        self._state_mm: mmap.mmap | None = None
        self._data_arr: np.ndarray | None = None
        self._state_arr: np.ndarray | None = None
        self._writes_disabled: bool = False
        self._cache_disabled: bool = False
        self._writes_since_space_check: int = 0
        self._open_lock = threading.Lock()

    @classmethod
    def open_or_create(
        cls,
        latent_dir: str,
        latent_paths: list[str],
        cache_root: str,
        file_stats: list[tuple[int, int, int]] | None = None,
    ) -> "SharedLatentRamCache | None":
        """Create or attach to the shared cache, or return ``None`` on fallback."""
        num_samples = len(latent_paths)
        if num_samples == 0:
            return None

        try:
            paths_sha256 = _paths_fingerprint(latent_dir, latent_paths, file_stats=file_stats)
        except OSError as exc:
            logging.warning(
                "Latent RAM cache disabled: failed to fingerprint latent dataset under %s (%s); "
                "falling back to direct .npz reads.",
                latent_dir,
                exc,
            )
            return None

        # Always verify source shape/dtype against the live dataset before reusing metadata.
        try:
            src_shape, src_dtype_str = _probe_sample_spec(latent_paths[0])
        except Exception as exc:
            logging.warning(
                "Latent RAM cache disabled: could not inspect first latent %s (%s); "
                "falling back to direct .npz reads.",
                latent_paths[0],
                exc,
            )
            return None

        resolved_dir = os.path.realpath(latent_dir)
        cache_dir = os.path.join(cache_root, f"latents_{paths_sha256[:16]}")
        root_lock_path = os.path.join(cache_root, "init.lock")
        meta_path = os.path.join(cache_dir, "meta.json")

        dtype = _validate_sample_dtype(src_dtype_str)
        expected_data = num_samples * 2 * math.prod(src_shape) * dtype.itemsize
        total_needed = expected_data + num_samples
        reserve_bytes = min(16 * _GIB, max(16 * _MIB, int(total_needed * 0.10)))

        lock_fd = None
        tmp_meta = None
        created_files: list[str] = []
        try:
            if cache_root == DEFAULT_RAM_CACHE_ROOT:
                os.makedirs(cache_root, mode=0o700, exist_ok=True)
            else:
                os.makedirs(cache_root, exist_ok=True)
            lock_fd = os.open(root_lock_path, os.O_CREAT | os.O_RDWR, 0o666)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)

            os.makedirs(cache_dir, exist_ok=True)
            is_tmpfs = _is_tmpfs_path(cache_dir)

            reused = False
            generation = None
            data_ino = None
            state_ino = None
            data_path = None
            state_path = None
            initial_cached = 0

            if os.path.isfile(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    if (
                        isinstance(meta, dict)
                        and _is_strict_int(meta.get("version"))
                        and meta.get("version") == CACHE_FORMAT_VERSION
                        and meta.get("paths_sha256") == paths_sha256
                        and meta.get("latent_dir") == resolved_dir
                        and _is_strict_int(meta.get("num_samples"))
                        and meta.get("num_samples") == num_samples
                        and isinstance(meta.get("sample_shape"), list)
                        and isinstance(meta.get("dtype_str"), str)
                        and _is_valid_generation(meta.get("generation"))
                        and _is_strict_int(meta.get("data_ino"))
                        and _is_strict_int(meta.get("state_ino"))
                    ):
                        cand_shape = _validate_sample_shape(meta["sample_shape"])
                        cand_dtype = _validate_sample_dtype(meta["dtype_str"])
                        cand_gen = meta["generation"]
                        cand_data_path = os.path.join(cache_dir, f"data.{cand_gen}.bin")
                        cand_state_path = os.path.join(cache_dir, f"state.{cand_gen}.bin")
                        if (
                            cand_shape == src_shape
                            and cand_dtype.str == src_dtype_str
                            and os.path.isfile(cand_data_path)
                            and os.path.isfile(cand_state_path)
                            and os.access(cand_data_path, os.R_OK | os.W_OK)
                            and os.access(cand_state_path, os.R_OK | os.W_OK)
                        ):
                            data_st = os.stat(cand_data_path)
                            state_st = os.stat(cand_state_path)
                            if (
                                expected_data > 0
                                and data_st.st_ino == meta["data_ino"]
                                and state_st.st_ino == meta["state_ino"]
                                and data_st.st_size == expected_data
                                and state_st.st_size == num_samples
                                and (not is_tmpfs or state_st.st_blocks * 512 >= num_samples)
                            ):
                                generation = cand_gen
                                data_ino = int(data_st.st_ino)
                                state_ino = int(state_st.st_ino)
                                data_path = cand_data_path
                                state_path = cand_state_path
                                initial_cached = cls._count_ready(state_path, num_samples)
                                reused = True
                except (OSError, ValueError, TypeError, KeyError, AttributeError):
                    reused = False

            if not reused:
                # Reclaim any invalid/stale generation files inside cache_dir before
                # checking available space so broken caches cannot cause false ENOSPC.
                _cleanup_stale_cache_dir(cache_dir)
                initial_cached = 0

            # A 100%-prewarmed cache requires zero additional page allocations.
            if not (reused and initial_cached == num_samples):
                already_alloc = 0
                if reused and data_path is not None and state_path is not None:
                    try:
                        already_alloc = min(
                            total_needed,
                            os.stat(data_path).st_blocks * 512 + os.stat(state_path).st_blocks * 512,
                        )
                    except OSError:
                        already_alloc = 0
                remaining_needed = max(0, total_needed - already_alloc)
                sibling_unalloc = _sibling_unallocated_bytes(cache_root, cache_dir)

                st = os.statvfs(cache_dir)
                fs_avail = max(0, st.f_bavail * st.f_frsize - sibling_unalloc)
                if fs_avail < remaining_needed + reserve_bytes:
                    logging.warning(
                        "Latent RAM cache disabled: %s has %.2f GiB effective free "
                        "(sibling reserved %.2f GiB), need %.2f GiB (+ %.2f GiB headroom). "
                        "Set %s to a larger tmpfs/NVMe directory or increase /dev/shm size; "
                        "falling back to direct .npz reads.",
                        cache_dir,
                        fs_avail / _GIB,
                        sibling_unalloc / _GIB,
                        remaining_needed / _GIB,
                        reserve_bytes / _GIB,
                        ENV_RAM_CACHE_DIR,
                    )
                    return None

                if is_tmpfs:
                    mem_avail = _mem_available_bytes()
                    if mem_avail is not None:
                        eff_mem_avail = max(0, mem_avail - sibling_unalloc)
                        if eff_mem_avail < remaining_needed + reserve_bytes:
                            logging.warning(
                                "Latent RAM cache disabled: effective MemAvailable is %.2f GiB "
                                "(sibling reserved %.2f GiB), need %.2f GiB (+ %.2f GiB headroom); "
                                "falling back to direct .npz reads.",
                                eff_mem_avail / _GIB,
                                sibling_unalloc / _GIB,
                                remaining_needed / _GIB,
                                reserve_bytes / _GIB,
                            )
                            return None

            if not reused:
                generation = uuid.uuid4().hex[:16]
                data_path = os.path.join(cache_dir, f"data.{generation}.bin")
                state_path = os.path.join(cache_dir, f"state.{generation}.bin")

                data_fd = os.open(data_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o666)
                created_files.append(data_path)
                try:
                    os.ftruncate(data_fd, expected_data)
                    data_ino = int(os.fstat(data_fd).st_ino)
                finally:
                    os.close(data_fd)

                state_fd = os.open(state_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o666)
                created_files.append(state_path)
                try:
                    # Physically pre-allocate zeroed state pages so read-only mmap reads
                    # never fault sparse holes on tmpfs even if free space runs out later.
                    _preallocate_zero_file(state_fd, num_samples)
                    state_ino = int(os.fstat(state_fd).st_ino)
                finally:
                    os.close(state_fd)

                meta_payload = {
                    "version": CACHE_FORMAT_VERSION,
                    "latent_dir": resolved_dir,
                    "paths_sha256": paths_sha256,
                    "num_samples": num_samples,
                    "sample_shape": list(src_shape),
                    "dtype_str": src_dtype_str,
                    "generation": generation,
                    "data_ino": data_ino,
                    "state_ino": state_ino,
                }
                tmp_meta = f"{meta_path}.{os.getpid()}.tmp"
                with open(tmp_meta, "w", encoding="utf-8") as f:
                    json.dump(meta_payload, f, sort_keys=True)
                os.replace(tmp_meta, meta_path)
                tmp_meta = None
                created_files.clear()

            return cls(
                cache_dir=cache_dir,
                num_samples=num_samples,
                sample_shape=src_shape,
                dtype_str=src_dtype_str,
                paths_sha256=paths_sha256,
                generation=generation,
                data_ino=data_ino,
                state_ino=state_ino,
                reused_existing=reused,
                initial_cached=initial_cached,
            )
        except OSError as exc:
            if tmp_meta is not None:
                try:
                    os.unlink(tmp_meta)
                except OSError:
                    pass
            for path in created_files:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            logging.warning(
                "Latent RAM cache disabled: failed to initialize cache under %s (%s); "
                "falling back to direct .npz reads.",
                cache_dir,
                exc,
            )
            return None
        finally:
            if lock_fd is not None:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(lock_fd)
                except OSError:
                    pass

    @staticmethod
    def _count_ready(state_path: str, num_samples: int) -> int:
        if num_samples <= 0:
            return 0
        count = 0
        remaining = num_samples
        with open(state_path, "rb") as f:
            while remaining > 0:
                chunk = f.read(min(remaining, 1 << 20))
                if not chunk:
                    break
                count += chunk.count(STATE_READY)
                remaining -= len(chunk)
        return count

    def cached_count(self) -> int:
        """Current number of cached samples (across all ranks/workers)."""
        return self._count_ready(self.state_path, self.num_samples)

    def _ensure_open(self) -> None:
        pid = os.getpid()
        if self._owner_pid == pid and self._data_arr is not None and self._state_arr is not None:
            return
        with self._open_lock:
            if self._owner_pid == pid and self._data_arr is not None and self._state_arr is not None:
                return
            self.close()
            data_fd = None
            state_fd = None
            data_mm = None
            state_mm = None
            data_arr = None
            state_arr = None
            try:
                data_fd = os.open(self.data_path, os.O_RDWR)
                state_fd = os.open(self.state_path, os.O_RDWR)
                data_st = os.fstat(data_fd)
                state_st = os.fstat(state_fd)
                if (
                    data_st.st_ino != self.data_ino
                    or state_st.st_ino != self.state_ino
                    or data_st.st_size != self.total_data_nbytes
                    or state_st.st_size != self.total_state_nbytes
                ):
                    raise OSError(
                        errno.ESTALE,
                        f"Latent RAM cache generation {self.generation} changed or truncated",
                    )
                data_mm = mmap.mmap(data_fd, self.total_data_nbytes, access=mmap.ACCESS_READ)
                state_mm = mmap.mmap(state_fd, self.total_state_nbytes, access=mmap.ACCESS_READ)
                data_arr = np.frombuffer(data_mm, dtype=self.dtype).reshape(
                    (self.num_samples, 2, *self.sample_shape)
                )
                state_arr = np.frombuffer(state_mm, dtype=np.uint8, count=self.num_samples)
            except Exception:
                data_arr = None
                state_arr = None
                for mm in (state_mm, data_mm):
                    if mm is not None:
                        try:
                            mm.close()
                        except Exception:
                            pass
                for fd in (state_fd, data_fd):
                    if fd is not None:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                raise
            self._owner_pid = pid
            self._data_fd = data_fd
            self._state_fd = state_fd
            self._data_mm = data_mm
            self._state_mm = state_mm
            self._data_arr = data_arr
            self._state_arr = state_arr

    def close(self) -> None:
        self._data_arr = None
        self._state_arr = None
        for attr in ("_data_mm", "_state_mm"):
            mm = getattr(self, attr, None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
                setattr(self, attr, None)
        for attr in ("_data_fd", "_state_fd"):
            fd = getattr(self, attr, None)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, attr, None)
        self._owner_pid = None

    def __getstate__(self):
        state = dict(self.__dict__)
        for attr in (
            "_owner_pid",
            "_data_fd",
            "_state_fd",
            "_data_mm",
            "_state_mm",
            "_data_arr",
            "_state_arr",
            "_open_lock",
        ):
            state[attr] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open_lock = threading.Lock()

    def __del__(self):
        self.close()

    def get(self, idx: int, latent_path: str, use_flip: bool) -> np.ndarray:
        """Return an owned contiguous numpy array bit-identical to ``np.load``."""
        flip_idx = 1 if use_flip else 0
        latent_key = "latent_flip" if use_flip else "latent"
        if self._cache_disabled:
            return _read_single_key(latent_path, latent_key)
        try:
            self._ensure_open()
        except (OSError, ValueError) as exc:
            self._cache_disabled = True
            logging.warning(
                "Latent RAM cache open failed on %s (%s); disabling cache in pid %d "
                "and falling back to direct .npz reads.",
                self.cache_dir,
                exc,
                os.getpid(),
            )
            return _read_single_key(latent_path, latent_key)

        # Hot path (epochs 1+): zero locks, zero syscalls, zero NAS/zlib.
        if self._state_arr[idx] == STATE_READY:
            return np.array(self._data_arr[idx, flip_idx], copy=True)

        if self._writes_disabled:
            return _read_single_key(latent_path, latent_key)

        locked = False
        try:
            fcntl.lockf(self._state_fd, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, idx)
            locked = True
        except BlockingIOError:
            locked = False
        except OSError:
            locked = False

        if not locked:
            return _read_single_key(latent_path, latent_key)

        try:
            if self._state_arr[idx] == STATE_READY:
                return np.array(self._data_arr[idx, flip_idx], copy=True)

            with np.load(latent_path) as npz_data:
                requested = np.array(npz_data[latent_key], copy=True)
                other_key = "latent" if use_flip else "latent_flip"
                other = None
                if other_key in npz_data:
                    try:
                        other = np.array(npz_data[other_key], copy=True)
                    except Exception:
                        other = None

            if (
                other is not None
                and requested.shape == self.sample_shape
                and requested.dtype == self.dtype
                and other.shape == self.sample_shape
                and other.dtype == self.dtype
            ):
                normal_arr = other if use_flip else requested
                flip_arr = requested if use_flip else other
                payload = (
                    np.ascontiguousarray(normal_arr).tobytes()
                    + np.ascontiguousarray(flip_arr).tobytes()
                )
                try:
                    if self._writes_since_space_check % _COLD_WRITE_SPACE_CHECK_STRIDE == 0:
                        st = os.statvfs(self.cache_dir)
                        fs_avail = st.f_bavail * st.f_frsize
                        if fs_avail < self.min_free_floor_bytes:
                            self._writes_disabled = True
                            logging.warning(
                                "Latent RAM cache pausing writes in pid %d: %s free space %.2f GiB "
                                "dropped below %.2f GiB DataLoader IPC safety floor; keeping cached "
                                "reads active and falling back to direct .npz reads for misses.",
                                os.getpid(),
                                self.cache_dir,
                                fs_avail / _GIB,
                                self.min_free_floor_bytes / _GIB,
                            )
                            return requested
                    _pwrite_all(self._data_fd, payload, idx * self.pair_nbytes)
                    # Payload is committed to the file's page cache before ready is published;
                    # writing state via pwrite keeps both mmaps read-only and SIGBUS-free.
                    _pwrite_all(self._state_fd, bytes((STATE_READY,)), idx)
                    self._writes_since_space_check += 1
                except OSError as exc:
                    self._writes_disabled = True
                    logging.warning(
                        "Latent RAM cache write failed on %s (%s); disabling further cache "
                        "writes in pid %d and falling back to direct .npz reads.",
                        self.data_path,
                        exc,
                        os.getpid(),
                    )
            return requested
        finally:
            try:
                fcntl.lockf(self._state_fd, fcntl.LOCK_UN, 1, idx)
            except OSError:
                pass
