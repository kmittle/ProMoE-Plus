"""Uncompressed reference features with non-blocking, cross-host publication."""

from contextlib import contextmanager, suppress
import errno
import json
import math
import os
from pathlib import Path
import socket
import time
import uuid

import numpy as np


_LINK_FALLBACK_ERRNOS = frozenset({
    errno.EPERM, errno.EACCES, errno.EXDEV,
    getattr(errno, "ENOTSUP", errno.EOPNOTSUPP), errno.EOPNOTSUPP,
})


def add_cache_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ref-cache", help="Override the reference feature cache path")
    group.add_argument("--no-ref-cache", action="store_true", help="Compute the reference directly")
    parser.add_argument("--prepare-ref-cache", action="store_true",
                        help="Prepare the reference cache and exit without evaluating samples")


def _reference_relpath(ref_path, cache_path):
    if cache_path is None:
        return os.path.basename(ref_path)
    try:
        return os.path.relpath(
            os.path.realpath(ref_path),
            os.path.realpath(Path(cache_path).parent),
        )
    except ValueError:
        return os.path.basename(ref_path)


def cache_metadata(
    ref_path, num_samples, nhood_sizes, pool_dim=2048, spatial_dim=17 * 17 * 7,
    *, cache_path=None, device="unknown", tf_version="unknown",
):
    ref_stat = os.stat(ref_path)
    return dict(
        schema_version=1,
        ref_filename=os.path.basename(ref_path),
        ref_relpath=_reference_relpath(ref_path, cache_path),
        ref_size=int(ref_stat.st_size),
        ref_mtime_ns=int(ref_stat.st_mtime_ns),
        num_ref_samples=int(num_samples),
        nhood_sizes=list(nhood_sizes),
        pool_dim=int(pool_dim),
        spatial_dim=int(spatial_dim),
        device=str(device),
        tf_version=str(tf_version),
    )


def _read_cache(path, meta):
    n, pool, spatial = meta["num_ref_samples"], meta["pool_dim"], meta["spatial_dim"]
    stats_types = (np.float32, np.float64)  # Retain the source statistics' original precision.
    expected = {
        "pool_acts": ((n, pool), (np.float32,)),
        "ref_radii": ((n, len(meta["nhood_sizes"])), (np.float32,)),
        "mu": ((pool,), stats_types), "sigma": ((pool, pool), stats_types),
        "mu_s": ((spatial,), stats_types), "sigma_s": ((spatial, spatial), stats_types),
    }
    try:
        with path.open("rb") as stream, np.load(stream, allow_pickle=False) as saved:
            if json.loads(str(saved["metadata"])) != meta:
                return None
            data = {}
            for key, (shape, dtypes) in expected.items():
                array = saved[key]
                if array.shape != shape or array.dtype not in dtypes or not np.isfinite(array).all():
                    return None
                data[key] = array
        return data
    except FileNotFoundError:
        return None
    except Exception as exc:
        # A broken ZIP, NPY header, JSON or inaccessible cache is always a miss.
        print(f"Ignoring unreadable reference cache {path}: {exc}")
        return None


def _snapshot(path):
    with path.open("rb") as stream:
        stat = os.fstat(stream.fileno())
        try:
            record = json.load(stream)
        except (ValueError, UnicodeError):
            # A foreign or legacy lock may be empty or partially written.
            record = {}
    return stat, record if isinstance(record, dict) else {}


def _stale_limit(env_var="PROMOE_REF_CACHE_LOCK_STALE_SEC", default="900"):
    limit = float(os.environ.get(env_var, default))
    if not math.isfinite(limit) or limit < 0:
        raise ValueError(f"Invalid {env_var}")
    return limit


def _stale(stat, record):
    limit = _stale_limit()
    created = record.get("created_at")
    if not isinstance(created, (int, float)) or not math.isfinite(created):
        created = stat.st_mtime
    if time.time() - min(created, stat.st_mtime) > limit:
        return True
    pid = record.get("pid")
    if record.get("host") == socket.gethostname() and type(pid) is int and pid > 0:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except (PermissionError, OverflowError):
            pass
    return False


@contextmanager
def _owned_lock(path, identity, token, *, require_stale=False):
    # Serialize the short check + unlink/replace window across hosts. Keying the
    # guard by inode keeps one stable guard across an O_EXCL lock's entire
    # lifecycle (empty creation -> JSON write -> stale recovery -> release),
    # while token and (mtime_ns, size) rechecks inside the guard isolate reused
    # inodes. Never forcefully break a guard by pathname: if a guard already
    # exists, fall back immediately without entering the critical section.
    # Never hold this guard during feature computation.
    guard = path.with_name(f".{path.name}.ino{identity.st_ino}.changing")
    try:
        guard.mkdir()
    except FileExistsError:
        yield False
        return
    try:
        try:
            current, record = _snapshot(path)
            lstat = path.lstat()
        except FileNotFoundError:
            yield False
            return
        same_file = (
            os.path.samestat(identity, current)
            and os.path.samestat(current, lstat)
            and record.get("token") == token
        )
        if same_file and token is None:
            same_file = (
                current.st_mtime_ns == identity.st_mtime_ns
                and current.st_size == identity.st_size
            )
        if same_file and require_stale:
            same_file = _stale(current, record)
        yield same_file
    finally:
        with suppress(OSError):
            guard.rmdir()


def _release(path, identity, token):
    try:
        with _owned_lock(path, identity, token) as owned:
            if owned:
                path.unlink()
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:
        print(f"Could not release reference cache lock {path}: {exc}")


def _create_lock_file(path, token):
    """Atomically publish a complete, fsynced lock record via hard link (with O_EXCL fallback)."""
    payload = json.dumps(dict(
        token=token, host=socket.gethostname(), pid=os.getpid(), created_at=time.time(),
    ))
    tmp = path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}.{token}.tmp")
    try:
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            identity = os.fstat(stream.fileno())
        try:
            os.link(tmp, path)
            return identity
        except OSError as exc:
            if exc.errno not in _LINK_FALLBACK_ERRNOS:
                raise
    finally:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)

    # Filesystems disallowing hard links fall back to O_CREAT | O_EXCL.
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    identity = None
    try:
        try:
            identity = os.fstat(fd)
            data = payload.encode("utf-8")
            view = memoryview(data)
            written = 0
            while written < len(data):
                count = os.write(fd, view[written:])
                if count <= 0:
                    raise OSError("short write while creating reference cache lock")
                written += count
            os.fsync(fd)
        finally:
            with suppress(OSError):
                identity = os.fstat(fd)
            os.close(fd)
    except OSError:
        if identity is not None:
            with suppress(OSError):
                current, record = _snapshot(path)
                rec_token = record.get("token")
                if os.path.samestat(identity, current) and rec_token in (None, token):
                    with _owned_lock(path, identity, rec_token) as owned:
                        if owned:
                            path.unlink()
        raise
    return identity


def _try_lock(path):
    """Make one exclusive create attempt and at most one retry after stale recovery."""
    token = uuid.uuid4().hex
    try:
        identity = _create_lock_file(path, token)
    except FileExistsError:
        identity, record = _snapshot(path)
        if not _stale(identity, record):
            return None
        with _owned_lock(path, identity, record.get("token"), require_stale=True) as owned:
            if not owned:
                return None
            path.unlink()
        identity = _create_lock_file(path, token)
    return identity, token


def _publish(path, lock_path, owner, meta, data):
    name = f".{path.name}.{socket.gethostname()}.{os.getpid()}.{owner[1]}.tmp"
    temporary = path.with_name(name)
    try:
        with temporary.open("xb") as stream:
            np.savez(stream, metadata=json.dumps(meta), **data)
            stream.flush()
            os.fsync(stream.fileno())
        with _owned_lock(lock_path, *owner) as owned:
            if owned:
                os.replace(temporary, path)
                print(f"Saved reference cache: {path}")
            else:
                print("Reference cache lock changed during computation, skipping publication")
    finally:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)


def load_or_compute(cache_path, meta, compute, *, prepare_only=False):
    """Only the lock owner may publish. Never wait for another evaluator."""
    path = Path(cache_path)
    cached = _read_cache(path, meta)
    if cached is not None:
        print(f"Using reference cache: {path}")
        return cached

    lock_path = path.with_name(path.name + ".lock")
    try:
        owner = _try_lock(lock_path)
        reason = "lock held by another process"
    except (OSError, ValueError) as exc:
        owner, reason = None, str(exc)
    if owner is None:
        if prepare_only:
            print(f"Reference cache unavailable ({reason}), skipping preparation: {path}")
            return None
        print(f"Reference cache unavailable ({reason}), computing reference directly without writing")
        return compute()

    try:
        cached = _read_cache(path, meta)
        if cached is not None:
            print(f"Using reference cache: {path}")
            return cached
        data = compute()
        try:
            _publish(path, lock_path, owner, meta, data)
        except (OSError, ValueError) as exc:
            print(f"Could not save reference cache {path}: {exc}. Using computed reference directly.")
        return data
    finally:
        _release(lock_path, *owner)
