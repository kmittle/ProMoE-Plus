"""NAS exclusion for XL output buckets and discovery (standard library only).

Each owner exclusively creates a higher generation. The last released file
retains the generation floor even after a long pause on another NAS client.
"""
import fcntl
import ipaddress
import json
import os
from pathlib import Path
import select
import signal
import socket
import struct
import sys
import tempfile
import threading
import time
import uuid


LEASE_TTL = 60
HEARTBEAT_INTERVAL = 5


class Busy(RuntimeError):
    pass


def local_address(peer=None):
    """Prefer the selected peer's route. Container hostnames can resolve to lo."""
    candidates = [peer.split("@")[-1]] if peer else []
    try:
        routes = Path("/proc/net/route").read_text().splitlines()[1:]
        for line in routes:
            iface, destination, gateway, *_ = line.split()
            if destination == "00000000" and gateway != "00000000" and iface not in ("lo", "docker0"):
                candidates.append(socket.inet_ntoa(struct.pack("<I", int(gateway, 16))))
    except FileNotFoundError:
        pass
    for target in candidates:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect((target, 22))
                source = probe.getsockname()[0]
                if not ipaddress.ip_address(source).is_loopback:
                    return source
        except OSError:
            continue
    return socket.gethostbyname(socket.gethostname())


def _reachable(probe_addr, expected_token):
    if not probe_addr or not expected_token:
        return False
    host, _, port = probe_addr.rpartition(":")
    try:
        with socket.create_connection((host, int(port)), timeout=2) as conn:
            conn.sendall(f"PING {expected_token}\n".encode())
            with conn.makefile("rb") as stream:
                return stream.readline(128) == f"PONG {expected_token}\n".encode()
    except (OSError, ValueError):
        return False


def _serve_probes(server, token, stop):
    request = f"PING {token}\n".encode()
    response = f"PONG {token}\n".encode()
    while not stop.is_set():
        try:
            conn, _ = server.accept()
            with conn:
                conn.settimeout(1)
                with conn.makefile("rb") as stream:
                    if stream.readline(128) == request:
                        conn.sendall(response)
        except OSError:
            continue  # Timeout, aborted accept or a reset during the probe.


def _generations(path):
    prefix = path.stem + ".lease."
    return {int(p.name[len(prefix):]): p for p in path.parent.glob(prefix + "*")
            if p.name[len(prefix):].isdigit()}


def _read_metadata(path):
    """Read state and heartbeat from the same inode, even across release."""
    with path.open() as stream:
        try:
            record = json.load(stream)
        except json.JSONDecodeError:
            # Exclusive creation precedes publication. A fresh empty file is busy.
            record = {}
        return record, os.fstat(stream.fileno())


def current_lease(path):
    generations = _generations(path)
    if not generations:
        return -1, {}, None
    generation = max(generations)
    record, stat = _read_metadata(generations[generation])
    return generation, record, stat


def _unlink_same(path, expected):
    try:
        if os.path.samestat(expected, path.stat()):
            path.unlink()
    except FileNotFoundError:
        pass


class Lease:
    def __init__(self, path, endpoint, on_loss, *, locked=False, ttl=LEASE_TTL):
        self.path = Path(path)
        self.host = endpoint[0] if isinstance(endpoint, tuple) else endpoint
        self.on_loss = on_loss
        self.locked = locked
        self.ttl = ttl
        self.token = uuid.uuid4().hex
        self.stop = threading.Event()
        self.lock = self.owner = self.thread = None
        self.server = self.probe_thread = None
        self.generation = self.metadata = None
        self.release_on_close = True

    def _next_generation(self):
        try:
            generation, record, stat = current_lease(self.path)
        except FileNotFoundError:
            raise Busy(f"Lease changed during discovery: {self.path}") from None
        previous = None
        if generation >= 0 and record.get("state") != "released":
            if time.time() - stat.st_mtime <= self.ttl or _reachable(record.get("probe"), record.get("token")):
                raise Busy(f"Active NAS lease: {self.path}")
            previous = (self.path.with_suffix(f".lease.{generation}"), record, stat)
        return generation + 1, previous

    def _verify_takeover(self, previous):
        path, old_record, old_stat = previous
        try:
            record, stat = _read_metadata(path)
        except FileNotFoundError:
            raise Busy(f"Previous lease changed during takeover: {path}") from None
        if record.get("state") == "released":
            return
        reachable = _reachable(record.get("probe"), record.get("token"))
        if (reachable or time.time() - stat.st_mtime <= self.ttl
                or not os.path.samestat(stat, old_stat)
                or stat.st_mtime_ns != old_stat.st_mtime_ns
                or record.get("heartbeat") != old_record.get("heartbeat")
                or record.get("token") != old_record.get("token")):
            raise Busy(f"Previous NAS lease recovered: {path}")

    def _discard_candidate(self):
        # Publishing a released generation here would hide the recovered owner.
        owner, self.owner = self.owner, None
        try:
            _unlink_same(self.metadata, os.fstat(owner))
        finally:
            os.close(owner)

    def _owns_latest(self):
        try:
            generation, record, stat = current_lease(self.path)
        except FileNotFoundError:
            return False
        return (generation == self.generation and record.get("state") == "active"
                and record.get("token") == self.token and os.path.samestat(os.fstat(self.owner), stat))

    def _refresh(self):
        # Keep the inode stable. The mtime is the TTL clock and the record
        # changes only in its integer heartbeat timestamp.
        self.record["heartbeat"] = int(time.time())
        data = json.dumps(self.record).encode()
        if os.pwrite(self.owner, data, 0) != len(data):
            raise OSError(f"Short NAS lease write: {self.metadata}")
        os.fsync(self.owner)

    def _heartbeat(self):
        while not self.stop.wait(HEARTBEAT_INTERVAL):
            try:
                if not self._owns_latest():
                    raise RuntimeError(f"NAS lease replaced: {self.metadata}")
                self._refresh()
            except Exception as exc:
                self.on_loss(str(exc))
                return

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if not self.locked:
                self.lock = self.path.open("a")
                try:
                    fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise Busy(f"Already locked: {self.path}") from None
            self.generation, previous = self._next_generation()
            self.metadata = self.path.with_suffix(f".lease.{self.generation}")
            self.server = socket.create_server(("", 0))
            self.server.settimeout(0.2)
            self.probe = f"{self.host}:{self.server.getsockname()[1]}"
            self.record = dict(state="active", token=self.token, probe=self.probe,
                               pid=os.getpid(), host=socket.gethostname())
            try:
                self.owner = os.open(self.metadata, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                raise Busy(f"Already leased: {self.metadata}") from None
            try:
                self._refresh()
                generations = _generations(self.path)
                if max(generations, default=-1) != self.generation:
                    raise Busy(f"Superseded NAS lease: {self.metadata}")
                if previous is not None:
                    self._verify_takeover(previous)
            except BaseException:
                self._discard_candidate()
                raise
            for generation, path in generations.items():
                if generation < self.generation:
                    path.unlink(missing_ok=True)
            self.probe_thread = threading.Thread(target=_serve_probes, args=(self.server, self.token, self.stop),
                                                 daemon=True)
            self.probe_thread.start()
            # A pause after the generation scan may have let another host take
            # over while this process was still unable to answer probes.
            if not self._owns_latest():
                raise Busy(f"Superseded NAS lease: {self.metadata}")
            self._refresh()
            self.thread = threading.Thread(target=self._heartbeat, daemon=True)
            self.thread.start()
            if not self._owns_latest():
                raise Busy(f"Superseded NAS lease: {self.metadata}")
            return self
        except BaseException:
            self.close()
            raise

    def _release(self):
        if not self._owns_latest():
            return
        with tempfile.NamedTemporaryFile("w", dir=self.path.parent, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(dict(state="released", token=self.token), tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        try:
            if self._owns_latest():
                os.replace(tmp_path, self.metadata)
        finally:
            tmp_path.unlink(missing_ok=True)

    def keep_unreleased(self):
        """Stop renewal on close, leaving the last heartbeat subject to TTL."""
        self.release_on_close = False

    def close(self):
        self.stop.set()
        if self.server is not None:
            self.server.close()
        for thread in (self.thread, self.probe_thread):
            if thread is not None and thread.is_alive():
                thread.join()
        try:
            if self.owner is not None:
                try:
                    if self.release_on_close:
                        self._release()
                finally:
                    os.close(self.owner)
                    self.owner = None
        finally:
            if self.lock is not None:
                self.lock.close()

    def __exit__(self, *_):
        self.close()


def _live_pgid_pids(pgid):
    """Process groups can outlive their last writer until zombies are reaped."""
    proc = Path("/proc")
    if not (proc / "self/stat").is_file():
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return []
        return [pgid]
    live = []
    for path in proc.glob("[0-9]*/stat"):
        try:
            # comm may contain whitespace and closing parentheses.
            fields = path.read_bytes().rpartition(b")")[2].split()
        except OSError:
            continue
        if len(fields) >= 3 and fields[0] not in (b"Z", b"X") and int(fields[2]) == pgid:
            live.append(int(path.parent.name))
    return live


def _stop_task_group(pgid):
    """The task is Bash's child. Wait for its entire group, including workers."""
    for sig, grace in ((signal.SIGTERM, 3), (signal.SIGKILL, 1)):
        if not _live_pgid_pids(pgid):
            return True
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return True
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            if not _live_pgid_pids(pgid):
                return True
            time.sleep(0.05)
    return not _live_pgid_pids(pgid)


def single_host(path, parent):
    # Bash owns flock and reports the PGID of each task over the coprocess pipe.
    failure = None
    released = False
    active_pgid = 0

    def lost(message):
        nonlocal failure
        if not released and failure is None:
            failure = message

    def terminate(_sig, _frame):
        lost("Single-host NAS lease received SIGTERM")

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, terminate)
    # Read unbuffered so select sees every TASK, even if several arrived together.
    with open(sys.stdin.fileno(), "rb", buffering=0, closefd=False) as commands, \
            Lease(path, local_address(), lost, locked=True) as lease:
        print("READY", flush=True)
        while True:
            # Drain already queued PGIDs before handling parent death or a signal.
            timeout = 0.2 if failure is None else 0
            while select.select([commands], [], [], timeout)[0]:
                line = commands.readline()
                if line == b"RELEASE\n":
                    released = True
                    return
                if not line:
                    lost("Single-host NAS lease pipe closed without RELEASE")
                    break
                if line.startswith(b"TASK ") and line[5:].strip().isdigit():
                    active_pgid = int(line[5:])
                else:
                    lost("Invalid single-host lease command")
                    break
                timeout = 0
            if os.getppid() != parent:
                lost("Single-host pipeline exited without RELEASE")
            if failure is not None:
                break

        try:
            print(failure, file=sys.stderr, flush=True)
        except OSError:
            pass
        finally:
            try:
                if os.getppid() == parent:
                    try:
                        os.kill(parent, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            finally:
                if active_pgid > 0:
                    stopped = False
                    try:
                        stopped = _stop_task_group(active_pgid)
                    finally:
                        if not stopped:
                            lease.keep_unreleased()
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        os.setsid()
    except OSError:
        pass
    single_host(sys.argv[1], int(sys.argv[2]))
