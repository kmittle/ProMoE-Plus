"""Resident L/XL controller entrypoint. Both agents run the same dated wrapper."""
import argparse
from contextlib import ExitStack
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import select
import shlex
import signal
import socket
import sys
import tempfile
import time
import uuid

if __package__:
    from .nas_lease import Busy, Lease, LEASE_TTL, current_lease, local_address
    from .two_node_control import Aborted, Channel, Pipeline, Supervisor, send_frame
else:
    from nas_lease import Busy, Lease, LEASE_TTL, current_lease, local_address
    from two_node_control import Aborted, Channel, Pipeline, Supervisor, send_frame


FORWARD = {
    "PROMOE_RESUME", "PROMOE_PIN_RESUME_CHECKPOINT", "PROMOE_RUN_ID",
    "PROMOE_DDP_COMM_HOOK", "PROMOE_DDP_BUCKET_CAP_MB", "PROMOE_HW_MONITOR", "PROMOE_DIST_TIMEOUT_SEC",
    "PROMOE_DATALOADER_TIMEOUT_SEC", "PROMOE_LATENT_PATH", "PROMOE_ALLOW_LOCAL_FALLBACK",
    "CFG1_300K_FID_GATE_LIMIT",
}
DLC_RANKS = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "TORCHELASTIC_USE_AGENT_STORE",
             "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE")


def ssh_command(peer, root, wrapper_rel, master, port, session, env):
    forwarded = {k: v for k, v in env.items()
                 if k in FORWARD or k.startswith(("NCCL_", "TORCH_NCCL_", "TORCH_FR_"))}
    forwarded.update(PROMOE_NNODES="2", PROMOE_TWO_NODE_MODE="1", NODE_RANK="1",
                     MASTER_ADDR=master, MASTER_PORT=str(port), PROMOE_SESSION_ID=session)
    command = ["env", *(f"{k}={v}" for k, v in forwarded.items()), "bash", wrapper_rel]
    remote = f"cd {shlex.quote(str(root))} && exec {shlex.join(command)}"
    return ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3", "--", peer, remote]


def master_address(explicit, peer=None):
    address = socket.gethostbyname(explicit) if explicit else local_address(peer)
    ip = ipaddress.ip_address(address)
    if ip.is_loopback or ip.is_unspecified or ip.is_multicast:
        raise ValueError("Set --master-addr to the reachable IPv4 address of Node 0")
    return address


def checked_port(value):
    port = int(value)
    if not 1 <= port <= 65534:
        raise ValueError("MASTER_PORT must be 1..65534")
    return port


def listener(resources, master, requested):
    ports = [checked_port(requested)] if requested else range(29623, 65535)
    for port in ports:
        try:
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("", port))
                server = socket.create_server(("", port + 1))
            server.settimeout(0.25)
            resources.enter_context(server)
            return server, port
        except OSError:
            if requested:
                raise
    raise Aborted(f"No available port pair on {master}")


def publish(path, record):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(record, tmp)
    os.replace(tmp.name, path)


def _discovery_path(folder, token):
    return folder / f"rendezvous.{token}.json"


def _current_discovery(folder):
    """Only follow a record published by the current, still heartbeating owner."""
    try:
        _, owner, stat = current_lease(folder / "discovery.lock")
        if owner.get("state") != "active" or time.time() - stat.st_mtime > LEASE_TTL:
            return None
        path = _discovery_path(folder, owner["token"])
        record = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return record if record["session_id"] == owner["token"] else None


def discover(resources, supervisor, root, key, address, requested, deadline, env):
    scope = env.get("PROMOE_JOB_SCOPE") or env.get("DLC_JOB_ID") or env.get("PAI_JOB_ID") or "shared"
    folder = root / "scripts/_run_times/.two_node_sessions" / hashlib.sha256(scope.encode()).hexdigest()[:16] / key
    master = master_address(address)

    while time.monotonic() < deadline:
        supervisor.check()
        lease = Lease(folder / "discovery.lock", master, supervisor.abort)
        try:
            resources.enter_context(lease)
        except Busy:
            record = _current_discovery(folder)
            if record and record["experiment_key"] == key:
                if record["state"] == "paired":
                    raise Aborted("This experiment is already paired")
                return None, record, _discovery_path(folder, record["session_id"])
            supervisor.abort_event.wait(0.2)
            continue
        server, port = listener(resources, master, requested)
        path = _discovery_path(folder, lease.token)
        record = dict(session_id=lease.token, experiment_key=key, node0_host=socket.gethostname(),
                      master_addr=master, master_port=port, control_port=port + 1,
                      created_at=time.time(), state="waiting")
        publish(path, record)
        resources.callback(path.unlink, missing_ok=True)
        return server, record, path
    raise TimeoutError("Timed out waiting for a discovery record")


def _read_hello(sock, stream, supervisor, deadline):
    # Keep a partial line across polls. The same buffered reader retains any
    # subsequent frames for Channel once the handshake succeeds.
    deadline = min(deadline, time.monotonic() + 5)
    raw = bytearray()
    sock.setblocking(False)
    try:
        while len(raw) < 65536:
            supervisor.check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out receiving HELLO")
            if not select.select([sock], [], [], min(0.2, remaining))[0]:
                continue
            chunk = stream.readline(65536 - len(raw))
            if not chunk:
                raise EOFError("control connection closed")
            raw.extend(chunk)
            if raw.endswith(b"\n"):
                return json.loads(raw)
        raise ValueError("invalid HELLO frame")
    finally:
        sock.settimeout(5)


def handshake(server, master, port, session, key, supervisor, deadline, *,
              require_remote_session=False, discovery_path=None):
    # Bootstrap is synchronous. Once validated, hand this same stream to
    # Channel's only reader. Empty TCP liveness probes never claim the peer slot.
    while time.monotonic() < deadline:
        supervisor.check()
        if server is None:
            try:
                sock = socket.create_connection((master, port + 1), timeout=1)
            except OSError:
                supervisor.abort_event.wait(0.2)
                if discovery_path is not None:
                    return None  # Re-enter discovery under the original deadline.
                continue
        else:
            try:
                sock, _ = server.accept()
            except (socket.timeout, TimeoutError, ConnectionError, BlockingIOError):
                continue
        sock.settimeout(5)
        stream = sock.makefile("rb")
        try:
            hello = dict(protocol=1, type="HELLO", experiment=key, session_id=session)
            if server is None:
                send_frame(sock, hello)
            peer = _read_hello(sock, stream, supervisor, deadline)
            remote = peer.get("session_id")
            if server is not None and discovery_path is not None and (
                    remote != session or peer.get("experiment") != key):
                # P+1 may have been reused by another experiment or session.
                # Only drop the stale follower, keeping the new leader alive.
                stream.close()
                sock.close()
                continue
            if (peer.get("protocol"), peer.get("type"), peer.get("experiment")) != (1, "HELLO", key):
                raise Aborted("Unexpected peer experiment or protocol")
            if server is not None and require_remote_session and not remote:
                raise Aborted("Missing peer session ID")
            if session and remote and session != remote:
                raise Aborted("Wrong peer session")
            if server is not None:
                send_frame(sock, hello)
                server.close()  # The established control channel owns P+1 from here.
            elif not remote:
                raise Aborted("Missing session ID")
            sock.settimeout(None)
            return Channel(sock, stream, supervisor, session or remote)
        except (EOFError, OSError) as exc:
            stream.close()
            sock.close()
            if server is None and discovery_path is not None:
                supervisor.abort_event.wait(0.2)
                return None
            if server is None or not isinstance(exc, (EOFError, ConnectionError)):
                raise
        except BaseException:
            stream.close()
            sock.close()
            raise
    raise TimeoutError("Timed out waiting for two-node handshake")


def run(args, env, supervisor, resources):
    for name in (*DLC_RANKS, "PROMOE_COMPUTE_SESSION_ID", "_PROMOE_PIPELINE_ACTION"):
        env.pop(name, None)
    env["PROMOE_NNODES"] = "2"
    if args.peer or args.auto:
        for name in ("NODE_RANK", "MASTER_ADDR", "MASTER_PORT", "PROMOE_SESSION_ID"):
            env.pop(name, None)
    root = Path(env["REPO_ROOT"]).resolve()
    wrapper = Path(env["PROMOE_WRAPPER_PATH"]).resolve().relative_to(root).as_posix()
    config = (root / env["CONFIG"]).resolve().relative_to(root).as_posix()
    key = hashlib.sha256((wrapper + "\0" + config).encode()).hexdigest()[:16]
    pipeline = Pipeline(supervisor, env)
    peer_stop_timeout = float(env.get("PROMOE_PEER_STOP_TIMEOUT", "45"))
    deadline = time.monotonic() + float(env.get("PROMOE_TWO_NODE_CONNECT_TIMEOUT", "300"))
    address = args.master_addr or env.get("PROMOE_MASTER_ADDR")
    requested = args.port or env.get("PROMOE_MASTER_PORT")
    require_remote_session = bool(args.peer or args.auto or env.get("PROMOE_SESSION_ID"))
    if args.auto:
        while True:
            server, record, path = discover(resources, supervisor, root, key, address, requested, deadline, env)
            master, port = record["master_addr"], record["master_port"]
            rank = int(server is None)
            link = handshake(server, master, port, record["session_id"], key, supervisor, deadline,
                             require_remote_session=require_remote_session, discovery_path=path)
            if link is not None:
                break
    elif args.peer:
        rank = 0
        session = uuid.uuid4().hex
        master = master_address(address, args.peer)
        server, port = listener(resources, master, requested)
        supervisor.watch_ssh(ssh_command(args.peer, root, wrapper, master, port, session, env))
    else:
        rank = int(env["NODE_RANK"])
        master = master_address(env["MASTER_ADDR"])
        session = env.get("PROMOE_SESSION_ID") or (uuid.uuid4().hex if rank == 0 else None)
        port = checked_port(env["MASTER_PORT"])
        server = listener(resources, master, port)[0] if rank == 0 else None

    if not args.auto:
        link = handshake(server, master, port, session, key, supervisor, deadline,
                         require_remote_session=require_remote_session)
    resources.callback(link.close)
    supervisor.session, supervisor.rank = link.session, rank
    try:
        if args.auto and rank == 0:
            publish(path, dict(record, state="paired"))
        pipeline.run(link, rank, master, port, key, resources)
    except BaseException as exc:
        supervisor.abort(exc)
        try:
            link.send("ABORT", str(exc))
        except OSError:
            pass
        # Keep the channel and output lease alive until both writers have stopped.
        supervisor.cleanup_compute_local()
        if rank == 1:
            try:
                link.send("CLEANUP_DONE", supervisor.compute_cleanup_ok)
                link.wait_cleanup_ack(timeout=5)
            except OSError:
                pass
        elif pipeline.output_lease is not None:
            peer_ok = False
            try:
                peer_ok = link.wait_peer_stopped(timeout=peer_stop_timeout)
                if link.peer_stopped.is_set():
                    try:
                        link.send("CLEANUP_ACK", True)
                    except OSError:
                        pass
            finally:
                if not (supervisor.compute_cleanup_ok and peer_ok):
                    pipeline.output_lease.keep_unreleased()
        elif rank == 0:
            # VERIFY or locking failed before either node could start a writer.
            try:
                link.send("CLEANUP_ACK", True)
            except OSError:
                pass
        raise
    # A successful pipeline can still leave a writer behind. Check before the
    # surrounding ExitStack releases the output lease, including gate stops.
    supervisor.cleanup_compute_local()
    if rank == 0 and pipeline.output_lease is not None and not supervisor.compute_cleanup_ok:
        pipeline.output_lease.keep_unreleased()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--auto", action="store_true")
    mode.add_argument("--peer", metavar="ROLE")
    parser.add_argument("--master-addr")
    parser.add_argument("--port", type=checked_port)
    args = parser.parse_args()
    env = os.environ.copy()
    if not (args.auto or args.peer) and (args.port is not None or args.master_addr is not None):
        parser.error("--port and --master-addr require --peer or --auto, use MASTER_PORT and MASTER_ADDR for manual launch")
    if not (args.auto or args.peer) and (
        env.get("NODE_RANK") not in ("0", "1") or not env.get("MASTER_ADDR") or not env.get("MASTER_PORT")
    ):
        parser.error("use --peer ROLE, --auto or set NODE_RANK, MASTER_ADDR and MASTER_PORT")
    supervisor = Supervisor()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda num, _frame: supervisor.abort(f"signal {num}"))
    with ExitStack() as resources:
        try:
            run(args, env, supervisor, resources)
        except Exception as exc:
            supervisor.abort(exc)
        finally:
            supervisor.cleanup()
    if supervisor.abort_event.is_set():
        print(f"ERROR: {supervisor.reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
