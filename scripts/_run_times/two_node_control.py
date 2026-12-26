"""Two-host L/XL pipeline. Shell owns experiment decisions, this module owns execution."""
from contextlib import contextmanager, ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid

if __package__:
    from .nas_lease import Lease
else:
    from nas_lease import Lease


class Aborted(RuntimeError):
    pass


def send_frame(sock, message):
    sock.sendall((json.dumps(message, separators=(",", ":")) + "\n").encode())


def read_frame(stream):
    raw = stream.readline(65536)
    if not raw:
        raise EOFError("control connection closed")
    if not raw.endswith(b"\n"):
        raise ValueError("invalid control frame")
    return json.loads(raw)


def _compute_pids(session, rank):
    """Only select local workers carrying both tags set by Supervisor.run."""
    tag = f"PROMOE_COMPUTE_SESSION_ID={session}".encode()
    node = f"NODE_RANK={rank}".encode()
    own_pid = os.getpid()
    found = []
    for path in Path("/proc").glob("[0-9]*/environ"):
        pid = int(path.parent.name)
        if pid == own_pid:
            continue
        try:
            values = path.read_bytes().split(b"\0")
        except OSError:
            continue
        if tag in values and node in values:
            found.append(pid)
    return found


def _pid_starttime(pid):
    """Linux stat field 22, counted from state after the final ')' in comm."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_bytes().rpartition(b")")[2].split()
        return int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


def reap_compute_processes(session, rank, *, term_timeout=10, kill_timeout=5):
    """Stop this node's tagged launchers and workers, including separate sessions."""
    if not session or str(rank) not in ("0", "1"):
        raise ValueError("Compute cleanup needs a session and node rank 0 or 1")
    for sig, grace in ((signal.SIGTERM, term_timeout), (signal.SIGKILL, kill_timeout)):
        signalled = set()
        deadline = None
        while True:
            remaining = _compute_pids(session, rank)
            if not remaining:
                return True
            live = {(pid, _pid_starttime(pid)) for pid in remaining}
            signalled.intersection_update(live)
            for identity in live - signalled:
                try:
                    os.kill(identity[0], sig)
                    signalled.add(identity)
                except OSError:
                    # A process may have exited during the scan. Retry survivors.
                    continue
            # Each phase gets its own grace period after its first signal pass.
            # A slow scan in the TERM phase must never consume the KILL phase.
            now = time.monotonic()
            if deadline is None:
                deadline = now + max(0, grace)
            elif now >= deadline:
                break
            time.sleep(min(0.1, deadline - now))
    try:
        print(f"Compute processes still present after SIGKILL: {remaining}", file=sys.stderr)
    except OSError:
        pass
    return False


def _gpu_ids(value):
    ids = [int(item) for item in value.split(",")]
    if len(ids) != 4 or len(set(ids)) != 4 or min(ids) < 0:
        raise ValueError("Each node requires four distinct GPU IDs")
    return ",".join(map(str, ids))


class Supervisor:
    def __init__(self):
        self.abort_event = threading.Event()
        self.reason = None
        self.holder = self.ssh = self.active = None
        self.finishing = False
        self._compute_cleaned = False
        self.compute_cleanup_ok = False
        # Manual launches may reuse a control session while an earlier job is still alive.
        self.compute_tag = uuid.uuid4().hex
        self.session = None
        self.rank = None

    def abort(self, reason):
        if not self.abort_event.is_set():
            self.reason = str(reason)
            self.abort_event.set()

    def check(self):
        if self.holder is not None and self.holder.poll() is not None:
            self.abort("GPU claim holder exited unexpectedly")
        if self.ssh is not None and self.ssh.poll() is not None and not self.finishing:
            self.abort(f"ssh exited early ({self.ssh.returncode})")
        if self.abort_event.is_set():
            raise Aborted(self.reason)

    def watch_ssh(self, command):
        self.ssh = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)

        def monitor():
            code = self.ssh.wait()
            if code or not self.finishing:
                self.abort(f"ssh exited ({code})")

        threading.Thread(target=monitor, daemon=True).start()

    def run(self, argv, env, *, log=None, capture=False, compute=False):
        self.check()
        if compute:
            env = dict(env, PROMOE_COMPUTE_SESSION_ID=self.compute_tag)
        self.active = subprocess.Popen(
            argv, env=env, stdin=subprocess.DEVNULL, start_new_session=True, text=True,
            stdout=subprocess.PIPE if capture else log, stderr=log,
        )
        while True:
            self.check()
            try:
                out, _ = self.active.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                continue
        code = self.active.returncode
        if code:
            raise Aborted(f"{Path(argv[0]).name} {env.get('_PROMOE_PIPELINE_ACTION', argv[1])} exited {code}")
        self.active = None
        return out

    def claim(self, root, env):
        if not self.session or self.rank not in (0, 1):
            raise ValueError("Claim requires a paired session and node rank")
        manual = env.get("PROMOE_GPU_IDS_OVERRIDE", "").strip()
        if manual:
            manual = _gpu_ids(manual)
        # The holder survives controller death. On EOF run the reaper as a
        # child so the Bash EXIT trap keeps the automatic claims until it ends.
        script = r"""
set -euo pipefail
ids=$1
if [[ -z "$ids" ]]; then
    source "$2"
    promoe_claim_gpus 4
    ids=$PROMOE_CLAIMED_GPUS
fi
printf '%s\n' "$ids"
cmd=""
IFS= read -r cmd || true
if [[ "$cmd" != RELEASE ]]; then
    "$3" -B "$4" --reap-compute -- "$5" "$6"
fi
"""
        self.holder = subprocess.Popen(
            ["bash", "-c", script, "claim_holder", manual, str(root / "scripts/_run_times/claim_gpus.sh"),
             sys.executable, str(Path(__file__).resolve()), self.compute_tag, str(self.rank)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, start_new_session=True,
        )
        # Never block the control loop on a slow nvidia-smi.
        while not select.select([self.holder.stdout], [], [], 0.2)[0]:
            self.check()
        result = self.holder.stdout.readline().decode().strip()
        if not result:
            raise Aborted("GPU claim failed")
        return _gpu_ids(result)

    def _cleanup_error(self, message):
        self.abort(message)
        try:
            print(f"ERROR: {message}", file=sys.stderr)
        except OSError:
            pass

    def _stop_group(self, proc, *, term_timeout=30):
        ok = True
        for sig, timeout in ((signal.SIGTERM, term_timeout), (signal.SIGKILL, 5)):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
            except OSError as exc:
                self._cleanup_error(f"Cannot signal group {proc.pid}: {exc}")
                ok = False
            try:
                proc.wait(timeout=timeout)
                return ok
            except subprocess.TimeoutExpired:
                continue
        self._cleanup_error(f"Process group {proc.pid} did not exit after SIGKILL")
        return False

    def _cleanup_active(self):
        proc = self.active
        if proc is not None:
            try:
                return self._stop_group(proc)
            finally:
                self.active = None
                if proc.stdout:
                    proc.stdout.close()

    def _cleanup_compute(self):
        if self.rank not in (0, 1):
            return True
        if not reap_compute_processes(self.compute_tag, self.rank, term_timeout=30, kill_timeout=10):
            self._cleanup_error("Compute processes still present after SIGKILL")
            return False
        return True

    def _cleanup_holder(self):
        if self.holder is None:
            return
        released = False
        try:
            if self.holder.poll() is None and self.compute_cleanup_ok:
                try:
                    self.holder.stdin.write(b"RELEASE\n")
                    self.holder.stdin.flush()
                    released = True
                except OSError:
                    pass  # Holder may exit between poll and the pipe write.
        finally:
            for pipe in (self.holder.stdin, self.holder.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass
            # Without RELEASE the independent reaper has a 10s + 5s budget.
            try:
                self.holder.wait(timeout=5 if released else 20)
            except subprocess.TimeoutExpired:
                self._stop_group(self.holder)

    def _cleanup_ssh(self):
        if self.ssh is None:
            return
        if self.session is None:
            # Before HELLO there is no remote job to drain. SSH runs in a
            # separate session and will not see the terminal's interrupt.
            if self.ssh.returncode is None:
                self._stop_group(self.ssh, term_timeout=1)
        else:
            try:
                self.ssh.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._stop_group(self.ssh)
                self.abort("SSH did not exit after shutdown")
        if self.ssh.returncode:
            self.abort(f"ssh exited ({self.ssh.returncode})")

    def _cleanup_stage(self, stage):
        try:
            return stage() is not False
        except Exception as exc:
            self._cleanup_error(f"{stage.__name__} failed: {exc}")
            return False

    def cleanup_compute_local(self):
        if self._compute_cleaned:
            return
        self._compute_cleaned = True
        active_ok = self._cleanup_stage(self._cleanup_active)
        workers_ok = self._cleanup_stage(self._cleanup_compute)
        self.compute_cleanup_ok = active_ok and workers_ok

    def cleanup(self):
        self.finishing = True
        # ExitStack unwinds like nested finally blocks, even on cleanup failure.
        with ExitStack() as stack:
            for stage in (self._cleanup_ssh, self._cleanup_holder, self.cleanup_compute_local):
                stack.callback(self._cleanup_stage, stage)


class Channel:
    """One reader and serialized writes. The child monitor never consumes TCP data."""
    def __init__(self, sock, stream, supervisor, session, *, interval=5, timeout=60):
        self.sock, self.stream, self.supervisor = sock, stream, supervisor
        self.session = session
        self.phase = "bootstrap"
        self.lock = threading.Lock()
        self.seq = 0
        self.messages = queue.Queue()
        self.closed = threading.Event()
        self.peer_stopped = threading.Event()
        self.peer_stopped_ok = False
        self.cleanup_ack = threading.Event()
        self.reader_done = threading.Event()
        self.last_seen = time.monotonic()
        self.interval, self.timeout = interval, timeout
        self.threads = [threading.Thread(target=target, daemon=True)
                        for target in (self._read, self._heartbeat)]
        for thread in self.threads:
            thread.start()

    def send(self, kind, payload=None):
        with self.lock:
            self.seq += 1
            send_frame(self.sock, dict(protocol=1, session_id=self.session, phase_id=self.phase,
                                       seq=self.seq, type=kind, payload=payload))

    def _read(self):
        seq = 0
        try:
            while not self.closed.is_set():
                msg = read_frame(self.stream)
                seq += 1
                if (msg["protocol"], msg["session_id"], msg["seq"]) != (1, self.session, seq):
                    raise ValueError("control protocol/session/sequence mismatch")
                self.last_seen = time.monotonic()
                kind, value = msg["type"], msg["payload"]
                if kind in ("ABORT", "CLAIM_FAILED") or (kind == "DONE" and value != 0):
                    self.supervisor.abort(f"peer {kind}: {value}")
                    continue  # The same connection still carries cleanup confirmation.
                if kind == "CLEANUP_DONE":
                    self.peer_stopped_ok = bool(value)
                    self.peer_stopped.set()
                    return
                if kind == "CLEANUP_ACK":
                    self.cleanup_ack.set()
                    return
                if kind != "HEARTBEAT":
                    self.messages.put(msg)
                if kind in ("FINISH_ACK", "STOP_ACK"):
                    return
        except Exception as exc:
            if not self.closed.is_set():
                self.supervisor.abort(exc)
        finally:
            self.reader_done.set()

    def wait_peer_stopped(self, timeout=45):
        # Both terminal messages and EOF wake this wait, even after abort_event.
        self.reader_done.wait(timeout)
        return self.peer_stopped.is_set() and self.peer_stopped_ok

    def wait_cleanup_ack(self, timeout=5):
        self.reader_done.wait(timeout)
        return self.cleanup_ack.is_set()

    def _heartbeat(self):
        while not self.closed.wait(self.interval):
            if time.monotonic() - self.last_seen > self.timeout:
                self.supervisor.abort("control heartbeat timeout")
                return
            try:
                self.send("HEARTBEAT")
            except OSError as exc:
                if not self.closed.is_set() and not self.supervisor.finishing:
                    self.supervisor.abort(exc)
                return

    def receive(self, kind):
        while True:
            self.supervisor.check()
            try:
                message = self.messages.get(timeout=0.2)
            except queue.Empty:
                continue
            if (message["type"], message["phase_id"]) != (kind, self.phase):
                raise Aborted(f"expected {self.phase}/{kind}, received {message}")
            return message["payload"]

    def exchange(self, kind, value=None):
        self.send(kind, value)
        return self.receive(kind)

    def close(self):
        self.closed.set()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        for thread in self.threads:
            thread.join(timeout=2)
        self.stream.close()
        self.sock.close()


def launcher_command(rank, master, port, entrypoint, *args):
    return [sys.executable, "-m", "torch.distributed.run", "--nnodes=2", "--nproc-per-node=4",
            f"--node-rank={rank}", f"--master-addr={master}", f"--master-port={port}",
            "--rdzv-backend=static", "--max-restarts=0", entrypoint, *map(str, args)]


TWO_NODE_DEFAULTS = {
    "PROMOE_DIST_TIMEOUT_SEC": "1800",
    "PROMOE_DATALOADER_TIMEOUT_SEC": "600",
    "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
    "TORCH_NCCL_DUMP_ON_TIMEOUT": "1",
    "TORCH_NCCL_TRACE_BUFFER_SIZE": "10000",
    "TORCH_NCCL_ENABLE_MONITORING": "1",
    "NCCL_DEBUG": "WARN",
}


def launcher_env(env, rank, gpus):
    result = dict(env, PROMOE_LAUNCHER="torchrun", PROMOE_NNODES="2",
                  NODE_RANK=str(rank), CUDA_VISIBLE_DEVICES=gpus)
    threads = str(max(1, min(4, (os.cpu_count() or 1) // 4)))
    result.setdefault("OMP_NUM_THREADS", result.get("MKL_NUM_THREADS", threads))
    result.setdefault("MKL_NUM_THREADS", result["OMP_NUM_THREADS"])
    for name, value in TWO_NODE_DEFAULTS.items():
        result.setdefault(name, value)
    logs = Path(env.get("REPO_ROOT", Path(__file__).resolve().parents[2])).resolve() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    # Use a filesystem-safe prefix even when a manual session ID contains slashes.
    run = env.get("CONFIG", "") + "\0" + env.get("PROMOE_SESSION_ID", "")
    key = hashlib.sha256(run.encode()).hexdigest()[:16]
    result.setdefault("TORCH_FR_DUMP_TEMP_FILE", str(logs / f"nccl_fr_{key}_node{rank}_rank_"))
    return result


def wait_for_sample_visibility(root, metadata, step, supervisor, timeout=60):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from evaluation.png_batches import validated_png_files

    for name in metadata["sample_folders"].split(","):
        images = Path(metadata["sample_base"]) / f"step{step}" / name / "images"
        deadline = time.monotonic() + timeout
        while True:
            supervisor.check()
            try:
                validated_png_files(images, int(metadata["num_fid_samples"]))
                break
            except (OSError, ValueError):
                if time.monotonic() >= deadline:
                    raise
                supervisor.abort_event.wait(0.5)


def wait_port(port, supervisor, timeout=60):
    deadline = time.monotonic() + timeout
    while True:
        supervisor.check()
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("", port))
                return
            except OSError:
                if time.monotonic() >= deadline:
                    raise
        supervisor.abort_event.wait(0.2)


class Pipeline:
    def __init__(self, supervisor, env):
        self.supervisor, self.env = supervisor, env
        self.root = Path(env["REPO_ROOT"])
        self.script = Path(env.get("PROMOE_PIPELINE_SCRIPT") or
                           self.root / "scripts/corr_router/_L_corr_router_train_sample_eval.sh")
        self.log = None
        self.output_lease = None
        self.metadata = self.action("metadata")
        if int(self.metadata["yaml_gpu_count"]) != 8:
            raise ValueError("2x4 requires exactly eight YAML gpu_ids")

    def action(self, name, *args):
        env = dict(self.env, _PROMOE_PIPELINE_ACTION=name)
        argv = ["bash", "-euo", "pipefail", str(self.script), *map(str, args)]
        out = self.supervisor.run(argv, env, log=self.log, capture=True, compute=name == "evaluate")
        return json.loads(out)

    def run_distributed_phase(self, kind, config, step):
        link = self.link
        link.phase = f"{step}/{kind}"
        if self.rank == 0:
            wait_port(self.port, self.supervisor)
            link.send("PREPARE")
            link.receive("READY")
            link.send("START")
        else:
            link.receive("PREPARE")
            link.send("READY")
            link.receive("START")
        args = ["--config", config]
        if kind == "sample":
            args.extend(["--step_list_for_sample", str(step)])
        cmd = launcher_command(self.rank, self.master, self.port, kind + ".py", *args)
        print(f"Node {self.rank}: {kind} step {step} on {self.gpus}", file=self.log, flush=True)
        try:
            self.supervisor.run(cmd, launcher_env(self.env, self.rank, self.gpus),
                                log=self.log, compute=True)
        except Exception as exc:
            if not self.supervisor.abort_event.is_set():
                self.supervisor.abort(exc)
                try:
                    link.send("DONE", 1)
                except OSError:
                    pass
            raise
        link.exchange("DONE", 0)

    def _finish(self, kind):
        # Node 0 owns the output lease. Keep its reader available for ABORT
        # and CLEANUP_DONE until Node 1 has confirmed that its writers exited.
        self.supervisor.finishing = True
        if self.rank == 1:
            self.supervisor.cleanup_compute_local()
            if not self.supervisor.compute_cleanup_ok:
                raise Aborted(self.supervisor.reason or "Node 1 compute cleanup failed")
            self.link.exchange(kind)
        else:
            self.link.receive(kind)
            self.link.send(kind)

    def run(self, link, rank, master, port, key, resources):
        self.link, self.rank, self.master, self.port = link, rank, master, port
        self.env.update(NODE_RANK=str(rank), MASTER_ADDR=master, MASTER_PORT=str(port),
                        PROMOE_SESSION_ID=link.session)
        identity = {k: self.metadata[k] for k in
                    ("config_sha256", "yaml_gpu_count", "resume", "pin_resume", "gate", "git_head")}
        # Compare effective numeric settings before either host claims its GPUs.
        settings = TWO_NODE_DEFAULTS | self.env
        dist_timeout = int(settings["PROMOE_DIST_TIMEOUT_SEC"])
        bucket_cap = int(settings.get("PROMOE_DDP_BUCKET_CAP_MB", "100"))
        loader_timeout = float(settings["PROMOE_DATALOADER_TIMEOUT_SEC"])
        if dist_timeout <= 0 or bucket_cap <= 0:
            raise ValueError("PROMOE_DIST_TIMEOUT_SEC and PROMOE_DDP_BUCKET_CAP_MB must be positive")
        if not math.isfinite(loader_timeout) or loader_timeout < 0:
            raise ValueError("PROMOE_DATALOADER_TIMEOUT_SEC must be finite and nonnegative")
        identity.update(experiment_key=key, comm_hook=self.env.get("PROMOE_DDP_COMM_HOOK", "").strip().lower() or "none",
                        dist_timeout=dist_timeout, ddp_bucket_cap_mb=bucket_cap, dataloader_timeout=loader_timeout,
                        run_id_value=self.env.get("PROMOE_RUN_ID", "").strip())
        if link.exchange("VERIFY", identity) != identity:
            raise Aborted("experiment/config/resume/run ID mismatch or inconsistent DDP or timeout settings")
        if rank == 0:
            bucket = os.path.realpath(self.metadata["output_base"])
            name = hashlib.sha256(bucket.encode()).hexdigest() + ".lock"
            path = self.root / "scripts/_run_times/.experiment_locks" / name
            self.output_lease = resources.enter_context(Lease(path, master, self.supervisor.abort))
            link.send("LOCKED")
        else:
            link.receive("LOCKED")
        try:
            self.gpus = self.supervisor.claim(self.root, self.env)
        except Exception as exc:
            self.supervisor.abort(exc)
            try:
                link.send("CLAIM_FAILED", str(exc))
            except OSError:
                pass
            raise
        link.exchange("CLAIM_OK")
        self.env.update(PROMOE_GPU_IDS_OVERRIDE=self.gpus, PROMOE_EVAL_GPU=self.gpus.split(",")[0])
        if rank == 1:
            self.env["LOG"] = str(Path(self.env["LOG"]).with_suffix(".node1.log"))
        preflight = self.action("preflight") if rank == 0 else None
        if rank == 0:
            link.send("PREFLIGHT_OK", preflight)
        else:
            preflight = link.receive("PREFLIGHT_OK")
        path = Path(self.env["LOG"])
        path.parent.mkdir(parents=True, exist_ok=True)
        if identity["resume"] != "1":
            path.write_text("")
        self.log = resources.enter_context(path.open("a"))
        self.resources = resources
        print(f"Node {rank}/2 {master}:{port} GPUs={self.gpus} config={self.env['CONFIG']}",
              file=self.log, flush=True)
        for index, step in enumerate(self.metadata["steps"].split(","), 1):
            link.phase = f"{step}/plan"
            if rank == 0:
                plan = self.action("plan", step, index, preflight["resuming_after_300k"])
                link.send("PLAN", plan)
            else:
                plan = link.receive("PLAN")
            action = plan["action"]
            if action == "skip":
                continue
            if action == "stop_gate":
                self._finish("STOP_ACK")
                return
            if action not in ("train_sample_eval", "sample_eval"):
                raise Aborted(f"invalid stage plan: {plan}")
            self.action("log_version", index)
            if action == "train_sample_eval":
                with self.training_config(plan) as config:
                    self.run_distributed_phase("train", config, step)
            self.run_distributed_phase("sample", self.env["CONFIG"], step)
            link.phase = f"{step}/eval"
            if rank == 0:
                wait_for_sample_visibility(self.root, self.metadata, step, self.supervisor)
                self.action("evaluate", step)
                link.send("EVAL_RESULT", "ok")
            elif link.receive("EVAL_RESULT") != "ok":
                raise Aborted("evaluation failed")
        link.phase = "finish"
        self._finish("FINISH_ACK")

    @contextmanager
    def training_config(self, plan):
        # On abort the outer stack runs only after the launcher and workers exit.
        tmp = tempfile.TemporaryDirectory(dir=Path(self.env["LOG"]).parent, prefix=".xl-")
        self.resources.callback(tmp.cleanup)
        config = Path(tmp.name) / Path(self.env["CONFIG"]).name
        result = self.action("render_config", config, plan["target_num_steps"], plan["resume_step"])
        digest = result["temp_config_sha256"]
        if self.link.exchange("TEMP_CONFIG", digest) != digest:
            raise Aborted("training configurations differ")
        yield config
        tmp.cleanup()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Clean up a disconnected two-node controller's workers.")
    parser.add_argument("--reap-compute", action="store_true", required=True)
    parser.add_argument("session")
    parser.add_argument("rank", type=int, choices=(0, 1))
    args = parser.parse_args()
    raise SystemExit(0 if reap_compute_processes(args.session, args.rank) else 1)
