"""Local TCP, lease, SSH and failure-injection tests. No cluster commands."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import errno
import io
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import select
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, call, patch
import uuid

from scripts._run_times import nas_lease, two_node, two_node_control
from scripts._run_times.nas_lease import Busy, Lease, LEASE_TTL, current_lease
from scripts._run_times.two_node_control import Aborted, Channel, Supervisor, send_frame
from test.test_two_node_corr_router_pipeline import PipelineFixture, RT, free_pair


class ControlTests(unittest.TestCase):
    def test_pid_starttime_parses_comm_and_handles_disappearing_processes(self):
        # Fields 4..21 precede starttime, even with embedded ')' and newlines.
        stat = b"42 (worker)\nchild) S " + b"0 " * 18 + b"87321 999\n"
        with patch.object(Path, "read_bytes", side_effect=[stat, FileNotFoundError(), b"incomplete"]):
            self.assertEqual(two_node_control._pid_starttime(42), 87321)
            self.assertIsNone(two_node_control._pid_starttime(42))
            self.assertIsNone(two_node_control._pid_starttime(42))

    def test_slow_scan_cannot_skip_kill_and_broken_stderr_is_safe(self):
        errors = Mock()
        errors.write.side_effect = BrokenPipeError
        with patch.object(two_node_control, "_compute_pids", return_value=[98763]), \
                patch.object(two_node_control, "_pid_starttime", return_value=17), \
                patch("time.monotonic", side_effect=[0, 100, 200, 300]), patch("time.sleep"), \
                patch("os.kill") as kill, patch("sys.stderr", errors):
            self.assertFalse(two_node_control.reap_compute_processes("slow", 0))
        self.assertEqual(kill.call_args_list, [call(98763, signal.SIGTERM), call(98763, signal.SIGKILL)])
        errors.write.assert_called()

    def test_reaper_resignals_reused_pid_in_both_phases(self):
        with patch.object(two_node_control, "_compute_pids", side_effect=[[42]] * 6 + [[]]), \
                patch.object(two_node_control, "_pid_starttime", side_effect=[10, 11, 11, 11, 12, 12]), \
                patch("time.monotonic", side_effect=[0, .5, 1, 2, 2.5, 2.9]), patch("time.sleep"), \
                patch("os.kill") as kill:
            self.assertTrue(two_node_control.reap_compute_processes("reuse", 1, term_timeout=1, kill_timeout=1))
        self.assertEqual(kill.call_args_list, [call(42, signal.SIGTERM)] * 2 + [call(42, signal.SIGKILL)] * 2)

    def test_reaper_forgets_departed_pids_and_signals_new_kill_targets(self):
        scans = [[42, 43], [43], [42, 43], [42, 43], [43], [42, 43, 44], []]
        with patch.object(two_node_control, "_compute_pids", side_effect=scans), \
                patch.object(two_node_control, "_pid_starttime", return_value=None), \
                patch("time.monotonic", side_effect=[0, .5, 1, 2, 2.5, 2.9]), patch("time.sleep"), \
                patch("os.kill") as kill:
            self.assertTrue(two_node_control.reap_compute_processes("prune", 0, term_timeout=1, kill_timeout=1))
        self.assertCountEqual(kill.call_args_list, [call(42, signal.SIGTERM)] * 2 + [call(43, signal.SIGTERM)]
                              + [call(42, signal.SIGKILL)] * 2 + [call(43, signal.SIGKILL), call(44, signal.SIGKILL)])

    def test_reaper_cli_accepts_leading_dash_session(self):
        result = subprocess.run([sys.executable, "-B", two_node_control.__file__, "--reap-compute", "--", "-abc", "0"],
                                capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_reaper_scopes_signals_to_session_and_node_and_skips_itself(self):
        session = uuid.uuid4().hex
        with ExitStack() as stack:
            def start(token, rank):
                env = dict(os.environ, PROMOE_COMPUTE_SESSION_ID=token, NODE_RANK=str(rank))
                child = subprocess.Popen([sys.executable, "-B", "-c",
                    "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
                    "print('ready',flush=True); time.sleep(20)"], env=env,
                    start_new_session=True, stdout=subprocess.PIPE)
                stack.callback(child.communicate, timeout=3)
                stack.callback(child.kill)
                self.assertEqual(child.stdout.readline(), b"ready\n")
                return child

            worker = start(session, 0)
            peer = start(session, 1)
            other = start(session + "other", 0)
            with patch.object(two_node_control.os, "getpid", return_value=worker.pid):
                self.assertEqual(two_node_control._compute_pids(session, 0), [])
            self.assertTrue(two_node_control.reap_compute_processes(session, 0, term_timeout=.15, kill_timeout=2))
            self.assertEqual(worker.wait(timeout=2), -signal.SIGKILL)
            self.assertIsNone(peer.poll())
            self.assertIsNone(other.poll())

    def test_bad_manual_override_does_not_start_guard(self):
        supervisor = Supervisor()
        supervisor.session, supervisor.rank = "bad-ids", 0
        with patch.object(subprocess, "Popen") as launch:
            for override in ("1,2,2,3", "0,1,2", "-1,0,1,2"):
                with self.assertRaises(ValueError):
                    supervisor.claim(Path("."), {"PROMOE_GPU_IDS_OVERRIDE": override})
            launch.assert_not_called()

    def test_ssh_argv_quoting_and_environment_boundaries(self):
        env = {k: "x y'z" for k in two_node.FORWARD | {"NCCL_SOCKET_IFNAME"}}
        env["PROMOE_DIST_TIMEOUT_SEC"] = "3210"
        env.update(CUDA_VISIBLE_DEVICES="3", RANK="42", PROMOE_GPU_IDS_OVERRIDE="3",
                   PROMOE_CLAIMED_GPUS="4", WORLD_SIZE="5")
        command = two_node.ssh_command("worker-1", "/a b", "wrap ' file", "host", 29500, "sid", env)
        tokens = shlex.split(command[-1])
        self.assertEqual(tokens[:5], ["cd", "/a b", "&&", "exec", "env"])
        self.assertEqual(tokens[-2:], ["bash", "wrap ' file"])
        remote = dict(item.split("=", 1) for item in tokens[5:-2])
        for key, value in env.items():
            if key in two_node.FORWARD or key.startswith("NCCL_"):
                self.assertEqual(remote[key], value)
            else:
                self.assertNotIn(key, remote)
        self.assertEqual(remote["NODE_RANK"], "1")
        self.assertEqual(remote["PROMOE_DIST_TIMEOUT_SEC"], "3210")
        for address in ("127.0.0.1", "0.0.0.0"):
            with self.assertRaises(ValueError):
                two_node.master_address(address)

    def test_leader_acknowledges_cleanup_even_before_output_lease(self):
        env = dict(REPO_ROOT=".", PROMOE_WRAPPER_PATH="wrapper.sh", CONFIG="cfg.yaml",
                   NODE_RANK="0", MASTER_ADDR="127.0.0.1", MASTER_PORT="29623")
        args = Mock(auto=False, peer=None, master_addr=None, port=None)
        supervisor, link = Mock(), Mock(session="early")
        with ExitStack() as stack:
            stack.enter_context(patch.object(two_node, "master_address", return_value="127.0.0.1"))
            stack.enter_context(patch.object(two_node, "listener", return_value=(Mock(), 29623)))
            stack.enter_context(patch.object(two_node, "handshake", return_value=link))
            pipeline = stack.enter_context(patch.object(two_node, "Pipeline")).return_value
            pipeline.output_lease = None
            pipeline.run.side_effect = Aborted("verify failed")
            with self.assertRaisesRegex(Aborted, "verify failed"):
                two_node.run(args, env, supervisor, stack)
        self.assertEqual(link.send.call_args_list, [call("ABORT", "verify failed"), call("CLEANUP_ACK", True)])
        link.wait_peer_stopped.assert_not_called()

    def test_session_required_except_implicit_manual_launch(self):
        for required in (True, False):
            with self.subTest(required=required), socket.create_server(("127.0.0.1", 0)) as server, \
                    socket.create_connection(server.getsockname()) as client:
                send_frame(client, dict(protocol=1, type="HELLO", experiment="arm", session_id=None))
                args = (server, "127.0.0.1", server.getsockname()[1]-1, "my-session",
                        "arm", Supervisor(), time.monotonic()+2)
                if required:
                    with self.assertRaisesRegex(Aborted, "Missing peer session"):
                        two_node.handshake(*args, require_remote_session=True)
                else:
                    link = two_node.handshake(*args, require_remote_session=False)
                    try:
                        self.assertEqual(json.loads(client.recv(1024))["session_id"], "my-session")
                    finally:
                        link.close()

    def test_port_probe_allows_time_wait(self):
        with ExitStack() as stack, patch.object(socket, "socket") as probe, \
                patch.object(socket, "create_server") as server:
            two_node.listener(stack, "127.0.0.1", 29623)
            sock = probe.return_value.__enter__.return_value
            self.assertEqual(sock.method_calls[:2], [
                call.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1), call.bind(("", 29623))])
            server.assert_called_once_with(("", 29624))

    def test_auto_connection_failure_backs_off_then_rediscovers(self):
        for failure in (ConnectionRefusedError(), TimeoutError(), EOFError(), ConnectionResetError(), OSError()):
            with self.subTest(failure=failure), ExitStack() as stack:
                sup = Supervisor()
                wait = stack.enter_context(patch.object(sup.abort_event, "wait", return_value=False))
                socket_mock = Mock()
                connect = stack.enter_context(patch.object(socket, "create_connection", return_value=socket_mock))
                if isinstance(failure, ConnectionRefusedError):
                    connect.side_effect = failure
                else:
                    stack.enter_context(patch.object(two_node, "_read_hello", side_effect=failure))
                result = two_node.handshake(None, "127.0.0.1", 29623, "old", "arm", sup,
                                            time.monotonic() + 10, require_remote_session=True,
                                            discovery_path=Path("rendezvous.old.json"))
                self.assertIsNone(result)
                connect.assert_called_once()
                wait.assert_called_once_with(0.2)
                if connect.side_effect is None:
                    socket_mock.close.assert_called_once()

    def test_auto_reenters_discovery_with_original_deadline_after_hello_timeout(self):
        sup = Supervisor()
        args = Mock(auto=True, peer=None, master_addr=None, port=None)
        env = dict(REPO_ROOT=".", PROMOE_WRAPPER_PATH="wrapper.sh", CONFIG="cfg.yaml")
        path = Path("rendezvous.old.json")
        records = [(None, dict(master_addr="127.0.0.1", master_port=p, session_id=s), path)
                   for p, s in ((29623, "old"), (29625, "new"))]
        hello = dict(type="HELLO", experiment=None, protocol=1, session_id="new")
        with ExitStack() as stack:
            discover = stack.enter_context(patch.object(two_node, "discover", side_effect=records))
            connect = stack.enter_context(patch.object(socket, "create_connection"))
            pipeline = stack.enter_context(patch.object(two_node, "Pipeline"))
            channel = stack.enter_context(patch.object(two_node, "Channel"))
            wait = stack.enter_context(patch.object(sup.abort_event, "wait", return_value=False))
            original = two_node.handshake

            def handshake(*args, **kwargs):
                hello["experiment"] = args[4]
                return original(*args, **kwargs)

            stack.enter_context(patch.object(two_node, "handshake", side_effect=handshake))
            stack.enter_context(patch.object(two_node, "_read_hello", side_effect=[TimeoutError(), hello]))
            with ExitStack() as resources:
                two_node.run(args, env, sup, resources)
            self.assertEqual(discover.call_count, 2)
            self.assertEqual(discover.call_args_list[0].args[6], discover.call_args_list[1].args[6])
            self.assertEqual([c.args[0][1] for c in connect.call_args_list], [29624, 29626])
            wait.assert_called_once_with(0.2)
            self.assertEqual(channel.call_args.args[-1], "new")
            pipeline.return_value.run.assert_called_once()

    def test_accept_retries_transient_errors_but_not_bad_descriptor(self):
        with ExitStack() as stack:
            server = stack.enter_context(socket.create_server(("127.0.0.1", 0)))
            client = stack.enter_context(socket.create_connection(server.getsockname(), timeout=2))
            send_frame(client, dict(protocol=1, type="HELLO", experiment="arm", session_id="sid"))
            listener = Mock(wraps=server)
            listener.accept.side_effect = [ConnectionAbortedError(), BlockingIOError(), server.accept()]
            link = two_node.handshake(listener, "127.0.0.1", 29623, "sid", "arm",
                                      Supervisor(), time.monotonic() + 3)
            stack.callback(link.close)
            self.assertEqual(listener.accept.call_count, 3)
            self.assertEqual(server.fileno(), -1)
            self.assertEqual(json.loads(client.recv(1024))["session_id"], "sid")
        listener.accept.side_effect = OSError(errno.EBADF, "closed listener")
        with self.assertRaises(OSError) as raised:
            two_node.handshake(listener, "127.0.0.1", 29623, "sid", "arm", Supervisor(), time.monotonic()+2)
        self.assertEqual(raised.exception.errno, errno.EBADF)

    def test_auto_rebound_port_rejects_stale_hello_but_accepts_new_peer(self):
        with ExitStack() as stack:
            server = stack.enter_context(socket.create_server(("127.0.0.1", 0)))
            server.settimeout(0.25)
            address = server.getsockname()
            for experiment, session in (("old-arm", "old"), ("other", "new"), ("arm", "old"), ("arm", "new")):
                client = stack.enter_context(socket.create_connection(server.getsockname(), timeout=2))
                send_frame(client, dict(protocol=1, type="HELLO", experiment=experiment, session_id=session))
            send_frame(client, dict(protocol=1, type="VERIFY", session_id="new", phase_id="bootstrap",
                                    seq=1, payload="queued"))
            link = two_node.handshake(server, "127.0.0.1", server.getsockname()[1]-1, "new", "arm",
                                      Supervisor(), time.monotonic()+3, require_remote_session=True,
                                      discovery_path=Path("rendezvous.old.json"))
            stack.callback(link.close)
            self.assertEqual(json.loads(client.recv(1024))["session_id"], "new")
            self.assertEqual(link.receive("VERIFY"), "queued")
            self.assertEqual(server.fileno(), -1)
            # No unserviced connection queue on P+1 after the successful pairing.
            sup = Supervisor()
            with patch.object(sup.abort_event, "wait", wraps=sup.abort_event.wait) as wait:
                self.assertIsNone(two_node.handshake(None, address[0], address[1]-1, "old", "old-arm",
                                                     sup, time.monotonic()+3, discovery_path=Path("rendezvous.old.json")))
                wait.assert_called_once_with(0.2)

    def test_failure_reporting_preserves_the_original_exception_on_disconnect(self):
        sup = Supervisor()
        metadata = dict(config_sha256="sha", yaml_gpu_count="8", resume="0", pin_resume="0", gate="", git_head="rev")
        with patch.object(two_node.Pipeline, "action", return_value=metadata):
            pipeline = two_node.Pipeline(sup, {"REPO_ROOT": "."})
        link = Mock(session="sid")
        link.exchange.side_effect = lambda kind, value: value
        def disconnected(kind, *args):
            if kind != "READY":
                sup.abort("control connection closed")  # concurrent reader observes EOF during send
                raise BrokenPipeError("peer disconnected")

        link.send.side_effect = disconnected
        claim_error = RuntimeError("claim failed")
        with patch.object(sup, "claim", side_effect=claim_error), self.assertRaises(RuntimeError) as raised:
            pipeline.run(link, 1, "host", 29623, "arm", None)
        self.assertIs(raised.exception, claim_error)
        self.assertEqual(sup.reason, "claim failed")
        link.send.assert_called_once_with("CLAIM_FAILED", "claim failed")

        pipeline.log, pipeline.gpus = io.StringIO(), "0,1,2,3"
        launch_error = RuntimeError("launcher failed")
        sup = pipeline.supervisor = Supervisor()
        with patch.object(sup, "run", side_effect=launch_error), self.assertRaises(RuntimeError) as raised:
            pipeline.run_distributed_phase("train", "test.yaml", 300000)
        self.assertIs(raised.exception, launch_error)
        self.assertEqual(sup.reason, "launcher failed")
        link.send.assert_called_with("DONE", 1)

    def test_heartbeat_while_waiting_for_evaluation_and_eof(self):
        server = socket.create_server(("127.0.0.1", 0))
        with server:
            client = socket.create_connection(server.getsockname())
            peer = server.accept()[0]
        left, right = Supervisor(), Supervisor()
        a = Channel(peer, peer.makefile("rb"), left, "session", interval=.03, timeout=.6)
        b = Channel(client, client.makefile("rb"), right, "session", interval=.03, timeout=.6)
        try:
            time.sleep(.8)
            left.check()
            right.check()
            a.send("EVAL_RESULT", "ok")
            self.assertEqual(b.receive("EVAL_RESULT"), "ok")
            a.close()
            self.assertTrue(right.abort_event.wait(2))
        finally:
            b.close()
            if not a.closed.is_set():
                a.close()

    def test_local_only_flock_cannot_bypass_nas_lease(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "experiment.lock"
            with Lease(lock, "127.0.0.1", self.fail) as owner:
                self.assertEqual(owner.generation, 0)
                self.assertEqual(owner.metadata.name, "experiment.lease.0")
                self.assertTrue(nas_lease._reachable(owner.probe, owner.token))
                self.assertFalse(nas_lease._reachable(owner.probe, "wrong-token"))
                # Simulate an NFS client whose independent, local flock succeeded.
                with patch.object(nas_lease, "_reachable") as probe, self.assertRaises(Busy):
                    with Lease(lock, "127.0.0.1", self.fail, locked=True):
                        self.fail("concurrent writer")
                probe.assert_not_called()
                os.utime(owner.metadata, (0, 0))
                with self.assertRaises(Busy):
                    with Lease(lock, "127.0.0.1", self.fail, locked=True):
                        self.fail("live TCP owner evicted")
                self.assertEqual(current_lease(lock)[1]["token"], owner.token)
            self.assertTrue(lock.is_file())
            self.assertEqual(current_lease(lock)[1], {"state": "released", "token": owner.token})
            with Lease(lock, "127.0.0.1", self.fail) as next_owner:
                self.assertEqual(next_owner.generation, 1)
                self.assertFalse(owner.metadata.exists())
            self.assertEqual(current_lease(lock)[:2], (1, {"state": "released", "token": next_owner.token}))

    def test_channel_delivers_cleanup_confirmation_after_abort(self):
        for kind, reason, ok in (("ABORT", "failed", True), ("DONE", 1, False),
                                 ("CLAIM_FAILED", "unavailable", True)):
            with self.subTest(kind=kind), ExitStack() as stack:
                left, right = Supervisor(), Supervisor()
                a, b = socket.socketpair()
                leader = Channel(a, a.makefile("rb"), left, "sid")
                follower = Channel(b, b.makefile("rb"), right, "sid")
                stack.callback(leader.close)
                stack.callback(follower.close)
                follower.send(kind, reason)
                self.assertTrue(left.abort_event.wait(2))
                self.assertFalse(leader.wait_peer_stopped(timeout=0.01))
                self.assertFalse(leader.reader_done.is_set())
                leader.send("ABORT", "stopping")
                self.assertTrue(right.abort_event.wait(2))
                follower.send("CLEANUP_DONE", ok)
                self.assertEqual(leader.wait_peer_stopped(timeout=2), ok)
                self.assertTrue(leader.peer_stopped.is_set())
                leader.send("CLEANUP_ACK", True)
                self.assertTrue(follower.wait_cleanup_ack(timeout=2))

    def test_channel_eof_unblocks_cleanup_without_confirmation(self):
        left, right = socket.socketpair()
        channel = Channel(left, left.makefile("rb"), Supervisor(), "sid")
        try:
            right.close()
            self.assertTrue(channel.reader_done.wait(2))
            self.assertFalse(channel.wait_peer_stopped())
            self.assertFalse(channel.wait_cleanup_ack())
        finally:
            channel.close()

    def test_reused_probe_port_with_wrong_pong_does_not_hold_old_lease(self):
        with tempfile.TemporaryDirectory() as directory, socket.create_server(("127.0.0.1", 0)) as other:
            lock = Path(directory) / "discovery.lock"
            old = lock.with_suffix(".lease.9")
            old.write_text(json.dumps(dict(state="active", token="old", heartbeat=0,
                                           probe=f"127.0.0.1:{other.getsockname()[1]}")))
            os.utime(old, (0, 0))
            other.settimeout(3)

            def reply():
                for _ in range(2):  # Before and after creating the candidate.
                    with other.accept()[0] as conn:
                        conn.settimeout(2)
                        with conn.makefile("rb") as stream:
                            self.assertEqual(stream.readline(128), b"PING old\n")
                        conn.sendall(b"PONG other-experiment\n")

            with ThreadPoolExecutor(1) as pool:
                response = pool.submit(reply)
                with Lease(lock, "127.0.0.1", self.fail) as owner:
                    response.result(timeout=3)
                    self.assertEqual(owner.generation, 10)
                    self.assertFalse(old.exists())
                    self.assertEqual(current_lease(lock)[1]["token"], owner.token)

    def test_paused_contender_cannot_retire_a_new_owner(self):
        # B either holds the exact generation A wanted, or has already advanced
        # past it and pruned the name, allowing A's delayed O_EXCL to succeed.
        for advance in (False, True):
            with self.subTest(advance=advance), tempfile.TemporaryDirectory() as directory:
                lock = Path(directory) / "experiment.lock"
                old = lock.with_suffix(".lease.0")
                old.write_text(json.dumps({"state": "active", "token": "crashed"}))
                os.utime(old, (0, 0))
                a = Lease(lock, "127.0.0.1", self.fail, locked=True)
                choose = a._next_generation
                paused, resume = threading.Event(), threading.Event()

                def pause_before_create():
                    generation, previous = choose()
                    self.assertEqual(generation, 1)
                    paused.set()
                    self.assertTrue(resume.wait(5))
                    return generation, previous

                clock = Mock(wraps=time)
                clock.time.return_value = time.time()
                with patch.object(nas_lease, "time", clock), patch.object(a, "_next_generation", pause_before_create), \
                        ThreadPoolExecutor(1) as pool:
                    contender = pool.submit(a.__enter__)
                    self.assertTrue(paused.wait(3))
                    clock.time.return_value += LEASE_TTL + 1
                    if advance:
                        with Lease(lock, "127.0.0.1", self.fail, locked=True):
                            pass
                    with Lease(lock, "127.0.0.1", self.fail, locked=True) as b:
                        before = b.metadata.stat()
                        resume.set()
                        with self.assertRaises(Busy):
                            contender.result(timeout=3)
                        generation, record, after = current_lease(lock)
                        self.assertEqual(generation, 2 if advance else 1)
                        self.assertEqual((record["state"], record["token"]), ("active", b.token))
                        self.assertTrue(os.path.samestat(before, after))
                        self.assertEqual(list(lock.parent.glob("*.lease.*")), [b.metadata])

    def test_paused_owner_is_rejected_after_probe_start_before_enter_returns(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            lock = Path(directory) / "experiment.lock"
            a = Lease(lock, "127.0.0.1", self.fail, locked=True)
            b = Lease(lock, "127.0.0.1", self.fail, locked=True)
            scan = nas_lease._generations
            paused = False

            def pause_after_scan(path):
                nonlocal paused
                result = scan(path)
                if result and not paused:
                    paused = True
                    self.assertIsNone(a.probe_thread)
                    os.utime(a.metadata, (0, 0))  # A pauses past TTL before answering PING.
                    stack.enter_context(b)
                return result

            with patch.object(nas_lease, "_generations", side_effect=pause_after_scan), self.assertRaises(Busy):
                with a:
                    self.fail("stale owner must not reach READY or LOCKED")
            self.assertFalse(a.probe_thread.is_alive())
            self.assertTrue(a.thread is None or not a.thread.is_alive())
            self.assertTrue(b._owns_latest())
            self.assertEqual(b.generation, 1)

    def test_resumed_owner_wins_over_contender_with_stale_probe(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            lock = Path(directory) / "experiment.lock"
            a = Lease(lock, "127.0.0.1", self.fail, locked=True)
            b = Lease(lock, "127.0.0.1", self.fail, locked=True)
            scan, choose = nas_lease._generations, b._next_generation
            snapshot = None

            def pause_a_after_scan(path):
                nonlocal snapshot
                result = scan(path)
                if result and snapshot is None:
                    # No probe thread yet. B observes the expired heartbeat and
                    # failed TCP probe, then pauses just before exclusive create.
                    snapshot = ()
                    os.utime(a.metadata, (0, 0))
                    snapshot = choose()
                return result

            with patch.object(nas_lease, "_generations", side_effect=pause_a_after_scan):
                stack.enter_context(a)
            self.assertEqual(snapshot[0], 1)
            self.assertLess(time.time() - a.metadata.stat().st_mtime, LEASE_TTL / 2)
            self.assertTrue(nas_lease._reachable(a.probe, a.token))
            with patch.object(b, "_next_generation", return_value=snapshot), self.assertRaises(Busy):
                with b:
                    self.fail("stale probe admitted two owners")
            self.assertIsNone(b.owner)
            self.assertFalse(b.metadata.exists())
            self.assertTrue(a._owns_latest())
            self.assertEqual(current_lease(lock)[1]["state"], "active")

    def test_takeover_rechecks_each_recovery_signal_and_allows_release(self):
        for change in ("heartbeat", "token", "mtime", "probe", "released"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                lock = Path(directory) / "experiment.lock"
                old = lock.with_suffix(".lease.0")
                record = dict(state="active", token="old", heartbeat=0, probe="127.0.0.1:1")
                old.write_text(json.dumps(record))
                os.utime(old, (0, 0))
                lease = Lease(lock, "127.0.0.1", self.fail, locked=True)
                with patch.object(nas_lease, "_reachable", return_value=False):
                    snapshot = lease._next_generation()
                if change == "released":
                    record["state"] = "released"
                elif change in ("heartbeat", "token"):
                    record[change] = 1 if change == "heartbeat" else "renewed"
                old.write_text(json.dumps(record))
                # Keep even the changed mtime expired, isolating the comparison.
                os.utime(old, (0, 1 if change == "mtime" else 0))
                with patch.object(lease, "_next_generation", return_value=snapshot), \
                        patch.object(nas_lease, "_reachable", return_value=change == "probe") as probe:
                    if change == "released":
                        with lease:
                            self.assertEqual(lease.generation, 1)
                        probe.assert_not_called()
                    else:
                        with self.assertRaises(Busy):
                            with lease:
                                self.fail("active predecessor replaced")
                        self.assertEqual(json.loads(old.read_text()), record)
                        self.assertIsNone(lease.owner)
                        self.assertFalse(lease.metadata.exists())
                        if change == "probe":
                            probe.assert_called_once_with(record["probe"], record["token"])

    def test_heartbeat_requires_max_generation_token_and_inode(self):
        for mode in ("generation", "token", "inode"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory, \
                    patch.object(nas_lease, "HEARTBEAT_INTERVAL", 0.05):
                lock = Path(directory) / "experiment.lock"
                lost = threading.Event()
                with Lease(lock, "127.0.0.1", lambda _: lost.set()) as owner:
                    original = owner.metadata.read_text()
                    if mode == "generation":
                        lock.with_suffix(".lease.1").write_text(original)
                    elif mode == "token":
                        owner.metadata.write_text(original.replace(owner.token, "b"*32))
                    else:
                        other = lock.with_suffix(".replacement")
                        other.write_text(original)
                        other.replace(owner.metadata)
                    self.assertTrue(lost.wait(2))
                self.assertEqual(current_lease(lock)[1]["state"], "active")

    def test_single_host_release_with_pipe_open(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output.lock"
            proc = subprocess.Popen([sys.executable, "-B", str(Path(two_node.__file__).with_name("nas_lease.py")),
                                     str(path), str(os.getpid())], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, text=True)
            try:
                self.assertTrue(select.select([proc.stdout], [], [], 5)[0])
                self.assertEqual(proc.stdout.readline().strip(), "READY")
                self.assertEqual(current_lease(path)[1]["state"], "active")
                proc.stdin.write("RELEASE\n")
                proc.stdin.flush()
                self.assertEqual(proc.wait(timeout=4), 0)
                self.assertEqual(current_lease(path)[1]["state"], "released")
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.communicate(timeout=3)

    def test_probe_accept_survives_resets(self):
        server, stop = Mock(), threading.Event()

        # End after two transient failures and one successful accept.
        conn = Mock()
        conn.__enter__ = Mock(return_value=conn)
        conn.__exit__ = Mock(return_value=False)
        conn.makefile.return_value = io.BytesIO(b"PING live\n")
        conn.sendall.side_effect = lambda data: stop.set()
        server.accept.side_effect = [ConnectionAbortedError(), BlockingIOError(), (conn, None)]
        nas_lease._serve_probes(server, "live", stop)
        self.assertEqual(server.accept.call_count, 3)
        conn.sendall.assert_called_once_with(b"PONG live\n")

    def test_single_host_eof_without_release_notifies_parent_and_stops_last_group(self):
        reader, writer = os.pipe()
        with os.fdopen(writer, "wb") as stream:
            stream.write(b"TASK 12345\nTASK 0\nTASK 12346\n")
        events = []
        with tempfile.TemporaryDirectory() as directory, patch.object(signal, "signal"), \
                patch.object(os, "kill", side_effect=lambda *args: events.append(args)), \
                patch.object(nas_lease, "_stop_task_group", side_effect=lambda pgid: events.append(pgid) or True), \
                patch.object(nas_lease, "local_address", return_value="127.0.0.1"), \
                os.fdopen(reader) as stdin, patch.object(sys, "stdin", stdin), \
                patch.object(sys, "stdout", io.StringIO()), patch.object(sys, "stderr", io.StringIO()):
            path = Path(directory) / "output.lock"
            with self.assertRaises(SystemExit) as raised:
                nas_lease.single_host(path, os.getppid())
            self.assertEqual(raised.exception.code, 1)
            self.assertEqual(events, [(os.getppid(), signal.SIGTERM), 12346])
            self.assertEqual(current_lease(path)[1]["state"], "released")

    def test_broken_stderr_still_stops_group_and_keeps_failed_cleanup_unreleased(self):
        for stopped in (True, False):
            with self.subTest(stopped=stopped), tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                lock = Path(directory) / "out.lock"
                reader, writer = os.pipe()
                with os.fdopen(writer, "wb") as pipe:
                    pipe.write(b"TASK 98765\n")
                err_reader, err_writer = os.pipe()
                os.close(err_reader)
                stdin = stack.enter_context(os.fdopen(reader))
                raw = stack.enter_context(os.fdopen(err_writer, "wb", buffering=0))
                stderr = stack.enter_context(io.TextIOWrapper(raw, write_through=True))
                stack.enter_context(patch.object(sys, "stdin", stdin))
                stack.enter_context(patch.object(sys, "stdout", io.StringIO()))
                stack.enter_context(patch.object(sys, "stderr", stderr))
                stack.enter_context(patch.object(signal, "signal"))
                stack.enter_context(patch.object(nas_lease, "local_address", return_value="127.0.0.1"))
                kill = stack.enter_context(patch.object(os, "kill"))
                stop = stack.enter_context(patch.object(nas_lease, "_stop_task_group", return_value=stopped))
                with self.assertRaises(SystemExit) as raised:
                    nas_lease.single_host(lock, os.getppid())
                self.assertEqual(raised.exception.code, 1)
                kill.assert_called_once_with(os.getppid(), signal.SIGTERM)
                stop.assert_called_once_with(98765)
                self.assertEqual(current_lease(lock)[1]["state"], "released" if stopped else "active")
                if not stopped:
                    with self.assertRaises(Busy):
                        with Lease(lock, "127.0.0.1", self.fail):
                            self.fail("unconfirmed shutdown must respect TTL")

    def test_uninterruptible_group_has_bounded_term_and_kill_waits(self):
        with patch.object(nas_lease, "_live_pgid_pids", return_value=[98765]), \
                patch.object(os, "killpg") as killpg, patch.object(time, "sleep"), \
                patch.object(time, "monotonic", side_effect=[0, 1, 3, 3, 3.5, 4]):
            self.assertFalse(nas_lease._stop_task_group(98765))
        self.assertEqual(killpg.call_args_list, [call(98765, signal.SIGTERM), call(98765, signal.SIGKILL)])

    def test_release_precedes_late_sigterm_during_nas_close(self):
        reader, writer = os.pipe()
        with os.fdopen(writer, "wb") as stream:
            stream.write(b"RELEASE\n")
        with patch.object(signal, "signal") as register, patch.object(os, "kill") as kill, \
                patch.object(nas_lease, "Lease") as lease, patch.object(nas_lease, "local_address"), \
                os.fdopen(reader) as stdin, patch.object(sys, "stdin", stdin), patch.object(sys, "stdout", io.StringIO()):
            def slow_close(*_):
                register.call_args.args[1](signal.SIGTERM, None)

            lease.return_value.__exit__.side_effect = slow_close
            nas_lease.single_host("unused.lock", os.getppid())
            lease.return_value.__exit__.assert_called_once()
            kill.assert_not_called()

    def test_old_leader_cleanup_cannot_unlink_current_discovery(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as old, ExitStack() as new, \
                patch.object(two_node, "master_address", return_value="127.0.0.1"), \
                patch.object(nas_lease.fcntl, "flock"):
            def elect(resources):
                return two_node.discover(resources, Supervisor(), Path(directory), "same-arm",
                                         None, free_pair(), time.monotonic() + 3, {})

            _, first, old_path = elect(old)
            self.assertEqual(old_path.name, f"rendezvous.{first['session_id']}.json")
            os.utime(old_path.with_name("discovery.lease.0"), (0, 0))
            with patch.object(nas_lease, "_reachable", return_value=False):
                _, second, new_path = elect(new)
            self.assertNotEqual(old_path, new_path)
            self.assertTrue(old_path.exists() and new_path.exists())
            self.assertEqual(elect(new), (None, second, new_path))
            old.close()  # A resumes cleanup only after B has published its record.
            self.assertFalse(old_path.exists())
            self.assertTrue(new_path.exists())
            self.assertEqual(elect(new), (None, second, new_path))
            new.close()
            self.assertFalse(new_path.exists())

    def test_crashed_publisher_recovery_and_one_listener(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "discovery.lock"
            source = ("import sys,os; from scripts._run_times.nas_lease import Lease; "
                      "lock=Lease(sys.argv[1],('127.0.0.1',1),print); lock.__enter__(); os._exit(0)")
            subprocess.run([sys.executable, "-B", "-c", source, str(path)], check=True)
            os.utime(path.with_suffix(".lease.0"), (0, 0))
            with Lease(path, "127.0.0.1", self.fail) as owner:
                self.assertEqual(owner.generation, 1)
                self.assertEqual(current_lease(path)[1]["state"], "active")
            with ExitStack() as resources, patch.object(two_node, "master_address", return_value="127.0.0.1"), \
                    patch.object(two_node, "listener", wraps=two_node.listener) as bind:
                params = (resources, Supervisor(), Path(directory), uuid.uuid4().hex,
                          None, free_pair(), time.monotonic()+3, {})
                server, record, published = two_node.discover(*params)
                self.assertIsNotNone(server)
                self.assertEqual(two_node.discover(*params)[1], record)
                two_node.publish(published, dict(record, state="paired"))
                with self.assertRaisesRegex(RuntimeError, "already paired"):
                    two_node.discover(*params)
                self.assertEqual(bind.call_count, 1)
            self.assertFalse(published.exists())


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.sup = Supervisor()
        self.sup.session = "paired"
        self.sup.rank = 0
        self.sup.abort("cancelled")
        self.sup.active = Mock(pid=98760)
        self.sup.holder = Mock(pid=98761)
        self.sup.holder.poll.return_value = None
        self.sup.ssh = Mock(pid=98762, returncode=0)

    def test_timeout_and_unkillable_worker_do_not_block_release(self):
        self.sup.active.wait.side_effect = subprocess.TimeoutExpired("agent", 5)
        with patch.object(two_node_control, "_compute_pids", return_value=[98763]), \
                patch.object(two_node_control, "_pid_starttime", return_value=5), \
                patch("os.killpg") as killpg, patch("os.kill") as kill, \
                patch("time.monotonic", side_effect=[0, 31, 32, 43]), patch("time.sleep"), \
                patch("sys.stderr", new_callable=io.StringIO) as errors:
            self.sup.cleanup()
        self.assertIn("still present after SIGKILL", errors.getvalue())
        self.assertIn("did not exit after SIGKILL", errors.getvalue())
        self.assertFalse(self.sup.compute_cleanup_ok)
        self.assertIsNone(self.sup.active)
        self.assertEqual(killpg.call_args_list, [call(98760, signal.SIGTERM), call(98760, signal.SIGKILL)])
        self.assertEqual(kill.call_args_list, [call(98763, signal.SIGTERM), call(98763, signal.SIGKILL)])
        self.sup.holder.stdin.write.assert_not_called()
        self.sup.holder.stdin.close.assert_called_once()
        self.sup.holder.wait.assert_called_once_with(timeout=20)
        self.sup.ssh.wait.assert_called_once_with(timeout=30)

    def test_holder_exit_and_pipe_failures_are_quiet(self):
        for fault in ("exited", "write", "flush", "stdin.close", "stdout.close"):
            with self.subTest(fault=fault), patch("sys.stderr", new_callable=io.StringIO) as errors:
                holder = self.sup.holder = Mock()
                self.sup.compute_cleanup_ok = True
                holder.poll.return_value = 1 if fault == "exited" else None
                if fault in ("write", "flush"):
                    getattr(holder.stdin, fault).side_effect = BrokenPipeError
                if fault in ("exited", "stdin.close"):
                    holder.stdin.close.side_effect = BrokenPipeError
                if fault in ("exited", "stdout.close"):
                    holder.stdout.close.side_effect = OSError("closed")
                self.sup._cleanup_holder()
                if fault == "exited":
                    holder.stdin.write.assert_not_called()
                    holder.stdin.flush.assert_not_called()
                else:
                    holder.stdin.write.assert_called_once_with(b"RELEASE\n")
                holder.stdin.close.assert_called_once()
                holder.stdout.close.assert_called_once()
                holder.wait.assert_called_once()
                self.assertEqual(errors.getvalue(), "")

    def test_teardown_exceptions_are_isolated(self):
        active = self.sup.active
        self.sup.holder.stdin.close.side_effect = BrokenPipeError
        with patch.object(self.sup, "_stop_group", side_effect=OSError("agent failed")), \
                patch.object(two_node_control, "_compute_pids", side_effect=OSError("proc unavailable")) as scan, \
                patch("sys.stderr", new_callable=io.StringIO):
            self.sup.cleanup()
        active.stdout.close.assert_called_once()
        self.assertIsNone(self.sup.active)
        self.assertFalse(self.sup.compute_cleanup_ok)
        scan.assert_called_once()
        self.sup.holder.stdin.write.assert_not_called()
        self.sup.holder.stdin.close.assert_called_once()
        self.sup.holder.wait.assert_called_once_with(timeout=20)
        self.sup.ssh.wait.assert_called_once_with(timeout=30)

    def test_local_cleanup_is_idempotent_and_precedes_holder_cleanup(self):
        with patch.object(self.sup, "_stop_group") as stop, \
                patch.object(two_node_control, "_compute_pids", return_value=[]) as scan:
            active = self.sup.active
            self.sup.cleanup_compute_local()
            self.assertTrue(self.sup.compute_cleanup_ok)
            self.assertIsNone(self.sup.active)
            self.sup.holder.stdin.close.assert_not_called()
            self.sup.cleanup()
            stop.assert_called_once_with(active)
            scan.assert_called_once_with(self.sup.compute_tag, 0)
            self.sup.holder.stdin.write.assert_called_once_with(b"RELEASE\n")
            self.sup.holder.stdin.flush.assert_called_once()
            self.sup.holder.stdin.close.assert_called_once()
            self.sup.holder.wait.assert_called_once_with(timeout=5)


class ControllerFailureTests(PipelineFixture):
    def _kill_controller_and_check_guard(self, *, manual):
        # Real loopback control channel, mock GPU discovery and CPU-only job stand-ins.
        stage = "run_eval.py" if manual else "train.py"
        opts = dict(PROMOE_NNODES="2", MASTER_ADDR="127.0.0.1", MASTER_PORT=self.env["PROMOE_MASTER_PORT"],
                    KILL_DURING=stage)
        if manual:
            self.checkpoint(300000)
            opts.update(PROMOE_GPU_IDS_OVERRIDE="1,3,5,7", PROMOE_RESUME="1",
                        PROMOE_SESSION_ID="-manual-" + uuid.uuid4().hex)
        follower = self.start(NODE_RANK="1", PROMOE_GPU_CLAIM_DIR=str(self.root / "claims1"), **opts)
        leader = self.start(NODE_RANK="0", **opts)
        self.wait_until(lambda: (self.root / "watchdog-ready").exists())
        worker = self.calls(0)[-1]
        self.assertEqual(worker["kind"], stage)
        claim_dir = self.root / "claims0"
        claims = {p.name: p.read_text().strip() for p in claim_dir.glob("[0-9]*")}
        if manual:
            self.assertFalse(claim_dir.exists())
        else:
            self.assertEqual(set(claims), {"2", "4", "6", "8"})
            self.assertEqual(len(set(claims.values())), 1)
            holder = int(next(iter(claims.values())))
            self.assertEqual(os.getsid(holder), holder)
        try:
            leader.kill()
            out, _ = leader.communicate(timeout=18)
            self.assertEqual(leader.returncode, -signal.SIGKILL, out)
            self.finish(follower, success=False)
            self.assertEqual(json.loads((self.root / "claims-at-last-write").read_text()), claims)
            self.assertNotIn(worker["pid"], nas_lease._live_pgid_pids(worker["pgid"]))
            self.assertFalse(list(self.root.glob("claims*/[0-9]*")))
            if manual:
                self.assertFalse(claim_dir.exists())
        finally:
            if worker["pid"] in nas_lease._live_pgid_pids(worker["pgid"]):
                os.killpg(worker["pgid"], signal.SIGKILL)

    def test_sigkill_controller_reaps_training_before_releasing_claims(self):
        self._kill_controller_and_check_guard(manual=False)

    def test_sigkill_controller_reaps_manual_override_evaluator(self):
        self._kill_controller_and_check_guard(manual=True)

    def wait_until(self, condition):
        deadline = time.monotonic() + 8
        while not condition():
            if time.monotonic() >= deadline:
                self.fail("timed out waiting for stub")
            time.sleep(.05)

    def test_peer_interrupt_before_handshake_kills_ssh_immediately(self):
        self._interrupt_before_handshake("")

    def test_interrupt_during_partial_hello_stops_ssh_immediately(self):
        self.write("bin/ssh", f"""#!{sys.executable}
import os, socket, time
from pathlib import Path
with socket.create_connection(("127.0.0.1", {int(self.env["PROMOE_MASTER_PORT"]) + 1})) as conn:
    conn.sendall(b'{{"protocol":1,')
    Path("ssh.pid").write_text(str(os.getpid()))
    time.sleep(60)
""")
        proc = self.start("--peer", "worker-1")
        pid_file = self.root / "ssh.pid"
        self.wait_until(lambda: pid_file.exists() and pid_file.stat().st_size)
        time.sleep(.1)  # The socket is connected but HELLO is still incomplete.
        start = time.monotonic()
        proc.send_signal(signal.SIGINT)
        self.assertIn("signal 2", self.finish(proc, success=False))
        self.assertLess(time.monotonic() - start, 2.5)
        self.assertFalse(Path(f"/proc/{int(pid_file.read_text())}").exists())
        self.assert_released()

    def test_unresponsive_ssh_does_not_get_post_handshake_grace(self):
        self._interrupt_before_handshake("trap '' TERM")

    def _interrupt_before_handshake(self, setup):
        self.write("bin/ssh", f'#!/bin/bash\n{setup}\necho $$ > "$REPO_ROOT/ssh.pid"\nexec sleep 60\n')
        proc = self.start("--peer", "worker-1")
        pid_file = self.root / "ssh.pid"
        self.wait_until(lambda: pid_file.exists() and pid_file.stat().st_size)
        pid = int(pid_file.read_text())
        start = time.monotonic()
        proc.send_signal(signal.SIGINT)
        self.finish(proc, success=False)
        self.assertLess(time.monotonic()-start, 5)
        self.assertFalse(Path(f"/proc/{pid}").exists())
        self.assert_released()

    def test_manual_rejects_cli_address_and_port(self):
        for flag, value in [("--port", "30200"), ("--master-addr", "host")]:
            proc = self.start(flag, value, PROMOE_NNODES="2", NODE_RANK="1")
            self.assertIn("require --peer or --auto", self.finish(proc, success=False))
            self.assertEqual(proc.returncode, 2)

    def test_manual_requires_an_explicit_master_port(self):
        self.env.pop("MASTER_PORT")
        for values in ({}, {"MASTER_PORT": ""}):
            with self.subTest(values=values):
                proc = self.start(PROMOE_NNODES="2", NODE_RANK="0", MASTER_ADDR="127.0.0.1", **values)
                self.assertIn("NODE_RANK, MASTER_ADDR and MASTER_PORT", self.finish(proc, success=False))
                self.assertEqual(proc.returncode, 2)
        self.assertFalse(self.output.exists())

    def _finish_with_residual(self, failed_rank, *, gate_stop=False):
        # Real controller main() and handshake, with one local reaper reporting
        # an unkillable worker after all scheduled work has completed.
        entry = self.root / RT / "two_node.py"
        entry.write_text(entry.read_text().replace("raise SystemExit", f"""
import two_node_control
reap = two_node_control.reap_compute_processes
def simulate_residual(session, rank, **kwargs):
    if rank == {failed_rank}:
        return False
    return reap(session, rank, **kwargs)
two_node_control.reap_compute_processes = simulate_residual
raise SystemExit"""))
        self.checkpoint(300000 if gate_stop else 500000)
        self.evaluated(300000)
        opts = dict(PROMOE_NNODES="2", MASTER_ADDR="127.0.0.1", MASTER_PORT=self.env["PROMOE_MASTER_PORT"],
                    PROMOE_GPU_IDS_OVERRIDE="0,1,2,3", PROMOE_RESUME="1")
        if gate_stop:
            opts["CFG1_300K_FID_GATE_LIMIT"] = "14.29"
        else:
            self.evaluated(500000)
        follower = self.start(NODE_RANK="1", **opts)
        leader = self.start(NODE_RANK="0", **opts)
        out = self.finish(leader, success=False)
        peer_out = self.finish(follower, success=failed_rank == 0)
        self.assertEqual(leader.returncode, 1, out)
        self.assertIn("Compute processes still present after SIGKILL", out if failed_rank == 0 else peer_out)
        self.assertEqual(self.calls(0), [])
        lock = next((self.root / RT / ".experiment_locks").glob("*.lock"))
        self.assertEqual(current_lease(lock)[1]["state"], "active")
        with self.assertRaises(Busy):
            with Lease(lock, "127.0.0.1", self.fail):
                self.fail("unconfirmed cleanup must not allow immediate takeover")

    def test_normal_pipeline_local_cleanup_failure_preserves_active_lease(self):
        self._finish_with_residual(0)

    def test_normal_pipeline_peer_cleanup_failure_preserves_active_lease(self):
        self._finish_with_residual(1)

    def test_gate_stop_peer_cleanup_failure_preserves_active_lease(self):
        self._finish_with_residual(1, gate_stop=True)

    def test_auto_restart_re_elects_after_both_follow_dead_leader(self):
        # Keep the first leader's fresh waiting record. Only its process dies.
        original = self.start("--auto")
        self.wait_until(lambda: list((self.root/RT).rglob("rendezvous.*.json")))
        record_path = next((self.root/RT).rglob("rendezvous.*.json"))
        self.assertEqual(json.loads(record_path.read_text())["state"], "waiting")
        original.kill()
        original.communicate(timeout=5)
        lease = record_path.with_name("discovery.lease.0")
        self.assertLess(time.time()-lease.stat().st_mtime, 60)
        # A test-only observer records actual TCP failures on both restart clients.
        entry = self.root / RT / "two_node.py"
        entry.write_text(entry.read_text().replace("raise SystemExit", """
import socket, os, pathlib
connect = socket.create_connection
def observed(*args, **kwargs):
    try:
        return connect(*args, **kwargs)
    except OSError:
        pathlib.Path(f"miss-{os.getpid()}").touch()
        raise
socket.create_connection = observed
raise SystemExit"""))
        self.checkpoint(500000)
        self.evaluated(300000)
        self.evaluated(500000)
        procs = [self.start("--auto", PROMOE_RESUME="1",
                            PROMOE_GPU_CLAIM_DIR=str(self.root/f"claims{i}")) for i in range(2)]
        self.wait_until(lambda: all((self.root/f"miss-{proc.pid}").exists() for proc in procs))
        os.utime(lease, (0, 0))  # advance just the stale lease past its 60s TTL
        for proc in procs:
            self.finish(proc)
        # A crashed leader cannot clean up its token. It must be ignored by the new pair.
        self.assert_released(orphaned_records=(record_path,))

    def wait_started(self, procs):
        deadline = time.monotonic()+12
        while not all((self.root/f"waiting{rank}").exists() for rank in (0, 1)):
            for proc in procs:
                if proc.poll() is not None:
                    self.fail(self.finish(proc))
            if time.monotonic() > deadline:
                self.fail("launchers did not start")
            time.sleep(.05)

    def test_peer_early_exit_and_claim_failure(self):
        for key in ("FAIL_SSH", "FAIL_CLAIM"):
            start = time.monotonic()
            self.finish(self.start("--peer", "worker-1", **{key:"1"}), success=False)
            self.assertLess(time.monotonic()-start, 10)
            self.assert_released()
            self.assertFalse(self.output.exists())

    def test_async_failure_stops_blocked_launcher(self):
        start = time.monotonic()
        self.finish(self.start("--peer", "worker-1", BLOCK="fail"), success=False)
        self.assertLess(time.monotonic()-start, 15)
        self.assertEqual(len(self.calls(0)), 1)
        self.assert_released()
        for rank in (0, 1):
            self.assertFalse(Path(f"/proc/{self.calls(rank)[0]['pid']}").exists())

    def _abort_with_slow_follower(self, *, auto=False, fault=None):
        if fault == "disconnect":
            # Drop the actual TCP connection instead of sending the stop result.
            entry = self.root / RT / "two_node.py"
            entry.write_text(entry.read_text().replace("raise SystemExit", """
import socket
send = controller.Channel.send
def disconnect(self, kind, payload=None):
    if kind == "CLEANUP_DONE":
        self.sock.shutdown(socket.SHUT_RDWR)
        raise ConnectionResetError("test disconnect")
    send(self, kind, payload)
controller.Channel.send = disconnect
raise SystemExit"""))
        elif fault in ("local", "remote"):
            entry = self.root / RT / "two_node.py"
            failed_rank = 0 if fault == "local" else 1
            entry.write_text(entry.read_text().replace("raise SystemExit", f"""
cleanup = controller.Supervisor._cleanup_compute
def failed_cleanup(self):
    result = cleanup(self)
    return False if self.rank == {failed_rank} else result
controller.Supervisor._cleanup_compute = failed_cleanup
raise SystemExit"""))
        opts = dict(BLOCK="slow-peer", PROMOE_GPU_IDS_OVERRIDE="0,1,2,3",
                    PROMOE_PEER_STOP_TIMEOUT="0.05" if fault == "timeout" else "10")
        if auto:
            procs = [self.start("--auto", **opts) for _ in range(2)]
        else:
            opts.update(PROMOE_NNODES="2", MASTER_ADDR="127.0.0.1", MASTER_PORT=self.env["PROMOE_MASTER_PORT"])
            procs = [self.start(NODE_RANK=str(i), **opts) for i in (1, 0)]
        self.wait_started(procs)
        lock = next((self.root / RT / ".experiment_locks").glob("*.lock"))
        generation, original, _ = current_lease(lock)
        leader = next(proc for proc in procs if proc.pid == original["pid"])
        leader.terminate()
        for proc in procs:
            self.finish(proc, success=False)
        # The follower waits before its final simulated write. Releasing on
        # local cleanup alone would expose "released" here.
        self.assertEqual((self.root / "state-at-last-write").read_text(), "active")
        self.assertEqual(current_lease(lock)[1]["token"], original["token"])
        for rank in (0, 1):
            self.assertFalse(Path(f"/proc/{self.calls(rank)[0]['pid']}").exists())
        if fault:
            self.assertEqual(current_lease(lock)[1]["state"], "active")
            with self.assertRaises(Busy):
                with Lease(lock, "127.0.0.1", self.fail):
                    self.fail("immediate reuse after unconfirmed cleanup")
            os.utime(lock.with_suffix(f".lease.{generation}"), (0, 0))
            with Lease(lock, "127.0.0.1", self.fail) as successor:
                self.assertEqual(successor.generation, generation + 1)
        self.assert_released()

    def test_manual_abort_holds_lease_until_peer_stops(self):
        self._abort_with_slow_follower()

    def test_auto_abort_holds_lease_until_peer_stops(self):
        self._abort_with_slow_follower(auto=True)

    def test_auto_disconnect_keeps_lease_unreleased(self):
        self._abort_with_slow_follower(auto=True, fault="disconnect")

    def test_manual_peer_stop_timeout_keeps_lease_unreleased(self):
        self._abort_with_slow_follower(fault="timeout")

    def test_manual_peer_cleanup_failure_keeps_lease_unreleased(self):
        self._abort_with_slow_follower(fault="remote")

    def test_manual_local_cleanup_failure_keeps_lease_unreleased(self):
        self._abort_with_slow_follower(fault="local")

    def _assert_task_stops_before_release(self, target, sig, expected_code):
        proc = self.start(BLOCK="guard", PROMOE_GPU_IDS_OVERRIDE="0,1,2,3,4,5,6,7")
        self.wait_until(lambda: (self.root / "waiting0").exists())
        task = self.calls(0)[0]
        lock = next((self.root / RT / ".experiment_locks").glob("*.lock"))
        guard = current_lease(lock)[1]["pid"]
        self.assertEqual(os.getsid(guard), guard)
        self.assertNotEqual(os.getpgid(guard), proc.pid)
        self.assertEqual(task["pgid"], task["pid"])
        try:
            if target == "group":
                os.killpg(proc.pid, sig)
            else:
                os.kill(guard if target == "lease" else proc.pid, sig)
            out, _ = proc.communicate(timeout=8)
            self.assertEqual(proc.returncode, expected_code, out)
            self.assertNotIn("KeyboardInterrupt", out)
            self.assertEqual((self.root / "state-at-last-write").read_text(), "active")
            self.assertEqual(current_lease(lock)[1]["state"], "released")
            self.assertEqual([row["kind"] for row in self.calls(0)], ["train.py"])
            with self.assertRaises(ProcessLookupError):
                os.killpg(task["pgid"], 0)
            self.assert_released()
        finally:
            # A dead parent cannot clean up a surviving stub on test failure.
            if Path(f"/proc/{task['pid']}").exists():
                try:
                    os.killpg(task["pgid"], signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def test_single_host_lease_sigterm_stops_training_and_releases_lease(self):
        self._assert_task_stops_before_release("lease", signal.SIGTERM, 143)

    def test_single_host_parent_sigkill_keeps_lease_until_task_exits(self):
        self._assert_task_stops_before_release("parent", signal.SIGKILL, -signal.SIGKILL)

    def test_single_host_foreground_group_sigint(self):
        self._assert_task_stops_before_release("group", signal.SIGINT, 130)

    def test_single_host_foreground_group_sigterm(self):
        self._assert_task_stops_before_release("group", signal.SIGTERM, 143)

    def test_single_host_sigkill_of_lease_stops_task_group_and_prevents_sampling(self):
        proc = self.start(BLOCK="yes", PROMOE_GPU_IDS_OVERRIDE="0,1,2,3,4,5,6,7")
        self.wait_until(lambda: (self.root / "waiting0").exists())
        active = self.calls(0)[0]["pid"]
        self.assertEqual(os.getpgid(active), active)
        lock = next((self.root / RT / ".experiment_locks").glob("*.lock"))
        generation, owner, _ = current_lease(lock)
        start = time.monotonic()
        os.kill(owner["pid"], signal.SIGKILL)  # No opportunity to notify Bash.
        out, _ = proc.communicate(timeout=5)
        self.assertLess(time.monotonic() - start, 2)
        self.assertNotEqual(proc.returncode, 0, out)
        with self.assertRaises(ProcessLookupError):
            os.killpg(active, 0)
        self.assertEqual([row["kind"] for row in self.calls(0)], ["train.py"])
        # SIGKILL leaves the old generation active until expiry.
        self.assertEqual(current_lease(lock)[1]["state"], "active")
        os.utime(lock.with_suffix(f".lease.{generation}"), (0, 0))
        with Lease(lock, "127.0.0.1", self.fail) as successor:
            self.assertEqual(successor.generation, generation + 1)
        self.assert_released()

    def test_single_host_replaced_lease_stops_sample_and_preserves_successor(self):
        self.checkpoint(300000)
        proc = self.start(PROMOE_RESUME="1", BLOCK_SAMPLE="yes", PROMOE_GPU_IDS_OVERRIDE="0,1,2,3,4,5,6,7")
        self.wait_until(lambda: (self.root / "waiting0").exists())
        lease = next((self.root / RT / ".experiment_locks").glob("*.lease.*"))
        successor = lease.with_suffix(".new")
        successor.write_text('{"token":"new-owner"}')
        successor.replace(lease)
        out, _ = proc.communicate(timeout=12)
        self.assertEqual(proc.returncode, 143, out)
        self.assertIn("NAS lease replaced", out)
        self.assertEqual(json.loads(lease.read_text())["token"], "new-owner")
        self.assertEqual([row["kind"] for row in self.calls(0)], ["sample.py"])
        self.assertFalse(Path(f"/proc/{self.calls(0)[0]['pid']}").exists())

    def test_manual_start_and_different_explicit_run_ids(self):
        opts = dict(PROMOE_NNODES="2", MASTER_ADDR="127.0.0.1", MASTER_PORT=self.env["PROMOE_MASTER_PORT"])
        procs = [self.start(**opts, NODE_RANK=str(i), PROMOE_RUN_ID=str(i)*32) for i in (1, 0)]
        for proc in procs:
            self.finish(proc, success=False)
        self.assertFalse(self.output.exists())
        self.assert_released()

    def test_busy_retry_with_same_manual_session_leaves_original_workers_alive(self):
        opts = dict(PROMOE_NNODES="2", MASTER_ADDR="127.0.0.1", PROMOE_SESSION_ID=uuid.uuid4().hex,
                    PROMOE_GPU_IDS_OVERRIDE="0,1,2,3")

        def pair(port):
            return [self.start(**opts, MASTER_PORT=str(port), NODE_RANK=str(rank), BLOCK="yes")
                    for rank in (0, 1)]

        original = pair(self.env["PROMOE_MASTER_PORT"])
        self.wait_started(original)
        workers = [self.calls(rank)[0] for rank in (0, 1)]
        retry = pair(free_pair())
        self.assertIn("Already locked", self.finish(retry[0], success=False))
        self.finish(retry[1], success=False)
        for worker in workers:
            self.assertIn(worker["pid"], nas_lease._live_pgid_pids(worker["pgid"]))
        original[0].terminate()
        for proc in original:
            self.finish(proc, success=False)
        self.assert_released()

    def test_single_and_dual_exclusion_and_simultaneous_signals(self):
        procs = [self.start("--auto", PROMOE_GPU_CLAIM_DIR=str(self.root/f"claims{i}"), BLOCK="yes")
                 for i in range(2)]
        self.wait_started(procs)
        out = self.finish(self.start(PROMOE_GPU_IDS_OVERRIDE="0,1,2,3,4,5,6,7"), success=False)
        self.assertIn("locked", out)
        self.finish(self.start("--auto"), success=False)
        for proc, sig in zip(procs, (signal.SIGINT, signal.SIGTERM)):
            os.killpg(proc.pid, sig)
        for proc in procs:
            self.finish(proc, success=False)
        self.assert_released()
        for rank in (0, 1):
            self.assertFalse(Path(f"/proc/{self.calls(rank)[0]['pid']}").exists())

    def test_evaluator_failure_propagates(self):
        self.checkpoint(300000)
        self.finish(self.start("--peer", "worker-1", PROMOE_RESUME="1", FAIL_EVAL="1"), success=False)
        self.assert_released()
        self.assertEqual([r["kind"] for r in self.calls(1)], ["sample.py"])
        self.assertFalse((self.output/"checkpoints/ckpt_step_500000.pth").exists())
