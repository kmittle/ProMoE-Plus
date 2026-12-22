"""Run the real XL Bash/lease/TCP chain with local CPU-only stand-ins."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

import yaml

from scripts._run_times import nas_lease


ROOT = Path(__file__).resolve().parents[1]
RT = Path("scripts/_run_times")
XL = next((ROOT / RT / "2026_12_16").glob("XL_clean_route*_s1_null.sh"))
STEM = XL.stem
SEM = f"scripts/corr_router/run_{STEM}_train_sample_eval.sh"
CONFIG = f"configs/004_ProMoE_{STEM}.yaml"
HELPER = "scripts/corr_router/_L_corr_router_train_sample_eval.sh"


def free_pair():
    for _ in range(100):
        with socket.socket() as first, socket.socket() as second:
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            try:
                if port < 65535:
                    second.bind(("127.0.0.1", port + 1))
                    return port
            except OSError:
                pass
    raise RuntimeError("No free port pair")


STUB = r'''
import json, os, sys, time
from pathlib import Path
import yaml

env = os.environ
args = sys.argv[1:]
rank = int(env.get("NODE_RANK", 0))
if "--nnodes=2" in args:
    assert env["PROMOE_LAUNCHER"] == "torchrun"
    assert env["PROMOE_NNODES"] == "2"
    assert env["PROMOE_TWO_NODE_MODE"] == "1"
    assert Path(env["PROMOE_WRAPPER_PATH"]).is_absolute()
    assert Path(env["PROMOE_WRAPPER_PATH"]).is_file()
    assert env["PROMOE_COMPUTE_SESSION_ID"] and env["PROMOE_COMPUTE_SESSION_ID"] != env["PROMOE_SESSION_ID"]
    assert not any(key in env for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    assert args[:7] == ["--nnodes=2", "--nproc-per-node=4", f"--node-rank={rank}",
                        "--master-addr=127.0.0.1", "--master-port="+env["MASTER_PORT"],
                        "--rdzv-backend=static", "--max-restarts=0"]
    kind, args = args[7], args[8:]
else:
    kind = Path(sys.argv[0]).name
    if kind != "run_eval.py":
        assert env["PROMOE_LAUNCHER"] == "spawn"
        assert not any(k in env for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "NODE_RANK"))

def record(**values):
    with (Path(env["REPO_ROOT"]) / f"calls{rank}").open("a") as log:
        print(json.dumps(dict(kind=kind, gpu=env["CUDA_VISIBLE_DEVICES"], pid=os.getpid(),
                              pgid=os.getpgrp(), **values)), file=log)

def wait_for_controller_death():
    import signal
    root = Path(env["REPO_ROOT"])
    def last_write(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(.35)
        claims = {p.name: p.read_text().strip() for p in Path(env["PROMOE_GPU_CLAIM_DIR"]).glob("[0-9]*")}
        (root / "claims-at-last-write").write_text(json.dumps(claims))
        sys.exit(0)
    signal.signal(signal.SIGTERM, last_write)
    (root / "watchdog-ready").touch()
    time.sleep(20)
    sys.exit(2)

if kind == "run_eval.py":
    assert rank == 0 and args[1:] == ["--count", "2"]
    record(path=args[0])
    if env.get("KILL_DURING") == kind:
        wait_for_controller_death()
    if env.get("FAIL_EVAL"):
        sys.exit(13)
    fid = env.get("FID", "16.0") if "_cfg1.0_" in args[0] else "99.0"
    Path(args[0]+"_eval_openai.txt").write_text(f"FID: {fid}\nInception Score: 80.0\n")
    sys.exit(0)

assert args[0] == "--config"
cfg = Path(args[1])
assert cfg.name == Path(env["CONFIG"]).name
payload = yaml.safe_load(cfg.read_text())
base = Path("outputs") / payload["model_name"] / cfg.stem
if kind == "train.py":
    assert payload["gpu_ids"] == list(range(8))
    assert payload["resume_checkpoint"]
    step = payload["num_steps"]-1
    record(step=step, path=str(cfg), resume=payload.get("resume_checkpoint_step"))
    if rank == 0 and env.get("KILL_DURING") == kind:
        wait_for_controller_death()
    if env.get("BLOCK"):
        if env["BLOCK"] == "guard" or (env["BLOCK"] == "slow-peer" and rank == 1):
            import signal
            def finish_writing(*_):
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                # Keep this writer alive past a premature release by the guard.
                time.sleep(.75 if env["BLOCK"] == "slow-peer" else .45)
                lease = next(Path("scripts/_run_times/.experiment_locks").glob("*.lease.*"))
                Path("state-at-last-write").write_text(json.loads(lease.read_text())["state"])
                sys.exit(143)
            signal.signal(signal.SIGTERM, finish_writing)
        Path(f"waiting{rank}").touch()
        if rank == 1 and env["BLOCK"] == "fail":
            for _ in range(100):
                if Path("waiting0").exists():
                    break
                time.sleep(.02)
            sys.exit(7)
        time.sleep(60)
    if rank == 0:
        folder = base / "checkpoints"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"ckpt_step_{step}.pth").write_text("stub")
else:
    assert kind == "sample.py" and args[1] == env["CONFIG"]
    assert args[2] == "--step_list_for_sample"
    step = int(args[3])
    assert (base / f"checkpoints/ckpt_step_{step}.pth").is_file()
    record(step=step)
    if env.get("BLOCK_SAMPLE"):
        Path(f"waiting{rank}").touch()
        time.sleep(60)
    for scale in (1.0, 1.5):
        folder = base / f"sample/step{step}/img256_cfg{scale}_seed0_FID0K_bs128_ema_corr_ref_cfg/images"
        folder.mkdir(parents=True, exist_ok=True)
        for i in ([rank] if env["PROMOE_NNODES"] == "2" else [0, 1]):
            (folder / f"img{i:06d}_class1.png").touch()
'''


class PipelineFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="xl fixture ", dir=ROOT / "test")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.wrapper = XL.relative_to(ROOT)
        for name in (HELPER, SEM, CONFIG, self.wrapper, "scripts/_eval_metric_helpers.sh",
                     "scripts/_resume_checkpoint_step.py", "evaluation/png_batches.py",
                     *(RT / n for n in ("new_run.sh", "claim_gpus.sh", "two_node_control.py",
                                        "two_node.py", "nas_lease.py"))):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, path)
        # Only address selection is patched for loopback tests.
        (self.root / RT / "two_node.py").rename(self.root / RT / "controller.py")
        self.write(RT / "two_node.py", 'import controller\ncontroller.master_address=lambda *a:"127.0.0.1"\n'
                   'raise SystemExit(controller.main())\n')
        cfg = yaml.safe_load((self.root/CONFIG).read_text())
        cfg["num_fid_samples"] = 2
        (self.root/CONFIG).write_text(yaml.safe_dump(cfg))
        self.output = self.root / "outputs" / cfg["model_name"] / Path(CONFIG).stem
        self.write("scripts/_python_env.sh", f'PROMOE_TRAIN_PYTHON="{sys.executable}"\n'
                   f'PROMOE_EVAL_PYTHON="{sys.executable}"\nexport CONFIG REPO_ROOT\n')
        self.write("torch/__init__.py", "")
        self.write("torch/distributed/__init__.py", "")
        for path in ("torch/distributed/run.py", "evaluation/run_eval.py", "train.py", "sample.py"):
            self.write(path, STUB)
        self.write("bin/ssh", r'''#!/bin/bash
[[ -z "$FAIL_SSH" ]] || exit 8
export PROMOE_GPU_CLAIM_DIR="$REPO_ROOT/claims1"
unset PROMOE_GPU_IDS_OVERRIDE PROMOE_CLAIMED_GPUS PROMOE_RESUME PROMOE_RUN_ID
exec bash -c "$%LAST%"
'''.replace("$%LAST%", "$"+"{!#}"))
        self.write("bin/nvidia-smi", r'''#!/bin/bash
if [[ "$NODE_RANK" == 1 ]]; then
    [[ -z "$FAIL_CLAIM" ]] || exit 1
    for n in 1 3 5 7; do echo "$n, 0"; done
else
    for n in 2 4 6 8; do echo "$n, 0"; done
fi
''')
        self.env = dict(PATH=f"{self.root}/bin:/usr/bin:/bin", REPO_ROOT=str(self.root),
                        PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                        MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TMPDIR=str(self.root),
                        PROMOE_GPU_CLAIM_DIR=str(self.root/"claims0"), GIT_OPTIONAL_LOCKS="0",
                        GIT_CEILING_DIRECTORIES=str(self.root.parent), PROMOE_MASTER_PORT=str(free_pair()),
                        RANK="3", WORLD_SIZE="4", LOCAL_RANK="0", GROUP_RANK="3",
                        NODE_RANK="3", MASTER_PORT="23456", MASTER_ADDR="dlc",
                        PROMOE_TWO_NODE_CONNECT_TIMEOUT="15")

    def write(self, rel, data):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)
        path.chmod(0o755)

    def start(self, *args, **env):
        proc = subprocess.Popen(["bash", self.root / self.wrapper, *args], cwd=self.root.parent,
                                env={**self.env, **env}, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, start_new_session=True)
        def cleanup():
            if proc.poll() is None:
                proc.terminate()
                proc.communicate(timeout=12)
        self.addCleanup(cleanup)
        return proc

    def finish(self, proc, *, success=True):
        out, _ = proc.communicate(timeout=35)
        logs = "\n".join(f.read_text()[-1400:] for f in (self.root/"logs").glob("*.log"))
        self.assertEqual(proc.returncode == 0, success, out + logs)
        return out

    def assert_released(self, *, orphaned_records=()):
        for glob in ("claims*/[0-9]*", "logs/.xl-*"):
            self.assertFalse(list(self.root.glob(glob)), glob)
        self.assertEqual(set((self.root/RT).rglob("rendezvous.*.json")), set(orphaned_records))
        for metadata in (self.root/RT).rglob("*.lease.*"):
            self.assertEqual(json.loads(metadata.read_text())["state"], "released", str(metadata))

    def calls(self, rank):
        path = self.root / f"calls{rank}"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def checkpoint(self, step):
        path = self.output / "checkpoints" / f"ckpt_step_{step}.pth"
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text("stub")

    def evaluated(self, step, fid=16):
        for scale in (1.0, 1.5):
            directory = self.output / f"sample/step{step}/img256_cfg{scale}_seed0_FID0K_bs128_ema_corr_ref_cfg"
            directory.mkdir(exist_ok=True, parents=True)
            (directory / "images_eval_openai.txt").write_text(f"FID: {fid}\nInception Score: 80\n")

    def generate(self, *options, script=SEM):
        return subprocess.run(["bash", RT/"new_run.sh", "--date", "2026_12_25", "--script", script,
                               "--nodes", "2", *options], cwd=self.root, env=self.env, capture_output=True, text=True)


class PipelineTests(PipelineFixture):
    def test_live_group_with_newline_and_closing_parenthesis_in_comm(self):
        program = r'''
import ctypes, os, time
assert ctypes.CDLL(None).prctl(15, b"writer)\npart", 0, 0, 0) == 0
print(os.getpid(), flush=True)
time.sleep(10)
'''
        proc = subprocess.Popen([sys.executable, "-B", "-c", program], env=self.env,
                                start_new_session=True, stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(proc.stdout.readline().strip(), str(proc.pid))
            self.assertIn(b"(writer)\npart)", Path(f"/proc/{proc.pid}/stat").read_bytes())
            helper = (self.root / HELPER).read_text()
            funcs = helper[helper.index("pgid_has_live_procs()"):helper.index("report_task()")]
            result = subprocess.run(["bash", "-euo", "pipefail", "-c",
                                     funcs + '\npgid_has_live_procs "$1"', "test", str(proc.pid)],
                                    cwd=self.root, env=self.env, timeout=3, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        finally:
            proc.kill()
            proc.communicate(timeout=3)

    def test_wait_group_normalizes_uptime_and_does_not_mix_clocks(self):
        helper = (self.root / HELPER).read_text()
        wait = helper[helper.index("wait_task_group()"):helper.index("report_task()")]
        # Keep the group alive for exactly two checks, changing the clock in between.
        script = wait.replace("/proc/uptime", "test-uptime") + r'''
printf '%s\n' "$1" > test-uptime
next=$2
calls=0
pgid_has_live_procs() {
    printf '%s\n' "$next" > test-uptime
    calls=$((calls + 1))
    (( calls < 3 ))
}
sleep() { :; }
wait_task_group 111 3
'''
        for first, second, expected in [("19", "22", 1), ("19.9", "22.81", 0),
                                        ("19.9001", "22.909", 1), ("19.80", "22.7", 0),
                                        ("broken", "500000.50", 0), ("500000.50", "broken", 0)]:
            with self.subTest(first=first, second=second):
                result = subprocess.run(["bash", "-euo", "pipefail", "-c", script, "test", first, second],
                                        cwd=self.root, env=self.env, timeout=3, capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stderr)
                self.assertEqual(result.stderr, "")

    def test_cleanup_failure_overrides_successful_pipeline_exit(self):
        self.checkpoint(500000)
        self.evaluated(300000)
        self.evaluated(500000)
        self.write("bin/rm", "#!/bin/bash\nexit 19\n")
        proc = self.start(PROMOE_RESUME="1", PROMOE_GPU_IDS_OVERRIDE="0,1,2,3,4,5,6,7")
        out = self.finish(proc, success=False)
        self.assertIn("All done.", out)
        self.assertEqual(proc.returncode, 1)
        self.assert_released()

    def test_fast_lease_exit_before_coproc_variables_are_read(self):
        self.write(RT / "nas_lease.py", 'raise SystemExit("Busy")\n')
        # Force Bash to reap the failed coprocess before the next statement.
        helper = self.root / HELPER
        source = helper.read_text()
        line = next(row for row in source.splitlines() if row.strip().startswith("coproc LEASE "))
        helper.write_text(source.replace(line, line + '\n    wait "$!" || true'))
        proc = self.start(PROMOE_GPU_IDS_OVERRIDE="0,1,2,3,4,5,6,7")
        out = self.finish(proc, success=False)
        self.assertIn("Busy", out)
        self.assertNotIn("unbound variable", out)
        self.assertEqual(proc.returncode, 1)
        self.assertFalse(self.output.exists())
        self.assert_released()

    def test_zombie_only_group_is_finished_for_both_shell_and_guard(self):
        proc = subprocess.Popen([sys.executable, "-B", "-c", "pass"], start_new_session=True, env=self.env)
        try:
            # Observe the exit without reaping it until both implementations run.
            os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
            os.killpg(proc.pid, 0)
            self.assertEqual(nas_lease._live_pgid_pids(proc.pid), [])
            self.assertTrue(nas_lease._stop_task_group(proc.pid))
            helper = (self.root / HELPER).read_text()
            funcs = helper[helper.index("pgid_has_live_procs()"):helper.index("report_task()")]
            result = subprocess.run(["bash", "-c", funcs + '\npgid_has_live_procs "$1"', "test", str(proc.pid)],
                                    cwd=self.root, env=self.env, timeout=3, capture_output=True)
            self.assertEqual(result.returncode, 1, result.stderr)
        finally:
            proc.wait(timeout=3)

    def _run_with_trailing_process(self, delay, *, success):
        self.checkpoint(300000)
        self.evaluated(300000)
        # Model the real spawn tracker and a deterministic same-group helper
        # that outlives its parent. Only the isolated CPU stub is executed.
        self.write("train.py", STUB + r'''
import subprocess
from multiprocessing import resource_tracker
resource_tracker.ensure_running()
child = subprocess.Popen([sys.executable, "-B", "-c",
    "import time, sys, pathlib; time.sleep(float(sys.argv[1])); pathlib.Path('drained').touch()",
    env["TRAIL_SECONDS"]])
Path("trailer.pid").write_text(str(child.pid))
''')
        proc = self.start(PROMOE_GPU_IDS_OVERRIDE="0,1,2,3,4,5,6,7", PROMOE_RESUME="1",
                          TRAIL_SECONDS=str(delay))
        self.finish(proc, success=success)
        self.assert_released()
        self.assertEqual((self.root / "drained").exists(), success)
        group = self.calls(0)[0]["pgid"]
        self.assertNotIn(int((self.root / "trailer.pid").read_text()), nas_lease._live_pgid_pids(group))

    def test_single_host_allows_short_tracker_and_worker_drain(self):
        self._run_with_trailing_process(.6, success=True)
        self.assertEqual([row["kind"] for row in self.calls(0)],
                         ["train.py", "sample.py", "run_eval.py", "run_eval.py"])

    def test_single_host_stops_long_lived_worker_before_sampling(self):
        self._run_with_trailing_process(30, success=False)
        self.assertEqual([row["kind"] for row in self.calls(0)], ["train.py"])
        log = (self.root / "logs" / f"log_{STEM}_train_sample_eval.log").read_text()
        self.assertIn("task exited with workers still alive", log)

    def test_generated_peer_real_chain_and_temp_lifetime(self):
        for opts in (("--gpus", "4"), ("--gpus", "8", "--dry-run"), ("--gpus", "8")):
            orig = (self.root/CONFIG).read_bytes()
            result = self.generate(*opts)
            self.assertEqual(result.returncode, 2 if opts[1] == "4" else 0, result.stderr)
            if opts != ("--gpus", "8"):
                self.assertEqual((self.root/CONFIG).read_bytes(), orig)
        self.wrapper = RT / "2026_12_25" / XL.name
        missing_mode = self.start(NODE_RANK="0")
        self.finish(missing_mode, success=False)
        self.assertEqual(missing_mode.returncode, 2)
        self.finish(self.start("--peer", "worker-1", PROMOE_RUN_ID="a"*32))
        for rank, gpu in [(0,"2,4,6,8"), (1,"1,3,5,7")]:
            events = self.calls(rank)
            self.assertEqual([r.get("step") for r in events if "step" in r], [300000]*2 + [500000]*2)
            self.assertEqual([r["resume"] for r in events if r["kind"] == "train.py"], [None, 300000])
            for row in events:
                self.assertEqual(row["gpu"], gpu if row["kind"] != "run_eval.py" else "2")
                if row["kind"] == "train.py":
                    self.assertFalse(Path(row["path"]).exists())
            self.assertEqual(sum(r["kind"]=="run_eval.py" for r in events), 0 if rank else 4)
        self.assertEqual(len(list((self.root/"logs").glob("*.node1.log"))), 1)
        self.assert_released()

    def test_reject_unrelated_semantic(self):
        self.write("scripts/wrong.sh", f'CONFIG="{CONFIG}"\n')
        self.assertNotEqual(self.generate("--gpus","8",script="scripts/wrong.sh").returncode, 0)

    def test_metadata_never_recurses(self):
        env = dict(self.env, CONFIG=CONFIG, LOG=str(self.root/"logs/test.log"), PROMOE_NNODES="2",
                   PROMOE_TWO_NODE_MODE="1", _PROMOE_PIPELINE_ACTION="metadata")
        result = subprocess.run(["bash", "-euo", "pipefail", HELPER], cwd=self.root, env=env,
                                text=True, capture_output=True, timeout=5, check=True)
        self.assertEqual(json.loads(result.stdout)["yaml_gpu_count"], "8")
        self.assertFalse((self.root/"logs").exists())

    def test_single_and_auto_resume(self):
        manual = "0,1,2,3,4,5,6,7"
        self.finish(self.start(PROMOE_GPU_IDS_OVERRIDE=manual))
        self.assertEqual(self.calls(0)[0]["gpu"], manual)
        self.assert_released()
        self.assertEqual(len(self.calls(0)), 8)
        procs = [self.start("--auto", PROMOE_RESUME="1",
                            PROMOE_GPU_CLAIM_DIR=str(self.root/f"claims{i}")) for i in range(2)]
        for proc in procs:
            self.finish(proc)
        self.assertEqual(len(self.calls(0)), 8)
        self.assert_released()

    def test_single_host_evaluator_ignores_inherited_controller_gpu(self):
        # Exercise the same helper as a four-card L launch with a saved checkpoint.
        self.wrapper = SEM
        config = self.root / CONFIG
        cfg = yaml.safe_load(config.read_text())
        cfg.update(gpu_ids=[0, 1, 2, 3], num_steps=300001, step_list_for_sample=[300000])
        config.write_text(yaml.safe_dump(cfg))
        self.checkpoint(300000)
        self.finish(self.start(PROMOE_RESUME="1", PROMOE_GPU_IDS_OVERRIDE="4,5,6,7", PROMOE_EVAL_GPU="0"))
        self.assertEqual([(row["kind"], row["gpu"]) for row in self.calls(0)],
                         [("sample.py", "4,5,6,7"), ("run_eval.py", "4"), ("run_eval.py", "4")])

    def test_normal_single_host_cleanup_explicitly_releases_lease(self):
        self.write(RT / "nas_lease.py", """
import sys
from pathlib import Path
print("READY", flush=True)
Path("lease-message").write_text(sys.stdin.read())
""")
        self.checkpoint(300000)
        self.evaluated(300000)
        self.finish(self.start(PROMOE_RESUME="1", PROMOE_GPU_IDS_OVERRIDE="0,1,2,3,4,5,6,7"))
        tasks = self.calls(0)
        self.assertEqual([row["kind"] for row in tasks], ["train.py", "sample.py", "run_eval.py", "run_eval.py"])
        messages = "".join(f"TASK {row['pgid']}\nTASK 0\n" for row in tasks)
        self.assertEqual((self.root / "lease-message").read_text(), messages + "RELEASE\n")
        self.assert_released()

    def test_early_lease_failure_keeps_original_pipeline_status(self):
        # Keep stdin open without reading it. The shell must send TERM even
        # when the startup message is invalid, and tolerate a nonzero wait.
        self.write(RT / "nas_lease.py", """
import signal, sys
from pathlib import Path
def stopped(*args):
    Path("lease-stopped").touch()
    sys.exit(19)
signal.signal(signal.SIGTERM, stopped)
print("NOT_READY", flush=True)
signal.pause()
""")
        proc = self.start(PROMOE_GPU_IDS_OVERRIDE="0,1,2,3,4,5,6,7")
        proc.communicate(timeout=5)
        self.assertEqual(proc.returncode, 1)
        self.assertTrue((self.root / "lease-stopped").exists())
        self.assertFalse(self.output.exists())

    def test_release_failure_only_overrides_successful_pipeline_status(self):
        self.write(RT / "nas_lease.py", """
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.strip() == "RELEASE":
        print("release failed", flush=True, file=sys.stderr)
        sys.exit(19)
""")
        self.write("train.py", "raise SystemExit(7)\n")
        for resume, expected in (("0", 7), ("1", 19)):
            with self.subTest(resume=resume):
                if resume == "1":
                    self.checkpoint(500000)
                    self.evaluated(300000)
                    self.evaluated(500000)
                proc = self.start(PROMOE_RESUME=resume, PROMOE_GPU_IDS_OVERRIDE="0,1,2,3,4,5,6,7")
                out = self.finish(proc, success=False)
                self.assertIn("release failed", out)
                self.assertIn("All done." if resume == "1" else "exit code 7", out)
                self.assertEqual(proc.returncode, expected, out)

    def test_single_host_does_not_start_task_after_lease_exits(self):
        self.write(RT / "nas_lease.py", 'print("READY", flush=True)\n')
        self.finish(self.start(PROMOE_GPU_IDS_OVERRIDE="0,1,2,3,4,5,6,7"), success=False)
        self.assertEqual(self.calls(0), [])
        self.assert_released()

    def test_pipeline_override_hook_case_and_one_log_line_per_action(self):
        # Relocate the actual helper so a hard-coded callback would fail.
        helper = self.root / HELPER
        alternate = helper.with_name("other pipeline.sh")
        helper.rename(alternate)
        semantic = self.root / SEM
        semantic.write_text(semantic.read_text().replace(helper.name, alternate.name))
        self.checkpoint(300000)
        self.evaluated(300000, 14.28)
        opts = dict(PROMOE_NNODES="2", MASTER_ADDR="127.0.0.1", MASTER_PORT=self.env["PROMOE_MASTER_PORT"],
                    PROMOE_RESUME="1", CFG1_300K_FID_GATE_LIMIT="14.29")
        procs = [self.start(**opts, NODE_RANK=str(i), PROMOE_DDP_COMM_HOOK=hook,
                            PROMOE_GPU_IDS_OVERRIDE=gpus)
                 for i, hook, gpus in [(1, "bf16", "0,2,4,6"), (0, " BF16 ", "1,3,5,7")]]
        for proc in procs:
            self.finish(proc)
        log = (self.root / "logs" / f"log_{STEM}_train_sample_eval.log").read_text()
        self.assertEqual(log.count("300K gate PASS"), 1)
        self.assertEqual(log.count("Resuming phase 500000 from checkpoint step 300000"), 1)
        self.assertEqual(log.count("Evaluating: "), 2)
        self.assertEqual(log.count("Sample+eval step 500000 done"), 1)
        self.assert_released()

    def test_resume_at_each_boundary(self):
        self.checkpoint(250000)
        self.finish(self.start("--peer", "worker-1", PROMOE_RESUME="1"))
        self.assertEqual(self.calls(0)[0]["resume"], 250000)
        for step in (300000, 500000):
            if step == 300000:
                (self.output/"checkpoints/ckpt_step_500000.pth").unlink()
            shutil.rmtree(self.output/f"sample/step{step}")
            before = len(self.calls(0))
            self.finish(self.start("--peer", "worker-1", PROMOE_RESUME="1"))
            self.assertEqual(self.calls(0)[before]["kind"], "sample.py")
            self.assertEqual(self.calls(0)[before]["step"], step)
        self.assert_released()

    def test_gate_stop_recheck_and_continue(self):
        self.checkpoint(400000)
        self.evaluated(300000, 14.29)
        env = dict(PROMOE_RESUME="1", CFG1_300K_FID_GATE_LIMIT="14.29")
        self.finish(self.start("--peer", "worker-1", **env))
        self.assertEqual(self.calls(0), [])
        self.evaluated(300000, 14.28)
        self.finish(self.start("--peer", "worker-1", **env))
        self.assertEqual(self.calls(0)[0]["resume"], 400000)
        before = len(self.calls(0))
        self.evaluated(300000, 18)
        self.finish(self.start("--peer", "worker-1", **env))
        self.assertEqual(len(self.calls(0)), before)
        self.assert_released()
