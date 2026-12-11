"""CPU unit tests for requirements.txt (PyTorch 2.9.1), evaluation/requirements.txt, and scripts/setup_env.sh."""

import ast
import io
import os
import re
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SETUP_SCRIPT = REPO_ROOT / "scripts" / "setup_env.sh"
REQUIREMENTS_TXT = REPO_ROOT / "requirements.txt"
EVAL_REQUIREMENTS_TXT = REPO_ROOT / "evaluation" / "requirements.txt"

_PROMOE_SETUP_ENV_KEYS = (
    "PROMOE_CUDA_FLAVOR",
    "PROMOE_CONDA_ENVS_DIR",
    "PROMOE_TRAIN_ENV_NAME",
    "PROMOE_EVAL_ENV_NAME",
    "PROMOE_PIP_INDEX_URL",
)


def _clean_env(**overrides: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _PROMOE_SETUP_ENV_KEYS}
    env.update(overrides)
    return env


def _parse_requirements(path: Path) -> list[str]:
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        item = raw.split("#", 1)[0].strip()
        if item:
            lines.append(item)
    return lines


class RequirementsAndSetupEnvTests(unittest.TestCase):
    def test_requirements_pins_pytorch_29_and_eval_pillow(self):
        reqs = _parse_requirements(REQUIREMENTS_TXT)
        self.assertIn("torch==2.9.1", reqs)
        self.assertIn("torchvision==0.24.1", reqs)
        self.assertIn("diffusers==0.32.2", reqs)
        self.assertIn("huggingface_hub>=0.27.0,<1.0", reqs)
        self.assertIn("timm==1.0.15", reqs)
        self.assertIn("accelerate==1.5.1", reqs)
        self.assertIn("numpy==1.26.4", reqs)
        self.assertIn("scipy==1.15.3", reqs)
        self.assertIn("scikit-learn==1.6.1", reqs)

        eval_reqs = _parse_requirements(EVAL_REQUIREMENTS_TXT)
        self.assertIn("tensorflow-gpu==2.6.0", eval_reqs)
        self.assertIn("Pillow", eval_reqs)
        self.assertIn("scipy", eval_reqs)

    def test_setup_env_shell_syntax_help_outside_repo_and_unset_home(self):
        self.assertTrue(SETUP_SCRIPT.is_file())
        self.assertTrue(os.access(SETUP_SCRIPT, os.X_OK), "scripts/setup_env.sh should be executable")
        proc = subprocess.run(
            ["bash", "-n", str(SETUP_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

        # Invoking via a relative path from parent directory with CDPATH=. must still print clean help.
        rel_script = os.path.relpath(SETUP_SCRIPT, REPO_ROOT.parent)
        proc_help = subprocess.run(
            ["bash", rel_script, "--help"],
            cwd=REPO_ROOT.parent,
            env=_clean_env(CDPATH="."),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc_help.returncode, 0, msg=proc_help.stderr)
        self.assertIn("Usage:", proc_help.stdout)
        self.assertNotIn("set -euo pipefail", proc_help.stdout)

        # Running with unset HOME and minimal PATH must not crash with unbound HOME under set -u.
        proc_no_home = subprocess.run(
            ["bash", str(SETUP_SCRIPT), "--dry-run"],
            env={"PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc_no_home.returncode, 0, msg=proc_no_home.stderr)
        self.assertNotIn("unbound variable", proc_no_home.stderr)

        # Exported conda shell function (without CONDA_EXE) must not shadow executable conda on PATH.
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_dir = Path(tmpdir) / "bin"
            bin_dir.mkdir()
            fake_conda = bin_dir / "conda"
            fake_conda.write_text(
                f"#!/usr/bin/env bash\nif [[ \"${{1:-}}\" == \"info\" && \"${{2:-}}\" == \"--base\" ]]; then echo \"{tmpdir}/base\"; fi\n",
                encoding="utf-8",
            )
            fake_conda.chmod(0o755)
            proc_fn = subprocess.run(
                ["bash", str(SETUP_SCRIPT), "--dry-run"],
                env={
                    "PATH": f"{bin_dir}:/usr/bin:/bin",
                    "BASH_FUNC_conda%%": "() { echo shadow_func; }",
                },
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc_fn.returncode, 0, msg=proc_fn.stderr)
            self.assertIn(f"conda          = {fake_conda}", proc_fn.stdout)
            deploy_conda_dir = Path("/mnt/data2/yujie/.conda")
            if deploy_conda_dir.is_dir() and os.access(deploy_conda_dir, os.W_OK):
                expected_train_prefix = "/mnt/data2/yujie/.conda/envs/promoe_gemm"
            else:
                expected_train_prefix = f"{tmpdir}/base/envs/promoe_gemm"
            self.assertIn(f"train_prefix   = {expected_train_prefix}", proc_fn.stdout)

    def test_setup_env_dry_run_modes_cuda_flavors_redaction_and_relative_envs_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            envs_dir = tmp / "envs"
            # Verify isolated default cu128 branch (even if caller shell has PROMOE_CUDA_FLAVOR set).
            proc = subprocess.run(
                [
                    "bash",
                    str(SETUP_SCRIPT),
                    "--dry-run",
                    "--envs-dir",
                    "./envs",
                    "--pip-index-url",
                    "https://alice:top_secret_tok@mirror.example/simple",
                    "--with-preprocess",
                ],
                cwd=tmp,
                env=_clean_env(),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            out = proc.stdout
            self.assertNotIn("top_secret_tok", out)
            self.assertNotIn("top_secret_tok", proc.stderr)
            self.assertIn("https://***@mirror.example/simple", out)

            cmd_argvs = [
                shlex.split(line[len("[setup_env] + ") :])
                for line in out.splitlines()
                if line.startswith("[setup_env] + ") and " -IB -c " not in line
            ]
            self.assertIn("Verifying promoe_gemm imports & MoE Grouped GEMM capability...", out)
            self.assertIn("Verifying fid_eval imports...", out)
            self.assertTrue(
                any(
                    argv[1:] == ["create", "-p", f"{envs_dir}/promoe_gemm", "python=3.10", "pip", "-y"]
                    for argv in cmd_argvs
                ),
                msg=f"Relative --envs-dir did not resolve against caller cwd:\n{out}",
            )
            self.assertTrue(
                any(
                    argv[1:]
                    == [
                        "-m",
                        "pip",
                        "install",
                        "-r",
                        str(REQUIREMENTS_TXT),
                        "-i",
                        "https://***@mirror.example/simple",
                    ]
                    for argv in cmd_argvs
                )
            )
            self.assertTrue(any("pyarrow>=16.0.0,<22" in argv for argv in cmd_argvs))
            self.assertTrue(
                any(
                    argv[1:] == ["create", "-p", f"{envs_dir}/fid_eval", "python=3.9", "pip", "-y"]
                    for argv in cmd_argvs
                )
            )
            self.assertTrue(
                any("cudatoolkit=11.2" in argv and "cudnn=8.1.0" in argv for argv in cmd_argvs)
            )
            self.assertTrue(any(str(EVAL_REQUIREMENTS_TXT) in argv for argv in cmd_argvs))

            # cuda=cu126 installs torch/torchvision from pytorch cu126 wheel index and
            # installs only non-torch packages from requirements.txt.
            proc_126 = subprocess.run(
                [
                    "bash",
                    str(SETUP_SCRIPT),
                    "--dry-run",
                    "--train-only",
                    "--cuda",
                    "cu126",
                    "--envs-dir",
                    str(envs_dir),
                ],
                env=_clean_env(),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc_126.returncode, 0, msg=proc_126.stderr)
            self.assertIn("torch==2.9.1+cu126", proc_126.stdout)
            self.assertIn("torchvision==0.24.1+cu126", proc_126.stdout)
            self.assertIn("https://download.pytorch.org/whl/cu126", proc_126.stdout)
            self.assertIn("diffusers==0.32.2", proc_126.stdout)
            self.assertNotIn("Installing evaluation env", proc_126.stdout)

    def test_setup_env_stub_conda_execution_cu126_to_cu128_switch_and_recreate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            log_file = tmp / "invocations.log"
            stub_conda = tmp / "conda"
            stub_conda.write_text(
                f"""#!/usr/bin/env bash
set -euo pipefail
echo "CONDA $*" >> "{log_file}"
if [[ "${{1:-}}" == "info" && "${{2:-}}" == "--base" ]]; then
    echo "{tmp}/conda_base"
    exit 0
fi
if [[ "${{1:-}}" == "env" && "${{2:-}}" == "remove" && "${{3:-}}" == "-p" ]]; then
    rm -rf "$4"
    exit 0
fi
if [[ "${{1:-}}" == "create" && "${{2:-}}" == "-p" ]]; then
    prefix="$3"
    mkdir -p "$prefix/bin"
    cat > "$prefix/bin/python" <<'EOF'
#!/usr/bin/env bash
echo "PYTHON($0) $*" >> "{log_file}"
if [[ "${{1:-}}" == "-IB" && "${{2:-}}" == "-c" && "${{3:-}}" == *"torch.version.cuda"* ]]; then
    if [[ -n "${{STUB_EXISTING_TORCH_INFO:-}}" ]]; then
        echo "${{STUB_EXISTING_TORCH_INFO}}"
    else
        exit 1
    fi
fi
exit 0
EOF
    chmod +x "$prefix/bin/python"
    exit 0
fi
exit 0
""",
                encoding="utf-8",
            )
            stub_conda.chmod(0o755)

            envs_dir = tmp / "custom_envs"
            env = _clean_env(CONDA_EXE=str(stub_conda))
            # 1. First run: creates both promoe_gemm and fid_eval from scratch (invoked from /tmp).
            proc1 = subprocess.run(
                [
                    "bash",
                    str(SETUP_SCRIPT),
                    "--envs-dir",
                    str(envs_dir),
                    "--cuda",
                    "cu128-pytorch",
                    "--skip-verify",
                ],
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc1.returncode, 0, msg=f"STDOUT:\n{proc1.stdout}\nSTDERR:\n{proc1.stderr}")
            self.assertTrue((envs_dir / "promoe_gemm" / "bin" / "python").is_file())
            self.assertTrue((envs_dir / "fid_eval" / "bin" / "python").is_file())

            log_lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertTrue(any("CONDA create -p" in l and "python=3.10" in l for l in log_lines))
            self.assertTrue(any("torch==2.9.1+cu128" in l and "whl/cu128" in l for l in log_lines))
            self.assertTrue(any("diffusers==0.32.2" in l and "torch==" not in l for l in log_lines))
            self.assertTrue(any("CONDA create -p" in l and "python=3.9" in l for l in log_lines))
            self.assertTrue(any("cudatoolkit=11.2 cudnn=8.1.0" in l for l in log_lines))

            # 2a. --dry-run preview of switching an existing cu126 env to --cuda cu128 also shows
            #     pip uninstall before pip install, without invoking pip; --recreate skips uninstall.
            log_file.write_text("", encoding="utf-8")
            proc_switch_dry = subprocess.run(
                [
                    "bash",
                    str(SETUP_SCRIPT),
                    "--dry-run",
                    "--envs-dir",
                    str(envs_dir),
                    "--train-only",
                    "--cuda",
                    "cu128",
                    "--skip-verify",
                ],
                env=dict(env, STUB_EXISTING_TORCH_INFO="2.9.1+cu126|12.6"),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc_switch_dry.returncode, 0, msg=proc_switch_dry.stderr)
            dry_uninstall_pos = proc_switch_dry.stdout.find("-m pip uninstall -y torch torchvision")
            dry_install_pos = proc_switch_dry.stdout.find(f"-m pip install -r {REQUIREMENTS_TXT}")
            self.assertNotEqual(dry_uninstall_pos, -1, msg=f"dry-run omitted uninstall:\n{proc_switch_dry.stdout}")
            self.assertNotEqual(dry_install_pos, -1)
            self.assertLess(dry_uninstall_pos, dry_install_pos)
            dry_logged = log_file.read_text(encoding="utf-8")
            self.assertNotIn("pip uninstall", dry_logged)
            self.assertNotIn("pip install", dry_logged)

            proc_recreate_dry = subprocess.run(
                [
                    "bash",
                    str(SETUP_SCRIPT),
                    "--dry-run",
                    "--recreate",
                    "--envs-dir",
                    str(envs_dir),
                    "--train-only",
                    "--cuda",
                    "cu128",
                    "--skip-verify",
                ],
                env=dict(env, STUB_EXISTING_TORCH_INFO="2.9.1+cu126|12.6"),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc_recreate_dry.returncode, 0, msg=proc_recreate_dry.stderr)
            self.assertNotIn("pip uninstall -y torch torchvision", proc_recreate_dry.stdout)

            # 2b. Existing cu126 env updated with --cuda cu128 uninstalls torch/torchvision first
            #     so PEP 440 doesn't leave 2.9.1+cu126 in place.
            log_file.write_text("", encoding="utf-8")
            proc_switch = subprocess.run(
                [
                    "bash",
                    str(SETUP_SCRIPT),
                    "--envs-dir",
                    str(envs_dir),
                    "--train-only",
                    "--cuda",
                    "cu128",
                    "--skip-verify",
                ],
                env=dict(env, STUB_EXISTING_TORCH_INFO="2.9.1+cu126|12.6"),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc_switch.returncode, 0, msg=proc_switch.stderr)
            switch_lines = log_file.read_text(encoding="utf-8").splitlines()
            uninstall_idx = next(
                (i for i, l in enumerate(switch_lines) if "-m pip uninstall -y torch torchvision" in l),
                None,
            )
            install_idx = next(
                (i for i, l in enumerate(switch_lines) if f"-m pip install -r {REQUIREMENTS_TXT}" in l),
                None,
            )
            self.assertIsNotNone(uninstall_idx, msg=f"Missing uninstall before cu128 switch:\n{switch_lines}")
            self.assertIsNotNone(install_idx)
            self.assertLess(uninstall_idx, install_idx)

            # 3. Missing value before --dry-run --recreate must exit 2 WITHOUT invoking conda env remove.
            log_file.write_text("", encoding="utf-8")
            proc_bad = subprocess.run(
                [
                    "bash",
                    str(SETUP_SCRIPT),
                    "--envs-dir",
                    str(envs_dir),
                    "--pip-index-url",
                    "--dry-run",
                    "--recreate",
                    "--train-only",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(proc_bad.returncode, 0)
            self.assertEqual(log_file.read_text(encoding="utf-8").strip(), "")
            self.assertTrue((envs_dir / "promoe_gemm" / "bin" / "python").is_file())

            # 4. --recreate on --train-only removes and recreates promoe_gemm only.
            log_file.write_text("", encoding="utf-8")
            proc2 = subprocess.run(
                [
                    "bash",
                    str(SETUP_SCRIPT),
                    "--envs-dir",
                    str(envs_dir),
                    "--train-only",
                    "--recreate",
                    "--skip-verify",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc2.returncode, 0, msg=proc2.stderr)
            log_lines2 = log_file.read_text(encoding="utf-8").splitlines()
            self.assertTrue(any(f"CONDA env remove -p {envs_dir}/promoe_gemm -y" in l for l in log_lines2))
            self.assertTrue(any(f"CONDA create -p {envs_dir}/promoe_gemm python=3.10 pip -y" in l for l in log_lines2))
            self.assertFalse(any("fid_eval" in l for l in log_lines2))

    def test_embedded_python_snippets_parse_and_execute_cleanly(self):
        script_text = SETUP_SCRIPT.read_text(encoding="utf-8")

        # 1. Every embedded `-IB -c '...'` snippet in scripts/setup_env.sh must parse cleanly on this Python.
        snippets = re.findall(r"-IB -c '([^']+)'", script_text, flags=re.DOTALL)
        self.assertEqual(len(snippets), 3, f"Expected 3 embedded Python snippets, found {len(snippets)}")
        for idx, code in enumerate(snippets):
            ast.parse(code, filename=f"{SETUP_SCRIPT}#snippet{idx}")

        # 2. Execute the real cu128 probe snippet against mocked torch builds (+cu126, +cpu, +cu128)
        #    and end-to-end through setup_env.sh with a hostile PYTHONPATH shadow torch.py.
        probe_snippet = snippets[0]
        for ver, cuda_ver, expected in (
            ("2.9.1+cu126", "12.6", "2.9.1+cu126|12.6"),
            ("2.9.1+cpu", None, "2.9.1+cpu|none"),
            ("2.9.1+cu128", "12.8", "2.9.1+cu128|12.8"),
        ):
            fake_torch = types.ModuleType("torch")
            fake_torch.__version__ = ver
            fake_torch.version = types.SimpleNamespace(cuda=cuda_ver)
            buf = io.StringIO()
            with mock.patch.dict(sys.modules, {"torch": fake_torch}), redirect_stdout(buf):
                exec(compile(probe_snippet, f"{SETUP_SCRIPT}#probe", "exec"), {})
            self.assertEqual(buf.getvalue().strip(), expected)

        import torch
        from models import moe_grouped_gemm as mgg

        if os.uname().sysname == "Linux":
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                envs_dir = tmp / "envs"
                py_wrap = envs_dir / "promoe_gemm" / "bin" / "python"
                py_wrap.parent.mkdir(parents=True)
                py_wrap.write_text(
                    f"#!/usr/bin/env bash\nexec {shlex.quote(sys.executable)} \"$@\"\n",
                    encoding="utf-8",
                )
                py_wrap.chmod(0o755)

                shadow_dir = tmp / "shadow"
                shadow_dir.mkdir()
                real_is_128 = torch.version.cuda == "12.8"
                shadow_ver = "2.9.1+cu126" if real_is_128 else "2.9.1+cu128"
                shadow_cuda = "12.6" if real_is_128 else "12.8"
                (shadow_dir / "torch.py").write_text(
                    "import types\n"
                    f"__version__ = {shadow_ver!r}\n"
                    f"version = types.SimpleNamespace(cuda={shadow_cuda!r})\n",
                    encoding="utf-8",
                )

                proc_pypath = subprocess.run(
                    [
                        "bash",
                        str(SETUP_SCRIPT),
                        "--dry-run",
                        "--train-only",
                        "--cuda",
                        "cu128",
                        "--envs-dir",
                        str(envs_dir),
                        "--skip-verify",
                    ],
                    env=_clean_env(PYTHONPATH=str(shadow_dir)),
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(proc_pypath.returncode, 0, msg=proc_pypath.stderr)
                has_uninstall = "-m pip uninstall -y torch torchvision" in proc_pypath.stdout
                self.assertEqual(
                    has_uninstall,
                    not real_is_128,
                    msg=f"PYTHONPATH shadowed cu128 probe (real cuda={torch.version.cuda}):\n{proc_pypath.stdout}",
                )

        # 3. Execute the real train verify snippet with simulated CUDA A100 GPU.
        verify_snippet = snippets[1]

        self.assertTrue(hasattr(mgg, "probe_grouped_mm_support"))
        fake_cap = mgg.GroupedMmCapability(
            supported=True,
            op=None,
            pass_out_dtype=True,
            contiguous_b=False,
            align=1,
            requires_padding=False,
            backend="triton",
            reason="ok",
        )
        fake_thop = types.ModuleType("thop")
        verify_buf = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"thop": fake_thop}),
            mock.patch.object(sys, "path", list(sys.path)),
            mock.patch.object(sys, "argv", ["verify", str(REPO_ROOT)]),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)),
            mock.patch.object(torch.cuda, "get_device_name", return_value="NVIDIA A100-SXM4-80GB"),
            mock.patch.object(mgg, "probe_grouped_mm_support", return_value=fake_cap) as mock_probe,
            redirect_stdout(verify_buf),
        ):
            exec(compile(verify_snippet, str(SETUP_SCRIPT), "exec"), {})
        mock_probe.assert_called_once_with(torch.device("cuda", 0))
        verify_out = verify_buf.getvalue()
        self.assertIn("GPU[0]          : NVIDIA A100-SXM4-80GB (SM80)", verify_out)
        self.assertIn(
            "MoE GroupedGEMM : supported=True, backend=triton, requires_padding=False, reason=ok",
            verify_out,
        )

        # 4. Execute the real eval verify snippet (with mocked tensorflow, real scipy/requests/tqdm/PIL).
        eval_verify_snippet = snippets[2]
        fake_tf = types.ModuleType("tensorflow")
        fake_tf.__version__ = "2.6.0"
        eval_buf = io.StringIO()
        with mock.patch.dict(sys.modules, {"tensorflow": fake_tf}), redirect_stdout(eval_buf):
            exec(compile(eval_verify_snippet, f"{SETUP_SCRIPT}#eval_verify", "exec"), {})
        eval_out = eval_buf.getvalue()
        self.assertIn("Eval Python     :", eval_out)
        self.assertIn("TensorFlow      : 2.6.0", eval_out)
        self.assertIn("Pillow          : PIL.Image OK", eval_out)

    def test_setup_env_rejects_invalid_and_colliding_options(self):
        for bad_args in (
            ["--mode", "invalid"],
            ["--cuda", "cu118"],
            ["--train-env", "bad/name"],
            ["--train-env", "."],
            ["--eval-env", "."],
            ["--train-env", "same", "--eval-env", "same"],
            ["--pip-index-url", "--dry-run"],
            ["--pip-index-url", "https://u:secret_nl@mirror.invalid/simple\n"],
            ["--pip-index-url", " https://u:secret_ws@mirror.invalid/simple"],
            ["--pip-index-url", "\thttps://u:secret_ws@mirror.invalid/simple"],
            ["--envs-dir", "--train-only"],
            ["--unknown-flag"],
        ):
            proc = subprocess.run(
                ["bash", str(SETUP_SCRIPT), "--dry-run", *bad_args],
                env=_clean_env(),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(proc.returncode, 0, msg=f"Expected failure for {bad_args}")
            for secret in ("secret_nl", "secret_ws"):
                self.assertNotIn(secret, proc.stdout)
                self.assertNotIn(secret, proc.stderr)

    def test_python_env_template_and_active_scripts_align_with_promoe_gemm(self):
        setup_text = SETUP_SCRIPT.read_text(encoding="utf-8")
        self.assertIn('TRAIN_ENV="${PROMOE_TRAIN_ENV_NAME:-promoe_gemm}"', setup_text)
        self.assertIn('EVAL_ENV="${PROMOE_EVAL_ENV_NAME:-fid_eval}"', setup_text)

        py_env_text = (REPO_ROOT / "scripts" / "_python_env.sh").read_text(encoding="utf-8")
        self.assertIn('PROMOE_TRAIN_PYTHON="/mnt/data2/yujie/.conda/envs/promoe_gemm/bin/python"', py_env_text)
        self.assertIn('PROMOE_EVAL_PYTHON="/mnt/data2/yujie/.conda/envs/fid_eval/bin/python"', py_env_text)
        self.assertIn('local_train="/home/dev/miniforge3/envs/promoe_gemm/bin/python"', py_env_text)
        self.assertIn('local_eval="/home/dev/miniforge3/envs/fid_eval/bin/python"', py_env_text)

        prep_text = (REPO_ROOT / "preprocess" / "prepare_imagenet.sh").read_text(encoding="utf-8")
        self.assertIn('PYTHON="/mnt/data2/yujie/.conda/envs/promoe_gemm/bin/python"', prep_text)

        skill_text = (REPO_ROOT / ".agents" / "skills" / "new-experiment" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("/mnt/data2/yujie/.conda/envs/promoe_gemm/bin/python", skill_text)
        self.assertIn("/mnt/data2/yujie/.conda/envs/fid_eval/bin/python", skill_text)

        for rel in (
            "scripts/template.sh",
            "scripts/corr_router/_L_corr_router_train_sample_eval.sh",
            "scripts/corr_router/_reference_dropout_train_sample_eval.sh",
            "scripts/run_L_baseline_train_sample_eval.sh",
        ):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn('source "${REPO_ROOT}/scripts/_python_env.sh"', txt, msg=rel)
            self.assertNotIn("/envs/promoe/", txt, msg=rel)

        # Every non-archived shell script sourcing _python_env.sh must not carry stale promoe wording.
        sourced_count = 0
        for sh in sorted((REPO_ROOT / "scripts").rglob("*.sh")):
            if "_archived_scripts" in sh.parts:
                continue
            txt = sh.read_text(encoding="utf-8")
            if "_python_env.sh" not in txt:
                continue
            sourced_count += 1
            rel = str(sh.relative_to(REPO_ROOT))
            self.assertNotIn("/envs/promoe/", txt, msg=rel)
            self.assertNotIn("install it in the promoe environment", txt, msg=rel)
            self.assertNotIn("conda envs: promoe (train/sample)", txt, msg=rel)
        self.assertGreater(sourced_count, 50)

        for doc_rel in (
            "AGENTS.md",
            "CLAUDE.md",
            "README.md",
            "doc/guides/ProMoE-REPA.md",
            ".agents/skills/new-experiment/SKILL.md",
            ".agents/skills/check/SKILL.md",
            ".agents/skills/check-cc/SKILL.md",
            ".agents/skills/inspect/SKILL.md",
            ".agents/skills/inspect-cc/SKILL.md",
            ".claude/skills/new-experiment/SKILL.md",
        ):
            txt = (REPO_ROOT / doc_rel).read_text(encoding="utf-8")
            self.assertIn("promoe_gemm", txt, msg=doc_rel)
            self.assertNotIn("/mnt/workspace/yujie/.conda/envs/", txt, msg=doc_rel)
            self.assertNotIn("/mnt/data2/yujie/.conda/envs/promoe/", txt, msg=doc_rel)
            self.assertNotIn("promoe/fid_eval", txt, msg=doc_rel)


if __name__ == "__main__":
    unittest.main()
