"""Canonical dual-CFG FID boundaries, using only temporary metric files."""
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "scripts/_eval_metric_helpers.sh"


class BaselineGateTests(unittest.TestCase):
    def write_result(self, base, scale, fid, seed=0):
        folder = base / "step300000" / f"img256_cfg{scale}_seed{seed}_FID50K_bs128_ema_corr_ref_cfg"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "images_eval_openai.txt").write_text(f"FID: {fid}\nInception Score: 100.0\n")

    def run_gate(self, base):
        return subprocess.run(
            ["bash", "-c", 'source "$1"; promoe_300k_fid_gate "$2"', "bash", str(HELPER), str(base)],
            text=True, capture_output=True, timeout=10,
        )

    def test_both_fids_must_be_strictly_lower_than_the_baseline(self):
        cases = (("30.85", "9.72", 0), ("0", "0", 0),
                 ("30.86", "9.0", 1), ("30.0", "9.73", 1),
                 ("31.0", "9.0", 1), ("30.0", "10.0", 1), ("100", "100", 1))
        for fid1, fid15, code in cases:
            with self.subTest(fid1=fid1, fid15=fid15), tempfile.TemporaryDirectory(
                dir=ROOT / "test", prefix=".fid_gate_"
            ) as directory:
                base = Path(directory)
                self.write_result(base, "1.0", fid1)
                self.write_result(base, "1.5", fid15)
                result = self.run_gate(base)
                self.assertEqual(result.returncode, code, result.stdout + result.stderr)
                self.assertIn("PASS" if code == 0 else "STOP", result.stdout)
                self.assertIn("CFG=1.0", result.stdout)
                self.assertIn("CFG=1.5", result.stdout)

    def test_missing_invalid_or_ambiguous_results_are_errors(self):
        for case in ("missing", "nan", "-1", "1e309", "duplicate"):
            with self.subTest(case=case), tempfile.TemporaryDirectory(
                dir=ROOT / "test", prefix=".fid_gate_"
            ) as directory:
                base = Path(directory)
                self.write_result(base, "1.0", "30.0")
                if case != "missing":
                    self.write_result(base, "1.5", "9.0" if case == "duplicate" else case)
                if case == "duplicate":
                    self.write_result(base, "1.5", "8.0", seed=1)
                result = self.run_gate(base)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("ERROR", result.stderr)
                self.assertNotIn("gate PASS", result.stdout)

    def run_cfg1_gate(self, base, limit):
        return subprocess.run(
            ["bash", "-c", 'source "$1"; promoe_300k_cfg1_fid_gate "$2" "$3"', "bash", str(HELPER), str(base), limit],
            text=True, capture_output=True, timeout=10,
        )

    def test_cfg1_gate_checks_only_cfg1_threshold_while_requiring_both_valid(self):
        cases = (
            ("5.01", "6.08", "14.29", 0),
            ("14.28", "99.0", "14.29", 0),
            ("0", "50.0", "14.29", 0),
            ("14.29", "2.0", "14.29", 1),
            ("15.0", "2.0", "14.29", 1),
            ("11.53", "6.0", "11.54", 0),
            ("11.54", "2.0", "11.54", 1),
        )
        for fid1, fid15, limit, code in cases:
            with self.subTest(fid1=fid1, fid15=fid15, limit=limit), tempfile.TemporaryDirectory(
                dir=ROOT / "test", prefix=".fid_cfg1_gate_"
            ) as directory:
                base = Path(directory)
                self.write_result(base, "1.0", fid1)
                self.write_result(base, "1.5", fid15)
                result = self.run_cfg1_gate(base, limit)
                self.assertEqual(result.returncode, code, result.stdout + result.stderr)
                self.assertIn("PASS" if code == 0 else "STOP", result.stdout)
                self.assertIn(f"required FID < {limit}", result.stdout)
                self.assertIn("not threshold-gated", result.stdout)

    def test_cfg1_gate_rejects_bad_limits_and_missing_or_invalid_metrics(self):
        for bad_limit in ("", "0", "-1", "nan", "1e309", "abc"):
            with self.subTest(bad_limit=bad_limit), tempfile.TemporaryDirectory(
                dir=ROOT / "test", prefix=".fid_cfg1_gate_bad_"
            ) as directory:
                base = Path(directory)
                self.write_result(base, "1.0", "5.0")
                self.write_result(base, "1.5", "5.0")
                result = self.run_cfg1_gate(base, bad_limit)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("ERROR", result.stderr)

        for case in ("missing_cfg15", "nan_cfg15", "duplicate_cfg10"):
            with self.subTest(case=case), tempfile.TemporaryDirectory(
                dir=ROOT / "test", prefix=".fid_cfg1_gate_err_"
            ) as directory:
                base = Path(directory)
                self.write_result(base, "1.0", "5.0")
                if case == "duplicate_cfg10":
                    self.write_result(base, "1.0", "6.0", seed=1)
                    self.write_result(base, "1.5", "5.0")
                elif case == "nan_cfg15":
                    self.write_result(base, "1.5", "nan")
                result = self.run_cfg1_gate(base, "14.29")
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("ERROR", result.stderr)


if __name__ == "__main__":
    unittest.main()
