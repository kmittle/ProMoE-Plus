import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from evaluation import png_batches, run_eval


class RunEvaluatorTest(unittest.TestCase):
    def test_subprocess_failure_is_logged_and_raised(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ref_path = os.path.join(temp_dir, "ref.npz")
            generated_path = os.path.join(temp_dir, "generated.npz")
            np.savez(ref_path, arr_0=np.zeros((1, 1, 1, 3), dtype=np.uint8))
            np.savez(generated_path, arr_0=np.zeros((1, 1, 1, 3), dtype=np.uint8))
            error = subprocess.CalledProcessError(
                7,
                ["evaluator.py"],
                output="partial stdout",
                stderr="activation input is not finite",
            )
            with mock.patch.object(run_eval.subprocess, "run", side_effect=error):
                with self.assertRaises(subprocess.CalledProcessError):
                    run_eval.run_evaluator(ref_path, generated_path)

            log_path = os.path.splitext(generated_path)[0] + "_eval_openai.txt"
            with open(log_path, "r", encoding="utf-8") as file:
                log_text = file.read()
            self.assertIn("exit code 7", log_text)
            self.assertIn("activation input is not finite", log_text)

    def test_missing_image_folder_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            run_eval._validated_png_files("/definitely/not/present", 1)

    def test_image_count_must_match_exactly(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            Image.new("RGB", (2, 2)).save(
                os.path.join(temp_dir, "sample_000000_class0.png")
            )
            with self.assertRaisesRegex(ValueError, "Expected at least 2"):
                run_eval._validated_png_files(temp_dir, 2)

    def test_filename_must_contain_valid_imagenet_label(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            Image.new("RGB", (2, 2)).save(os.path.join(temp_dir, "sample.png"))
            with self.assertRaisesRegex(ValueError, "sample index or label"):
                run_eval._validated_png_files(temp_dir, 1)

    def test_oversampled_tail_is_excluded(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            for index in range(3):
                Image.new("RGB", (2, 2)).save(
                    os.path.join(temp_dir, f"img{index:06d}_class{index}.png")
                )
            selected = run_eval._validated_png_files(temp_dir, 2)
            self.assertEqual(
                selected,
                [
                    ("img000000_class0.png", 0),
                    ("img000001_class1.png", 1),
                ],
            )

    def test_duplicate_at_last_index_gap_and_bad_class_are_rejected(self):
        for other, error in (("img01_class5.png", "unique"), ("img2_class5.png", "contiguous"),
                             ("img1_class1000.png", "out of range")):
            with self.subTest(name=other), tempfile.TemporaryDirectory() as tmp:
                files = ["img0_class0.png", other]
                if error == "unique":
                    files.append("img1_class7.png")
                for name in files:
                    (Path(tmp) / name).touch()
                with self.assertRaisesRegex(ValueError, error):
                    run_eval._validated_png_files(tmp, 2)

    def test_bounded_batches_numeric_order_size_and_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in reversed(range(13)):
                Image.new("L", (3, 2), i).save(Path(tmp) / f"img{i}_class{i}.png")
            files = run_eval._validated_png_files(tmp, 11)
            submit = png_batches.ThreadPoolExecutor.submit
            with (
                mock.patch.object(png_batches.ThreadPoolExecutor, "submit", autospec=True, side_effect=submit) as spy,
                mock.patch.object(Image.Image, "resize", side_effect=AssertionError("unnecessary resize")),
            ):
                reader = png_batches.png_batches(tmp, files, (3, 2), batch_size=3)
                first = next(reader)
                self.assertLessEqual(spy.call_count, 6)
                batches = [first, *reader]
            self.assertEqual([len(b) for b in batches], [3, 3, 3, 2])
            actual = np.concatenate(batches)
            self.assertEqual(actual.shape, (11, 2, 3, 3))
            self.assertEqual(actual.dtype, np.uint8)
            np.testing.assert_array_equal(actual[:, 0, 0, 0], np.arange(11))

    def test_default_directory_command_and_log_with_dots_and_trailing_slash(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "images.v1"
            source.mkdir()
            ref = Path(tmp) / "ref.npz"
            ref.touch()
            argv = ["run_eval.py", str(source) + "/", "--ref-npz", str(ref), "--count", "11",
                    "--size", "3", "2", "--eval-device", "cpu", "--no-ref-cache"]
            result = subprocess.CompletedProcess([], 0, "FID: 3.5\nInception Score: 32.0\n", "")
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                run_eval.subprocess, "run", return_value=result
            ) as run:
                run_eval.main()
            self.assertEqual(run.call_args.args[0][2:], [
                str(ref), str(source), "--count", "11", "--size", "3", "2",
                "--device", "cpu", "--no-ref-cache",
            ])
            self.assertFalse(Path(str(source) + ".npz").exists())
            log = Path(str(source) + "_eval_openai.txt").read_text()
            self.assertIn("The command finished successfully.", log)
            self.assertIn(result.stdout, log)

    def test_save_npz_and_no_eval_pack_with_original_layout(self):
        for flag in ("--save-npz", "--no-eval"):
            with self.subTest(flag=flag), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "images"
                source.mkdir()
                Image.new("RGB", (4, 3)).save(source / "img0_class0.png")
                argv = ["run_eval.py", str(source) + "/", "--count", "1", flag, "--ref-npz", "custom.npz"]
                with mock.patch.object(sys, "argv", argv), mock.patch.object(run_eval, "run_evaluator") as run:
                    run_eval.main()
                output = Path(tmp) / "images.npz"
                self.assertTrue(output.is_file())
                if flag == "--save-npz":
                    self.assertEqual(run.call_args.args[:2], ("custom.npz", str(output)))
                else:
                    run.assert_not_called()

    def test_valid_images_produce_exact_npz(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            image_dir = os.path.join(temp_dir, "images")
            os.mkdir(image_dir)
            Image.new("RGB", (3, 4), color=(1, 2, 3)).save(
                os.path.join(image_dir, "img000000_class9.png")
            )
            output_path = image_dir + ".npz"
            run_eval.create_npz_from_images(
                image_dir,
                output_path,
                expected_count=1,
                img_size=(2, 2),
                run_eval=False,
                ref_npz_path=None,
            )
            with np.load(output_path) as data:
                self.assertEqual(data["arr_0"].shape, (1, 2, 2, 3))
                self.assertEqual(data["arr_0"].dtype, np.uint8)
                self.assertEqual(data["arr_1"].tolist(), [9])


if __name__ == "__main__":
    unittest.main()
