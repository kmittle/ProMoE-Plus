import argparse
import os
import subprocess
import sys

import numpy as np
from tqdm import tqdm

if __package__:
    from .download_ref_batches import ensure_ref_batches
    from .png_batches import png_batches, validated_png_files as _validated_png_files
    from .reference_cache import add_cache_arguments
else:
    from download_ref_batches import ensure_ref_batches
    from png_batches import png_batches, validated_png_files as _validated_png_files
    from reference_cache import add_cache_arguments


EVALUATION_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REF = os.path.join(EVALUATION_DIR, "VIRTUAL_imagenet256_labeled.npz")


def _format_evaluator_log(command, return_code, stdout, stderr):
    status = "successfully" if return_code == 0 else f"with exit code {return_code}"
    return (
        f"The command finished {status}.\n"
        f"Command: {' '.join(command)}\n"
        "-------------------- STDOUT --------------------\n"
        f"{stdout or ''}\n"
        "-------------------- STDERR --------------------\n"
        f"{stderr or ''}"
    )


def _write_evaluator_log(log_file_path, output_log):
    with open(log_file_path, "w", encoding="utf-8") as file:
        file.write(output_log)
    print(f"The evaluation log has been saved to: {log_file_path}")


def run_evaluator(ref_npz_path, generated_npz_path, device="auto", *, count=50000,
                  img_size=(256, 256), ref_cache=None, no_ref_cache=False):
    evaluator_script = os.path.join(EVALUATION_DIR, "evaluator.py")
    if not os.path.isfile(evaluator_script):
        raise FileNotFoundError(f"Evaluation script not found: {evaluator_script}")
    if not os.path.isfile(ref_npz_path):
        raise FileNotFoundError(f"Reference NPZ not found: {ref_npz_path}")
    print("\n--- Start running the evaluation script ---")
    command = [sys.executable, evaluator_script, os.fspath(ref_npz_path)]
    if generated_npz_path is None:
        command.append("--prepare-ref-cache")
    else:
        source = os.path.normpath(generated_npz_path)
        command.append(source)
        if os.path.isdir(source):
            command.extend(["--count", str(count), "--size", *map(str, img_size)])
            log_file_path = source + "_eval_openai.txt"
        elif os.path.isfile(source):
            log_file_path = os.path.splitext(source)[0] + "_eval_openai.txt"
        else:
            raise FileNotFoundError(f"Generated batch not found: {source}")
    command.extend(["--device", device])
    if ref_cache is not None:
        command.extend(["--ref-cache", os.fspath(ref_cache)])
    if no_ref_cache:
        command.append("--no-ref-cache")
    print(f"Executing command: {' '.join(command)}")

    if generated_npz_path is None:
        subprocess.run(command, check=True)
        return
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
            encoding="utf-8",
        )
    except subprocess.CalledProcessError as error:
        output_log = _format_evaluator_log(
            command,
            error.returncode,
            error.stdout,
            error.stderr,
        )
        _write_evaluator_log(log_file_path, output_log)
        print("\nEvaluation failed. Check log for details.", file=sys.stderr)
        raise

    output_log = _format_evaluator_log(
        command,
        result.returncode,
        result.stdout,
        result.stderr,
    )
    _write_evaluator_log(log_file_path, output_log)
    print("\nThe evaluation completed successfully.")


def create_npz_from_images(
    image_folder,
    output_path,
    expected_count,
    img_size,
    run_eval,
    ref_npz_path,
    eval_device="auto",
):
    if len(img_size) != 2 or any(value <= 0 for value in img_size):
        raise ValueError("Image size must contain two positive integers")

    print("--- Configuration ---")
    print(f"Source Folder: {image_folder}")
    print(f"Output File:   {output_path}")
    print(f"Expected Count: {expected_count}")
    print(f"Image Size:    {img_size}")
    print(f"Run Evaluation: {'Yes' if run_eval else 'No'}")
    if run_eval:
        print(f"Reference NPZ: {ref_npz_path}")
    print("---------------------\n")

    labeled_files = _validated_png_files(image_folder, expected_count)
    print(f"Found {len(labeled_files)} valid PNG files.")
    images_array = np.zeros(
        (expected_count, img_size[1], img_size[0], 3),
        dtype=np.uint8,
    )
    labels_array = np.array([label for _, label in labeled_files], dtype=np.int64)
    offset = 0
    with tqdm(total=expected_count, desc="Processing images") as progress:
        for batch in png_batches(image_folder, labeled_files, img_size, batch_size=64):
            images_array[offset:offset + len(batch)] = batch
            offset += len(batch)
            progress.update(len(batch))

    print(f"\nSaving {expected_count} images to: {output_path}")
    np.savez_compressed(output_path, arr_0=images_array, arr_1=labels_array)
    print("NPZ file created successfully!")

    if run_eval:
        if not ref_npz_path:
            raise ValueError("Evaluation requested without a reference NPZ")
        run_evaluator(ref_npz_path, output_path, device=eval_device)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a PNG directory directly or save it as an NPZ batch.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument("image_folder", nargs="?", help="Folder containing source images")
    parser.add_argument(
        "-c",
        "--count",
        type=int,
        default=50000,
        help="Required number of PNG images",
    )
    parser.add_argument("--size", nargs=2, type=int, default=[256, 256], metavar=('WIDTH', 'HEIGHT'), help="Target image size (WIDTH HEIGHT).")
    parser.add_argument(
        "--ref-npz",
        type=str,
        default=DEFAULT_REF,
        help="Path to the reference NPZ file for evaluation.",
    )
    parser.add_argument("--save-npz", action="store_true", help="Pack images into an NPZ before evaluation")
    parser.add_argument("--no-eval", action="store_true", help="Only pack images (implies --save-npz)")
    add_cache_arguments(parser)
    parser.add_argument(
        "--eval-device",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="TensorFlow activation device passed to evaluator.py",
    )

    args = parser.parse_args()

    if args.prepare_ref_cache:
        if args.no_eval or args.save_npz or args.no_ref_cache:
            parser.error("--prepare-ref-cache requires caching and cannot pack images")
        source = None
    elif args.image_folder is None:
        parser.error("image_folder is required unless preparing the reference cache")
    else:
        source = os.path.normpath(args.image_folder)
        if not os.path.isdir(source):
            raise FileNotFoundError(f"Image folder does not exist: {source}")

    if not args.no_eval and args.ref_npz == DEFAULT_REF and not os.path.isfile(DEFAULT_REF):
        ensure_ref_batches()

    if args.save_npz or args.no_eval:
        output = source + ".npz"
        create_npz_from_images(source, output, args.count, tuple(args.size), False, args.ref_npz)
        source = output
    if not args.no_eval:
        run_evaluator(args.ref_npz, source, device=args.eval_device, count=args.count,
                      img_size=args.size, ref_cache=args.ref_cache, no_ref_cache=args.no_ref_cache)

if __name__ == '__main__':
    main()
