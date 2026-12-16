"""Shared validation and ordered, bounded PNG decoding for both evaluation paths."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
import re

import numpy as np
from PIL import Image


PNG_READ_THREADS = 32
IMAGENET_NUM_CLASSES = 1000
_NAME = re.compile(r"img(\d+)_class(\d+)\.png")


def validated_png_files(image_folder, expected_count):
    if expected_count <= 0:
        raise ValueError("Expected image count must be positive")
    if not os.path.isdir(image_folder):
        raise FileNotFoundError(f"Image folder does not exist: {image_folder}")

    files = [name for name in os.listdir(image_folder) if name.lower().endswith(".png")]
    if len(files) < expected_count:
        raise ValueError(
            f"Expected at least {expected_count} PNG files in {image_folder}, found {len(files)}"
        )
    selected = [None] * expected_count
    invalid_indices = (
        "PNG sample indices must be unique and contiguous from zero through "
        f"{expected_count - 1}"
    )
    for name in files:
        match = _NAME.fullmatch(name)
        if match is None:
            raise ValueError(f"PNG filename has an invalid sample index or label: {name}")
        index, label = map(int, match.groups())
        if not 0 <= label < IMAGENET_NUM_CLASSES:
            raise ValueError(f"ImageNet class label is out of range: {name}")
        if index >= expected_count:
            continue  # Distributed sampling pads the last global batch.
        if selected[index] is not None:
            raise ValueError(invalid_indices)
        selected[index] = (name, label)
    if None in selected:
        raise ValueError(invalid_indices)
    return selected


def _decode(path, img_size):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if rgb.size != img_size:
            rgb = rgb.resize(img_size, Image.LANCZOS)
        return np.asarray(rgb)


def png_batches(image_folder, labeled_files, img_size, batch_size):
    """Yield NHWC uint8 in index order, keeping at most two batches of futures."""
    if len(img_size) != 2 or min(img_size) <= 0 or batch_size <= 0:
        raise ValueError("Image dimensions and batch size must be positive")
    img_size = tuple(img_size)
    with ThreadPoolExecutor(max_workers=PNG_READ_THREADS) as pool:
        pending = deque()
        for start in range(0, len(labeled_files), batch_size):
            pending.append([
                pool.submit(_decode, os.path.join(image_folder, name), img_size)
                for name, _ in labeled_files[start:start + batch_size]
            ])
            if len(pending) == 2:
                yield np.stack([future.result() for future in pending.popleft()])
        if pending:
            yield np.stack([future.result() for future in pending.popleft()])
