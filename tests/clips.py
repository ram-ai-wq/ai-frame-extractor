"""Synthetic video helpers: tiny clips, so the suite needs neither binary assets nor ffmpeg."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

FPS = 10
SECONDS = 6
FRAME_COUNT = FPS * SECONDS
WIDTH, HEIGHT = 160, 96
# One flat gray level per second, 48 apart: a change score of about 19 between consecutive seconds.
LEVELS = [10 + 48 * second for second in range(SECONDS)]


def sample_levels() -> list[int]:
    """Gray level of every frame of the standard clip."""
    return [LEVELS[index // FPS] for index in range(FRAME_COUNT)]


def write_video(path: Path, levels: list[int]) -> Path:
    """Write an mp4 with one flat gray frame per entry of ``levels``.

    Without an mp4v encoder the test is skipped locally, but fails on CI, where a skip would hide a broken suite.
    """
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        message = "this OpenCV build cannot encode mp4v"
        if os.environ.get("CI"):
            pytest.fail(message)
        pytest.skip(message)
    try:
        for level in levels:
            writer.write(np.full((HEIGHT, WIDTH, 3), level, dtype=np.uint8))
    finally:
        writer.release()
    return path
