"""Contact sheets: grid parsing, tiling, naming and error handling (no video needed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from frame_extractor.contact_sheet import build_contact_sheets, parse_grid
from frame_extractor.core import FrameExtractionError, FrameInfo, load_image, save_image

THUMB = 80
PAD = 8


@pytest.fixture
def frame_files(tmp_path) -> list[Path]:
    """Six 160x96 frames named like ``--timestamps`` output, one per second."""
    folder = tmp_path / "frames"
    folder.mkdir()
    files = []
    for second in range(6):
        path = folder / f"frame_{second * 10:06d}_00-00-{second:02d}.png"
        assert save_image(path, np.full((96, 160, 3), 40 * second, np.uint8))
        files.append(path)
    return files


@pytest.mark.parametrize("spec, expected", [("3x3", (3, 3)), ("2X4", (2, 4)), (" 5 x 2 ", (5, 2)), ("10x1", (10, 1))])
def test_parse_grid_accepts(spec, expected):
    assert parse_grid(spec) == expected


@pytest.mark.parametrize("spec", ["3", "0x3", "3x0", "ax3", "3x3x3", "", None])
def test_parse_grid_rejects(spec):
    with pytest.raises(ValueError, match="invalid grid"):
        parse_grid(spec)


def test_sheets_are_named_after_the_time_range_of_their_tiles(frame_files, tmp_path):
    sheets = build_contact_sheets(frame_files, tmp_path / "sheets", cols=2, rows=2, thumb_width=THUMB)
    assert [Path(s).name for s in sheets] == [
        "sheet_001_00-00-00_00-00-03.jpg",
        "sheet_002_00-00-04_00-00-05.jpg",
    ]


def test_sheet_geometry_follows_the_grid(frame_files, tmp_path):
    sheets = build_contact_sheets(frame_files, tmp_path / "sheets", cols=2, rows=2, thumb_width=THUMB)
    full, partial = (load_image(s) for s in sheets)
    assert full.shape[1] == partial.shape[1] == PAD + 2 * (THUMB + PAD)
    assert partial.shape[0] < full.shape[0]  # the last sheet only needs one row


def test_sheet_contains_the_thumbnails(frame_files, tmp_path):
    (sheet,) = build_contact_sheets(frame_files[:1], tmp_path / "sheets", cols=1, rows=1, thumb_width=THUMB)
    image = load_image(sheet)
    assert image.shape[1] == PAD + THUMB + PAD
    assert image[-PAD - 5, PAD + THUMB // 2].mean() == pytest.approx(0, abs=4)  # frame 0 is black
    assert image[-PAD - 5, PAD + THUMB // 2].mean() < image[0, 0].mean()  # darker than the background


def test_frame_info_objects_are_accepted(frame_files, tmp_path):
    frames = [FrameInfo(str(path), index * 10, float(index), None if index == 0 else 5.0)
              for index, path in enumerate(frame_files)]
    sheets = build_contact_sheets(frames, tmp_path / "sheets", cols=3, rows=2, thumb_width=THUMB, prefix="review")
    assert [Path(s).name for s in sheets] == ["review_001_00-00-00_00-00-05.jpg"]


def test_files_without_timestamps_get_plain_names(tmp_path):
    path = tmp_path / "screenshot.png"
    save_image(path, np.zeros((96, 160, 3), np.uint8))
    (sheet,) = build_contact_sheets([path], tmp_path / "sheets", thumb_width=THUMB)
    assert Path(sheet).name == "sheet_001.jpg"


def test_unreadable_image_becomes_a_placeholder_tile(tmp_path):
    (sheet,) = build_contact_sheets([tmp_path / "missing.png"], tmp_path / "sheets", cols=1, rows=1, thumb_width=THUMB)
    assert load_image(sheet) is not None


def test_non_ascii_output_folder(frame_files, tmp_path):
    sheets = build_contact_sheets(frame_files, tmp_path / "índice" / "folhas", thumb_width=THUMB)
    assert len(sheets) == 1
    assert load_image(sheets[0]) is not None


@pytest.mark.parametrize("kwargs, message", [
    ({"cols": 0}, "cols and rows"),
    ({"rows": 0}, "cols and rows"),
    ({"thumb_width": 63}, "thumb_width"),
    ({"jpeg_quality": 101}, "jpeg_quality"),
])
def test_invalid_arguments_raise(frame_files, tmp_path, kwargs, message):
    with pytest.raises(FrameExtractionError, match=message):
        build_contact_sheets(frame_files, tmp_path / "sheets", **kwargs)


def test_no_frames_raises(tmp_path):
    with pytest.raises(FrameExtractionError, match="No frames"):
        build_contact_sheets([], tmp_path / "sheets")


def test_output_folder_that_cannot_be_created_raises(frame_files, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("occupied", encoding="utf-8")
    with pytest.raises(FrameExtractionError, match="Cannot create contact sheet directory"):
        build_contact_sheets(frame_files, blocker / "sheets")
