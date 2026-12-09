"""Core extraction logic: time parsing, image and index I/O, and ``extract_frames`` on a synthetic clip."""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

import numpy as np
import pytest

from clips import FPS, FRAME_COUNT
from frame_extractor.core import (
    FrameExtractionError,
    FrameInfo,
    change_score,
    extract_frames,
    extract_frames_from_dir,
    format_timestamp,
    frame_signature,
    load_image,
    parse_timestamp,
    read_index,
    save_image,
    write_index,
)


def indexes(result) -> list[int]:
    return [frame.frame_index for frame in result.frames]


# ---- time helpers -----------------------------------------------------------------

@pytest.mark.parametrize("value, expected", [
    (90, 90.0), (90.5, 90.5), ("90", 90.0), ("90.5", 90.5), ("01:30", 90.0),
    ("1:02:03", 3723.0), ("1:02:03.5", 3723.5), (" 5 ", 5.0),
])
def test_parse_timestamp_accepts(value, expected):
    assert parse_timestamp(value) == pytest.approx(expected)


@pytest.mark.parametrize("value", [
    "abc", "", "1:2:3:4", "01:75", "-5", "1:-5", float("nan"), float("inf"), -1,
])
def test_parse_timestamp_rejects(value):
    with pytest.raises(ValueError):
        parse_timestamp(value)


@pytest.mark.parametrize("seconds, sep, expected", [
    (0, ":", "00:00:00"),
    (59.9, ":", "00:00:59"),
    (3723.9, ":", "01:02:03"),
    (3723, "-", "01-02-03"),
    (-5, ":", "00:00:00"),
])
def test_format_timestamp(seconds, sep, expected):
    assert format_timestamp(seconds, sep) == expected


# ---- change detection --------------------------------------------------------------

def test_frame_signature_downscales_wide_frames_to_gray():
    signature = frame_signature(np.zeros((100, 400, 3), np.uint8))
    assert signature.shape == (80, 320)


def test_frame_signature_keeps_small_frames_and_accepts_bgra_and_gray():
    assert frame_signature(np.zeros((96, 160), np.uint8)).shape == (96, 160)
    assert frame_signature(np.zeros((10, 10, 4), np.uint8)).shape == (10, 10)


def test_change_score_spans_zero_to_one_hundred():
    black = frame_signature(np.zeros((96, 160, 3), np.uint8))
    white = frame_signature(np.full((96, 160, 3), 255, np.uint8))
    assert change_score(black, black) == 0.0
    assert change_score(black, white) == pytest.approx(100.0)


def test_change_score_resizes_a_reference_of_another_size():
    small = np.zeros((10, 10), np.uint8)
    large = np.full((20, 20), 255, np.uint8)
    assert change_score(small, large) == pytest.approx(100.0)


# ---- image and index I/O -----------------------------------------------------------

def test_image_roundtrip_with_non_ascii_path(tmp_path):
    folder = tmp_path / "Padrão"
    folder.mkdir()
    target = folder / "quadro é.png"
    image = np.random.default_rng(0).integers(0, 256, (24, 32, 3), dtype=np.uint8)
    assert save_image(target, image) is True
    assert np.array_equal(load_image(target), image)


def test_save_image_reports_failure_instead_of_raising(tmp_path):
    image = np.zeros((8, 8, 3), np.uint8)
    assert save_image(tmp_path / "frame.unknown", image) is False
    assert save_image(tmp_path / "missing-folder" / "frame.png", image) is False


def test_load_image_returns_none_for_missing_empty_or_corrupt_files(tmp_path):
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not an image")
    assert load_image(tmp_path / "missing.png") is None
    assert load_image(empty) is None
    assert load_image(corrupt) is None


def test_index_roundtrip(tmp_path):
    frames = [
        FrameInfo(str(tmp_path / "frame_000000.jpg"), 0, 0.0, None),
        FrameInfo(str(tmp_path / "frame_000030.jpg"), 30, 3.0, 12.345),
    ]
    csv_path = write_index(tmp_path / "index.csv", frames)
    for source in (csv_path, tmp_path):  # the CSV itself or the folder that holds it
        loaded = read_index(source)
        assert [f.frame_index for f in loaded] == [0, 30]
        assert [f.seconds for f in loaded] == [0.0, 3.0]
        assert [Path(f.file).name for f in loaded] == ["frame_000000.jpg", "frame_000030.jpg"]
        assert loaded[0].change_score is None
        assert loaded[1].change_score == pytest.approx(12.35)
        assert loaded[1].timestamp == "00:00:03"


def test_read_index_rejects_missing_and_malformed_files(tmp_path):
    with pytest.raises(FrameExtractionError, match="not found"):
        read_index(tmp_path / "nothing.csv")
    broken = tmp_path / "index.csv"
    broken.write_text("file,frame_index\nframe_000000.jpg,0\n", encoding="utf-8")
    with pytest.raises(FrameExtractionError, match="Malformed"):
        read_index(broken)


# ---- extract_frames ----------------------------------------------------------------

def test_every_frame_by_default(sample_video, tmp_path):
    out = tmp_path / "out"
    result = extract_frames(sample_video, out)
    assert result.frames_saved == FRAME_COUNT == result.total_frames
    assert result.frames_skipped == 0
    assert result.fps == pytest.approx(FPS)
    assert [Path(f).name for f in result.files[:2]] == ["frame_000000.jpg", "frame_000001.jpg"]
    assert result.index_file == str(out / "index.csv")
    with open(out / "index.csv", newline="", encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == FRAME_COUNT


def test_every_seconds_samples_one_frame_per_interval(sample_video, tmp_path):
    result = extract_frames(sample_video, tmp_path / "out", every_seconds=1)
    assert indexes(result) == [0, 10, 20, 30, 40, 50]
    assert [round(f.seconds) for f in result.frames] == [0, 1, 2, 3, 4, 5]


def test_every_frames_samples_one_frame_per_step(sample_video, tmp_path):
    result = extract_frames(sample_video, tmp_path / "out", every_frames=15)
    assert indexes(result) == [0, 15, 30, 45]


def test_time_window_is_inclusive_and_starts_the_sampling_grid(sample_video, tmp_path):
    result = extract_frames(sample_video, tmp_path / "out", every_seconds=1, start_seconds=2, end_seconds=4)
    assert indexes(result) == [20, 30, 40]
    assert (result.start_seconds, result.end_seconds) == (2, 4)


def test_max_frames_stops_early(sample_video, tmp_path):
    result = extract_frames(sample_video, tmp_path / "out", max_frames=4)
    assert indexes(result) == [0, 1, 2, 3]


def test_min_change_drops_frames_that_repeat_the_last_saved_one(sample_video, tmp_path):
    result = extract_frames(sample_video, tmp_path / "out", every_frames=5, min_change=10)
    assert indexes(result) == [0, 10, 20, 30, 40, 50]
    assert result.frames_unchanged == 6
    assert result.frames[0].change_score is None
    assert all(f.change_score > 10 for f in result.frames[1:])


def test_timestamp_names_carry_the_video_time(sample_video, tmp_path):
    # Sampling off the whole-second grid keeps the expected labels independent of decoder rounding.
    result = extract_frames(sample_video, tmp_path / "out", every_frames=25, start_seconds=0.2, timestamp_names=True)
    assert [Path(f).name for f in result.files] == [
        "frame_000002_00-00-00.jpg", "frame_000027_00-00-02.jpg", "frame_000052_00-00-05.jpg",
    ]


@pytest.mark.parametrize("image_format, suffix", [("png", ".png"), ("jpg", ".jpg"), ("jpeg", ".jpg"), (".PNG", ".png")])
def test_image_formats(sample_video, tmp_path, image_format, suffix):
    result = extract_frames(sample_video, tmp_path / "out", every_seconds=3, image_format=image_format)
    assert {Path(f).suffix for f in result.files} == {suffix}
    assert all(load_image(f) is not None for f in result.files)


def test_index_can_be_disabled(sample_video, tmp_path):
    out = tmp_path / "out"
    result = extract_frames(sample_video, out, every_seconds=3, write_index_file=False)
    assert result.index_file is None
    assert not (out / "index.csv").exists()


def test_progress_callback_reports_every_frame(sample_video, tmp_path):
    calls: list[tuple[int, int]] = []
    extract_frames(sample_video, tmp_path / "out", every_seconds=2,
                   progress_callback=lambda current, total: calls.append((current, total)))
    assert calls[0] == (1, FRAME_COUNT)
    assert calls[-1] == (FRAME_COUNT, FRAME_COUNT)
    assert [current for current, _ in calls] == list(range(1, FRAME_COUNT + 1))


def test_non_ascii_output_folder(sample_video, tmp_path):
    out = tmp_path / "saída" / "quadros ç"
    result = extract_frames(sample_video, out, every_seconds=2)
    assert result.frames_saved == 3
    assert all(load_image(f) is not None for f in result.files)
    assert (out / "index.csv").is_file()


def test_non_ascii_input_path(sample_video, tmp_path):
    video = tmp_path / "gravação média.mp4"
    shutil.copyfile(sample_video, video)
    result = extract_frames(video, tmp_path / "out", every_seconds=2)
    assert result.frames_saved == 3


@pytest.mark.parametrize("kwargs, message", [
    ({"every_seconds": 1, "every_frames": 5}, "not both"),
    ({"every_seconds": 0}, "every_seconds"),
    ({"every_seconds": float("nan")}, "every_seconds"),
    ({"every_seconds": float("inf")}, "every_seconds"),
    ({"every_frames": 0}, "every_frames"),
    ({"jpeg_quality": 101}, "jpeg_quality"),
    ({"max_frames": 0}, "max_frames"),
    ({"image_format": "bmp"}, "Unsupported format"),
    ({"start_seconds": -1}, "start_seconds"),
    ({"end_seconds": float("inf")}, "end_seconds"),
    ({"start_seconds": 3, "end_seconds": 3}, "greater than start"),
    ({"min_change": 101}, "min_change"),
    ({"start_seconds": 6}, "past the end"),
])
def test_invalid_arguments_raise(sample_video, tmp_path, kwargs, message):
    with pytest.raises(FrameExtractionError, match=message):
        extract_frames(sample_video, tmp_path / "out", **kwargs)


def test_missing_video_raises(tmp_path):
    with pytest.raises(FrameExtractionError, match="Video file not found"):
        extract_frames(tmp_path / "nothing.mp4", tmp_path / "out")


def test_unreadable_video_raises(tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"this is not a video")
    with pytest.raises(FrameExtractionError, match="could not open"):
        extract_frames(broken, tmp_path / "out")


def test_output_folder_that_cannot_be_created_raises(sample_video, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("occupied", encoding="utf-8")
    with pytest.raises(FrameExtractionError, match="Cannot create output directory"):
        extract_frames(sample_video, blocker / "out")


# ---- extract_frames_from_dir -------------------------------------------------------

def test_directory_mode_defaults_to_one_frame_every_three_seconds(videos_dir, tmp_path):
    results = extract_frames_from_dir(videos_dir, tmp_path / "out")
    assert [Path(r.video).name for r in results] == ["alpha.mp4", "beta.mp4"]
    assert [r.frames_saved for r in results] == [2, 2]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["alpha", "beta"]


def test_directory_mode_every_frames_overrides_the_default_interval(videos_dir, tmp_path):
    results = extract_frames_from_dir(videos_dir, tmp_path / "out", every_frames=20)
    assert [r.frames_saved for r in results] == [3, 3]


def test_directory_mode_errors(tmp_path):
    with pytest.raises(FrameExtractionError, match="not found"):
        extract_frames_from_dir(tmp_path / "missing", tmp_path / "out")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FrameExtractionError, match="No .mp4 files"):
        extract_frames_from_dir(tmp_path / "empty", tmp_path / "out")
