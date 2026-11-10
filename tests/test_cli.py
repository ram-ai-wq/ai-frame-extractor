"""Command line interface: exit codes, defaults per mode and output layout."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

import frame_extractor
from frame_extractor import cli
from frame_extractor.core import FrameExtractionError


def run(capsys, *argv) -> tuple[int, str, str]:
    code = cli.main([str(a) for a in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def names(folder: Path, pattern: str = "*.jpg") -> list[str]:
    return sorted(p.name for p in folder.glob(pattern))


def test_single_video(sample_video, tmp_path, capsys):
    out = tmp_path / "frames"
    code, stdout, _ = run(capsys, sample_video, "-o", out, "-s", 2)
    assert code == 0
    assert f"Saved 3 frames to {out}" in stdout
    assert names(out) == ["frame_000000.jpg", "frame_000020.jpg", "frame_000040.jpg"]
    assert (out / "index.csv").is_file()


def test_single_video_without_interval_saves_every_frame(sample_video, tmp_path, capsys):
    out = tmp_path / "frames"
    code, stdout, _ = run(capsys, sample_video, "-o", out)
    assert code == 0
    assert "Saved 60 frames" in stdout


def test_default_output_folder_is_under_pictures(sample_video, user_dirs, capsys):
    code, _, _ = run(capsys, sample_video, "-s", 3)
    assert code == 0
    assert names(user_dirs / "Pictures" / "frame-extractor" / "sample") == ["frame_000000.jpg", "frame_000030.jpg"]


def test_window_timestamps_and_no_index(sample_video, tmp_path, capsys):
    out = tmp_path / "frames"
    code, _, _ = run(capsys, sample_video, "-o", out, "-s", 1, "--start", "0:02", "--end", 4,
                     "--timestamps", "--no-index")
    assert code == 0
    files = names(out)
    assert len(files) == 3
    assert all(re.fullmatch(r"frame_0000\d0_\d\d-\d\d-\d\d\.jpg", f) for f in files)
    assert not (out / "index.csv").exists()


def test_min_change_is_reported(sample_video, tmp_path, capsys):
    code, stdout, _ = run(capsys, sample_video, "-o", tmp_path / "f", "-n", 5, "--min-change", 10)
    assert code == 0
    assert "Saved 6 frames" in stdout
    assert "6 unchanged dropped" in stdout


def test_contact_sheets(sample_video, tmp_path, capsys):
    out = tmp_path / "frames"
    code, stdout, _ = run(capsys, sample_video, "-o", out, "-s", 1, "--contact-sheet",
                          "--sheet-grid", "2x1", "--sheet-width", 80)
    assert code == 0
    assert "Built 3 contact sheets (2x1)" in stdout
    assert len(names(out / "contact-sheets")) == 3


def test_contact_sheets_in_a_custom_folder(sample_video, tmp_path, capsys):
    sheets = tmp_path / "review"
    code, stdout, _ = run(capsys, sample_video, "-o", tmp_path / "frames", "-s", 3, "--contact-sheet",
                          "--sheet-dir", sheets, "--sheet-width", 80)
    assert code == 0
    assert "Built 1 contact sheet (3x3)" in stdout
    assert len(names(sheets)) == 1


def test_directory_mode_defaults_to_one_frame_every_three_seconds(videos_dir, tmp_path, capsys):
    out = tmp_path / "frames"
    code, stdout, _ = run(capsys, videos_dir, "-o", out)
    assert code == 0
    assert "[OK] alpha.mp4 -> 2 frames" in stdout
    assert "Batch complete: 2 videos, 4 total frames saved." in stdout
    assert names(out / "beta") == ["frame_000000.jpg", "frame_000030.jpg"]


def test_directory_mode_with_every_frames(videos_dir, tmp_path, capsys):
    code, stdout, _ = run(capsys, videos_dir, "-o", tmp_path / "frames", "-n", 20)
    assert code == 0
    assert "Batch complete: 2 videos, 6 total frames saved." in stdout


def test_directory_mode_contact_sheets_go_next_to_each_video_folder(videos_dir, tmp_path, capsys):
    out = tmp_path / "frames"
    code, _, _ = run(capsys, videos_dir, "-o", out, "--contact-sheet", "--sheet-width", 80)
    assert code == 0
    assert len(names(out / "alpha" / "contact-sheets")) == 1
    assert len(names(out / "beta" / "contact-sheets")) == 1


def test_directory_mode_default_output_is_under_pictures(videos_dir, user_dirs, capsys):
    code, _, _ = run(capsys, videos_dir)
    assert code == 0
    assert (user_dirs / "Pictures" / "frame-extractor" / "alpha" / "index.csv").is_file()


@pytest.mark.parametrize("argv, message", [
    (["missing.mp4"], "Video file not found"),
    (["{video}", "-q", "101"], "jpeg_quality"),
    (["{video}", "--start", "5", "--end", "2"], "greater than start"),
    (["{video}", "--contact-sheet", "--sheet-width", "10"], "thumb_width"),
])
def test_errors_return_exit_code_1(sample_video, tmp_path, capsys, argv, message):
    args = [str(sample_video) if a == "{video}" else a for a in argv]
    code, _, stderr = run(capsys, *args, "-o", tmp_path / "frames")
    assert code == 1
    assert message in stderr


def test_directory_mode_errors_return_exit_code_1(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    code, _, stderr = run(capsys, tmp_path / "empty", "-o", tmp_path / "frames")
    assert code == 1
    assert "No .mp4 files" in stderr


@pytest.mark.parametrize("target", ["extract_frames", "extract_frames_from_dir"])
def test_keyboard_interrupt_returns_130(sample_video, videos_dir, tmp_path, monkeypatch, capsys, target):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, target, interrupt)
    source = sample_video if target == "extract_frames" else videos_dir
    code, _, stderr = run(capsys, source, "-o", tmp_path / "frames")
    assert code == 130
    assert "Interrupted" in stderr


def test_library_errors_are_reported_without_a_traceback(sample_video, tmp_path, monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise FrameExtractionError("disk on fire")

    monkeypatch.setattr(cli, "extract_frames", fail)
    code, _, stderr = run(capsys, sample_video, "-o", tmp_path / "frames")
    assert (code, stderr.strip().splitlines()[-1]) == (1, "Error: disk on fire")


@pytest.mark.parametrize("argv", [
    ["video.mp4", "-s", "1", "-n", "5"],
    ["video.mp4", "--sheet-grid", "bad"],
    ["video.mp4", "--start", "abc"],
    ["video.mp4", "-f", "gif"],
    [],
])
def test_invalid_command_lines_exit_with_usage_error(argv, capsys):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(argv)
    assert excinfo.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--version"])
    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip() == f"frame-extractor {frame_extractor.__version__}"
