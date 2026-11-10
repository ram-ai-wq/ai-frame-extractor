"""Default output folders follow the OS user directories."""
from __future__ import annotations

from pathlib import Path

from frame_extractor import paths


def test_default_folders_live_under_the_user_directories(user_dirs):
    assert paths.frames_root() == user_dirs / "Pictures" / "frame-extractor"
    assert paths.downloads_root() == user_dirs / "Downloads" / "frame-extractor"
    assert paths.transcripts_root() == user_dirs / "Documents" / "frame-extractor" / "transcripts"


def test_default_frames_dir_is_named_after_the_video(user_dirs):
    expected = user_dirs / "Pictures" / "frame-extractor" / "My Video.final"
    assert paths.default_frames_dir("/some/where/My Video.final.mp4") == expected
    assert paths.default_frames_dir(Path("clip.mov")).name == "clip"
