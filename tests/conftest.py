"""Shared fixtures."""
from __future__ import annotations

import shutil
from pathlib import Path

import platformdirs
import pytest

from clips import sample_levels, write_video


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """6 s, 10 fps, 160x96 mp4 whose gray level jumps every second (read-only: copy it before modifying)."""
    return write_video(tmp_path_factory.mktemp("media") / "sample.mp4", sample_levels())


@pytest.fixture
def videos_dir(sample_video: Path, tmp_path: Path) -> Path:
    """A folder with two .mp4 files and one file that must be ignored."""
    folder = tmp_path / "videos"
    folder.mkdir()
    shutil.copyfile(sample_video, folder / "alpha.mp4")
    shutil.copyfile(sample_video, folder / "beta.mp4")
    (folder / "notes.txt").write_text("not a video", encoding="utf-8")
    return folder


@pytest.fixture
def user_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the OS user folders (Pictures, Downloads, Documents) into ``tmp_path / "home"``."""
    home = tmp_path / "home"
    monkeypatch.setattr(platformdirs, "user_pictures_dir", lambda: str(home / "Pictures"))
    monkeypatch.setattr(platformdirs, "user_downloads_dir", lambda: str(home / "Downloads"))
    monkeypatch.setattr(platformdirs, "user_documents_dir", lambda: str(home / "Documents"))
    return home
