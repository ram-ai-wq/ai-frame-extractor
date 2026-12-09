# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Automated test suite (pytest) covering frame extraction, contact sheets, the CLI, default output folders, the MCP tool, Azure DevOps downloads, transcription, and packaging. It generates short synthetic videos, so it needs no sample files, network access, or credentials.
- GitHub Actions workflow that runs ruff and the tests on Linux, macOS, and Windows with Python 3.10 to 3.14, builds the sdist and wheel, and runs the wheel from a clean environment.
- `--version` option on `frame-extractor`, `ado-frames`, and `video-transcribe`, and `frame_extractor.__version__`.
- Optional dependency groups: `transcribe` (faster-whisper), `ffmpeg` (imageio-ffmpeg), and `dev` (pytest, ruff).
- `MANIFEST.in` so the source distribution includes `tests/clips.py`, `tests/conftest.py`, `requirements.txt`, `CHANGELOG.md`, and `CONTRIBUTING.md`.
- Package metadata (license, authors, classifiers, project URLs), a bug report issue template, Dependabot updates for GitHub Actions, `.gitattributes`, `CONTRIBUTING.md`, and this changelog.

### Changed

- Renamed the PyPI distribution package to `ai-frame-extractor` (keeping the `frame_extractor` import path and CLI commands unchanged) and updated README links to absolute URLs for PyPI rendering.
- `requirements.txt` now installs the project (`-e .`), so `pyproject.toml` is the only list of dependencies instead of a second copy that can drift.
- A packaging test compares every third-party import in `src/` with the declared dependencies and fails on undeclared or unused ones. A clean install of the declared dependencies extracts frames and builds contact sheets; Pillow is not used and is not required.
- The README documents the installation extras, the default sampling behavior, development, and troubleshooting (including `No module named 'PIL'`).
- The `--every-seconds` help text states the defaults for a single video and for a folder.

### Fixed

- The README said the CLI samples every three seconds by default. That applies to folders only; a single video saves every frame unless `--every-seconds` or `--every-frames` is given.
- Lint findings reported by ruff: `zip()` without `strict=`, exception chaining in `parse_time`, an unused import, import order, and long lines.

## [1.0.0] - 2026-10-30

Initial release: frame extraction CLI, contact sheets, Azure DevOps Work Item downloads, MCP server, and audio transcription.
