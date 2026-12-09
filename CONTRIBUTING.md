# Contributing

Bug reports and pull requests are welcome.

## Set up

Use Python 3.10 or later.

```shell
git clone https://github.com/ram-ai-wq/ai-frame-extractor.git
cd ai-frame-extractor
python -m venv .venv
```

Activate the environment (`.\.venv\Scripts\Activate.ps1` on Windows PowerShell, `source .venv/bin/activate` on macOS and Linux), then install the project with the development tools:

```shell
python -m pip install -e ".[dev]"
```

## Before opening a pull request

```shell
ruff check .
python -m pytest
```

Both must pass. GitHub Actions runs the same checks on Linux, macOS, and Windows with Python 3.10 to 3.14.

## Project layout

| Path | Role |
|---|---|
| `src/frame_extractor/core.py` | Frame extraction engine. It has no CLI or MCP dependencies. |
| `src/frame_extractor/contact_sheet.py` | Contact sheets built from saved frames. |
| `src/frame_extractor/paths.py` | Default output folders in each operating system's user directories. |
| `src/frame_extractor/cli.py` | `frame-extractor` command. |
| `src/frame_extractor/azure_devops.py` | `ado-frames` command: downloads Work Item attachments, then extracts frames. |
| `src/frame_extractor/mcp_server.py` | MCP server that exposes `extract_video_frames`. |
| `src/frame_extractor/transcribe.py` | `video-transcribe` command (optional `faster-whisper`). |
| `tests/` | pytest suite. `clips.py` builds the synthetic videos. |

Keep the logic in the core and let the command line, MCP, and Azure DevOps modules adapt it.

## Dependencies

`pyproject.toml` is the only place where dependencies are declared; `requirements.txt` only installs the project. When code imports a new third-party package, declare it in `dependencies` or in an extra in the same change. `tests/test_packaging.py` fails when the imports in `src/` and the declared dependencies disagree, in either direction. Packages that belong to an optional feature, such as `faster-whisper`, go in an extra and are imported inside the function that needs them.

## Tests

- Build test videos with `tests/clips.py`. Do not commit sample videos.
- Do not use the network or real Azure DevOps credentials. Fake the HTTP session as `tests/test_azure_devops.py` does.
- Do not download models. The transcription tests use a fake model.

## Pull requests

- Keep changes focused, and add or update tests for the behavior you change.
- Update `README.md` and add an entry under `[Unreleased]` in `CHANGELOG.md` when behavior changes.
- Fix import-order findings with `ruff check . --fix`. The line length is 120.

## Reporting a bug

Use the [bug report form](https://github.com/ram-ai-wq/ai-frame-extractor/issues/new?template=bug_report.yml). Include the full traceback, the output of `frame-extractor --version`, your Python version and operating system, and the output of `pip list`.
