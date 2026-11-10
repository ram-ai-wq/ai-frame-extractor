"""MCP server: the extraction tool and its registration."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from frame_extractor.mcp_server import extract_video_frames, mcp


def test_tool_extracts_frames(sample_video, tmp_path):
    out = tmp_path / "frames"
    result = extract_video_frames(str(sample_video), output_dir=str(out), every_seconds=2)
    assert result["frames_saved"] == 3
    assert result["output_dir"] == str(out)
    assert [Path(f).name for f in result["files"]] == ["frame_000000.jpg", "frame_000020.jpg", "frame_000040.jpg"]
    assert len(result["timestamps"]) == 3
    assert result["index_file"] == str(out / "index.csv")
    assert result["contact_sheets"] == []


def test_tool_caps_the_number_of_frames(sample_video, tmp_path):
    result = extract_video_frames(str(sample_video), output_dir=str(tmp_path / "f"), max_frames=5)
    assert result["frames_saved"] == 5


def test_tool_builds_contact_sheets(sample_video, tmp_path):
    result = extract_video_frames(str(sample_video), output_dir=str(tmp_path / "f"), every_seconds=1,
                                  contact_sheet=True, sheet_grid="2x2")
    assert len(result["contact_sheets"]) == 2
    assert all(Path(sheet).is_file() for sheet in result["contact_sheets"])


def test_tool_uses_the_pictures_folder_by_default(sample_video, user_dirs):
    result = extract_video_frames(str(sample_video), every_seconds=3)
    assert result["output_dir"] == str(user_dirs / "Pictures" / "frame-extractor" / "sample")


@pytest.mark.parametrize("kwargs, message", [
    ({"video_path": "missing.mp4"}, "Video file not found"),
    ({"every_seconds": -1}, "every_seconds"),
    ({"sheet_grid": "bad"}, "invalid grid"),
])
def test_tool_errors_reach_the_client_as_value_errors(sample_video, tmp_path, kwargs, message):
    arguments = {"video_path": str(sample_video), "output_dir": str(tmp_path / "f"), **kwargs}
    with pytest.raises(ValueError, match=message):
        extract_video_frames(**arguments)


def test_tool_is_registered_with_its_schema():
    tools = {tool.name: tool for tool in asyncio.run(mcp.list_tools())}
    assert "extract_video_frames" in tools
    schema = tools["extract_video_frames"].inputSchema
    assert schema["required"] == ["video_path"]
    assert {"every_seconds", "every_frames", "min_change", "contact_sheet"} <= set(schema["properties"])
