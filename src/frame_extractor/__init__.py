from importlib.metadata import PackageNotFoundError, version

from .contact_sheet import build_contact_sheets
from .core import (
    ExtractionResult,
    FrameExtractionError,
    FrameInfo,
    change_score,
    extract_frames,
    format_timestamp,
    parse_timestamp,
    read_index,
)

try:
    __version__ = version("ai-frame-extractor")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "extract_frames",
    "ExtractionResult",
    "FrameExtractionError",
    "FrameInfo",
    "build_contact_sheets",
    "change_score",
    "format_timestamp",
    "parse_timestamp",
    "read_index",
]
