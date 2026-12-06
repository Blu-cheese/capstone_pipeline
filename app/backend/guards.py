"""
Write guards for new and reprocessed meetings (TRACK_A_UI_FINAL.md run 1,
Phase 2 items 2 and 6). Pure functions over config, so the job runner, the
CLI wrapper and the tests all apply the same rules.

1. A meeting's files go to results/track_a/meetings/<id>/, never to output/
   or anything else the frozen numbers are computed from.
2. On the measured graph, a frozen meeting id (meeting_001 to meeting_005) can
   never be written, replaced or not. On the demo copy it can, but only with
   replace=True. Any other existing meeting id also needs replace=True.
"""
import re
from pathlib import Path
from typing import Iterable, Optional

from . import config

MEETING_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class WriteRefused(Exception):
    """A write that would touch the frozen numbers or clobber a meeting."""

    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code            # "frozen_meeting", "exists", "bad_id", "frozen_path"


def check_meeting_id(meeting_id: str) -> str:
    if not isinstance(meeting_id, str) or not MEETING_ID.match(meeting_id):
        raise WriteRefused(
            f"meeting name {meeting_id!r} is not allowed: use lower-case letters, digits, "
            f"'_' or '-', at most 64 characters", "bad_id")
    return meeting_id


def check_meeting_write(meeting_id: str, replace: bool, existing: Iterable[str] = (),
                        uri: Optional[str] = None, name: Optional[str] = None) -> None:
    """Raise WriteRefused unless writing `meeting_id` to the live graph is allowed."""
    check_meeting_id(meeting_id)
    if meeting_id in config.FROZEN_MEETINGS and config.is_measured_graph(uri, name):
        raise WriteRefused(
            f"{meeting_id} is one of the 5 frozen meetings and the live graph is the measured "
            f"one ({config.GRAPH_NAME if name is None else name}, "
            f"{config.NEO4J_URI if uri is None else uri}). Frozen meetings can only be "
            f"replaced on the demo copy.", "frozen_meeting")
    if meeting_id in set(existing) and not replace:
        raise WriteRefused(
            f"{meeting_id} already exists. Tick 'Replace the existing meeting with this name' "
            f"to replace it.", "exists")


def meeting_dir(meeting_id: str) -> Path:
    """Where a new or reprocessed meeting's files go: results/track_a/meetings/<id>/."""
    d = (config.MEETINGS_DIR / check_meeting_id(meeting_id)).resolve()
    check_output_path(d)
    return d


def check_output_path(path) -> Path:
    """Refuse any path inside output/ or equal to / inside another frozen input."""
    p = Path(path).resolve()
    for frozen in config.FROZEN_OUTPUT_PATHS:
        f = Path(frozen).resolve()
        if p == f or f in p.parents or (f.is_dir() and p == f):
            raise WriteRefused(
                f"{p} is part of the frozen graph's files ({f}); new and reprocessed meetings "
                f"write to {config.MEETINGS_DIR}/<meeting_id>/ instead", "frozen_path")
    return p
