"""Recent source faces: the last photos picked as the source, shown as
thumbnails under the source image to switch with one click, or with keys
1-9 in the Live preview (Alt+1-9 in the main window).

The order is the order in which photos were first picked, newest first, and
picking one again doesn't move it, so a key keeps meaning the same face while
you switch back and forth during a call.
"""
import os
from typing import Iterable, List

MAX_RECENT = 9


def _key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def add_recent(recent: Iterable[str], path: str) -> List[str]:
    """``path`` added at the front unless it is already in the list; the
    oldest drops off past MAX_RECENT."""
    recent = list(recent)
    if any(_key(p) == _key(path) for p in recent):
        return recent
    return [os.path.abspath(path)] + recent[:MAX_RECENT - 1]


def remove_recent(recent: Iterable[str], path: str) -> List[str]:
    return [p for p in recent if _key(p) != _key(path)]


def existing(recent: Iterable) -> List[str]:
    """The entries that are still image files on disk (saved settings may
    hold anything)."""
    return [p for p in recent if isinstance(p, str) and os.path.isfile(p)]


def same_file(a: str, b: str) -> bool:
    return bool(a) and bool(b) and _key(a) == _key(b)
