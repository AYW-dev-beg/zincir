"""Hazır araçlar (depo). Buraya eklenen her @tool işlevi adıyla kullanılabilir; başka bir yere kayıt gerekmez:

    s = new_session(tools=["current_time", "read_file"])

Adı verilmeyen araç modele tanıtılmaz. Docstring modele gider: kısa ve İngilizce tutun. Riskli araca @tool(approve=True),
dışarıdan metin getirene @tool(untrusted_output=True) yazın. Çalıştırma, onay ve şema tool_runner.py'dedir.
"""
from __future__ import annotations

import fnmatch
import itertools
import os
from datetime import datetime

from .i18n import t
from .tool_runner import tool, tool_settings

MAX_FILE_BYTES = 10_000_000
MAX_LISTED = 500


@tool
def current_time() -> str:
    """Returns the current local date, time, UTC offset and weekday."""
    now = datetime.now().astimezone()
    return f"{now.isoformat(timespec='seconds')} ({now:%A})"


def _root() -> str:
    folder = tool_settings().folder
    if not folder:
        raise ValueError(t("tool.no_folder"))
    return os.path.realpath(os.path.expanduser(folder))


def _inside(path: str) -> str:
    """Klasör içindeki gerçek yol. Dışarı çıkan (.., mutlak yol, bağlantı) ve gizli (.env, .git) yollar reddedilir."""
    root = _root()
    full = os.path.realpath(os.path.join(root, path))
    relative = os.path.relpath(full, root) if os.path.splitdrive(full)[0] == os.path.splitdrive(root)[0] else ".."
    if relative != "." and any(part.startswith(".") for part in relative.split(os.sep)):
        raise PermissionError(t("tool.outside_folder", path=path))
    return full


@tool
def list_files(pattern: str = "*") -> list[str]:
    """Lists files in the shared folder, including subfolders. pattern filters by path, e.g. "*.md"."""
    root, found = _root(), []
    for current, folders, files in os.walk(root):
        folders[:] = sorted(f for f in folders if not f.startswith("."))
        for name in sorted(files):
            relative = os.path.relpath(os.path.join(current, name), root).replace(os.sep, "/")
            if not name.startswith(".") and fnmatch.fnmatch(relative, pattern):
                found.append(relative)
                if len(found) == MAX_LISTED:
                    return found
    return found


@tool
def read_file(path: str, start_line: int = 1, max_lines: int = 400) -> str:
    """Reads a text file from the shared folder. Use start_line to continue reading a long file."""
    full = _inside(path)
    if os.path.getsize(full) > MAX_FILE_BYTES:
        raise ValueError(t("tool.file_too_big", path=path))
    first = max(start_line, 1) - 1
    with open(full, encoding="utf-8", errors="replace") as file:
        text = "".join(itertools.islice(file, first, first + max(max_lines, 1)))
    if "\0" in text:
        raise ValueError(t("tool.not_text", path=path))
    return text
