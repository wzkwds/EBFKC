"""Shared helpers for recording the checkout and publishing experiment results."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path


def git_revision() -> str | None:
    """Record the checkout once per batch when running from a Git repository."""
    try:
        return subprocess.check_output(
            ["git", "describe", "--always", "--dirty"], cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_json(path: Path, data: dict, *, default=None) -> None:
    """Publish a complete JSON document, including during batch status updates."""
    temporary = path.with_suffix(".json.tmp")
    try:
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False, default=default) + "\n", encoding="utf-8")
        try:
            temporary.replace(path)
        except PermissionError:
            # Windows readers can briefly hold the previous manifest open.
            time.sleep(0.05)
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
