"""File checks for released assets and saved experiment data."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def release_manifest() -> dict:
    """Identities of released files and their original sources, separate from run settings."""
    return json.loads((ROOT / "assets" / "manifest.json").read_text(encoding="utf-8"))


def verify_release_asset(path: Path) -> None:
    """Only files at their published paths have a fixed release identity."""
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        return
    for name, asset in release_manifest()["files"].items():
        if path == ROOT / name and file_sha256(path) != asset["sha256"]:
            raise ValueError(f"{name} differs from the released file. Use a separate path for custom weights.")
