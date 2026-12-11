"""Input, environment and release-source fingerprints."""

from __future__ import annotations

import hashlib
from importlib.metadata import version
from pathlib import Path
import platform


SOURCE_FILES = (
    "__init__.py", "data.py", "evidence.py", "features.py", "metrics.py",
    "model.py", "provenance.py", "submission.py",
)


def file_identity(path: Path) -> dict:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    path = Path(path)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        **{name: version(name) for name in ("numpy", "pandas", "catboost")},
    }


def source_identity() -> str:
    """Hash only modules used by the final release, in a stable order."""
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in SOURCE_FILES:
        path = root / name
        digest.update(name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()
