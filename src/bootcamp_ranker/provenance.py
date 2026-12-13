"""Контрольные отпечатки входных данных, окружения и исходников релиза."""

from __future__ import annotations

import hashlib
from importlib.metadata import version
from pathlib import Path
import platform


SOURCE_FILES = (
    "__init__.py", "__main__.py", "_official_packer.py", "cli.py",
    "context_features.py", "data.py", "evidence.py", "features.py", "metrics.py",
    "model.py", "peer_features.py", "pipeline.py", "provenance.py",
    "resources.py", "submission.py", "text_features.py", "verification.py",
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
    """Вычислить хеш только модулей финального релиза в стабильном порядке."""
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in SOURCE_FILES:
        path = root / name
        digest.update(name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()
