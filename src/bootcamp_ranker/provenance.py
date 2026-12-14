"""Контрольные отпечатки и безопасная публикация каталогов артефактов."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import platform
import tempfile


INFERENCE_SOURCE_FILES = (
    "context_features.py", "data.py", "features.py", "model.py", "peer_features.py",
    "pipeline.py", "provenance.py", "text_features.py",
)
SOURCE_FILES = (
    "__init__.py", "__main__.py", "_official_packer.py", "cli.py",
    "context_features.py", "data.py", "evidence.py", "features.py", "metrics.py",
    "model.py", "peer_features.py", "pipeline.py", "provenance.py",
    "resources.py", "submission.py", "text_features.py", "verification.py",
)


def file_identity(path: Path) -> dict:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        **{name: version(name) for name in ("numpy", "pandas", "catboost")},
    }


def source_identity(names=SOURCE_FILES) -> str:
    """Вычислить хеш выбранных модулей релиза в стабильном порядке."""
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in names:
        path = root / name
        digest.update(name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


@contextmanager
def staging_directory(path):
    """Опубликовать каталог только после успешного завершения работы."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{path.name}.tmp-", dir=path.parent) as temporary:
        staging = Path(temporary) / "run"
        yield staging
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")
        staging.replace(path)


@contextmanager
def staging_file(path):
    """Записать файл во временное имя и атомарно опубликовать без перезаписи."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=path.parent)
    os.close(descriptor)
    staging = Path(temporary)
    try:
        yield staging
        # Hard link атомарно создаёт целевое имя и отказывается заменять существующее.
        os.link(staging, path)
    finally:
        staging.unlink(missing_ok=True)
