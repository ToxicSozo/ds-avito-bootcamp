"""Build a small, reproducible source archive for the organizers.

Only explicitly selected source/documentation files enter the archive.  Data,
models, credentials, the local environment, and downloaded course books never
enter through recursive directory inclusion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_DIRECTORY = Path("materials") / "DS Bootcamp Classic ML + LLM 27w1"
FIXED_FILES = tuple(Path(name) for name in (
    "pyproject.toml", "uv.lock", "README.md", ".gitignore", ".gitattributes",
    ".github/workflows/tests.yml", "scripts/package_solution.py", "scripts/verify_submission.py",
    "experiments/__init__.py", "experiments/common.py", "experiments/capacity.py",
    "experiments/peer_search.py",
    "src/bootcamp_ranker/__init__.py", "src/bootcamp_ranker/data.py",
    "src/bootcamp_ranker/evidence.py", "src/bootcamp_ranker/features.py",
    "src/bootcamp_ranker/metrics.py", "src/bootcamp_ranker/model.py",
    "src/bootcamp_ranker/provenance.py", "src/bootcamp_ranker/submission.py",
    "src/bootcamp_pipeline/__init__.py", "src/bootcamp_pipeline/__main__.py",
    "src/bootcamp_pipeline/context_features.py", "src/bootcamp_pipeline/lexical_release.py",
    "src/bootcamp_pipeline/model.json", "src/bootcamp_pipeline/peer_features.py",
    "src/bootcamp_pipeline/text_features.py", "src/bootcamp_pipeline/verification.py",
    "src/bootcamp_runtime/__init__.py", "src/bootcamp_runtime/resources.py",
    "tests/test_data.py", "tests/test_features.py", "tests/test_metrics.py",
    "tests/test_text_features.py", "tests/test_pipeline.py", "tests/test_lexical_release.py",
    "tests/test_verify_submission.py", "tests/test_package.py", "tests/test_peer_features.py",
    "docs/architecture.md", "docs/methodology.md", "docs/reproduce.md",
    "docs/capacity_experiment.md", "docs/review_20261211.md", "docs/assets/header.svg",
    "reports/external_evaluation.json", "reports/capacity_20261211.json",
    "reports/peers_20261211.json", "reports/review_20261211.json", "reports/final_run_96.json",
    OFFICIAL_DIRECTORY / "pack_submission.py",
))
ZIP_TIMESTAMP = (2000, 1, 1, 0, 0, 0)
RUN_INSTRUCTIONS = """РАНЖИРОВАНИЕ ОБЪЯВЛЕНИЙ

1. Распакуйте архив. Нужен Python 3.12.
2. Выполните uv sync --locked --python 3.12
   Альтернатива: python -m pip install -e .
3. Выполните python -m unittest discover -s tests -v
4. Добавьте официальные train.csv.gz, test.csv.gz, sample_submission.csv
   в materials/DS Bootcamp Classic ML + LLM 27w1/.
5. Команды обучения, прогноза и проверки: README.md, раздел «Запуск».
   Дополнительные параметры: docs/reproduce.md.

Данные и модели не включены. Официальный упаковщик включён.
MANIFEST.json содержит SHA-256 и размер каждого другого файла архива.
В отчётах абсолютные пути проекта заменены на <PROJECT_ROOT>/...;
метрики и контрольные суммы сохранены.
"""


def _portable_reports(value, root: Path):
    """Remove machine-specific project paths while preserving the evidence."""
    if isinstance(value, dict):
        return {key: _portable_reports(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable_reports(item, root) for item in value]
    if isinstance(value, str):
        variants = (str(root), root.as_posix())
        for prefix in variants:
            if value == prefix:
                return "<PROJECT_ROOT>"
            for separator in ("\\", "/"):
                if value.startswith(prefix + separator):
                    return "<PROJECT_ROOT>/" + value[len(prefix) + 1:].replace("\\", "/")
    return value


def source_files(root: Path) -> list[Path]:
    """Return unique, direct allowlist files, rejecting escapes and symlinks."""
    root = root.resolve(strict=True)
    chosen = set(FIXED_FILES)
    for relative in chosen:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing required bundle source: {relative}")
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Bundle source must be a regular file inside the project: {relative}")
    return sorted(chosen, key=lambda path: path.as_posix())


def build_bundle(root: Path = PROJECT_ROOT, output: Path | None = None) -> dict:
    root = root.resolve(strict=True)
    output = root / "dist/bootcamp-solution.zip" if output is None else Path(output)
    files = {}
    for relative in source_files(root):
        name = relative.as_posix()
        payload = (root / relative).read_bytes()
        if name.startswith("reports/") and relative.suffix == ".json":
            value = json.loads(payload.decode("utf-8-sig"))
            payload = (json.dumps(_portable_reports(value, root), ensure_ascii=False,
                                  indent=2, allow_nan=False) + "\n").encode("utf-8")
        files[name] = payload
    files["README_RUN.txt"] = RUN_INSTRUCTIONS.encode("utf-8")
    manifest = {
        "format": "bootcamp-source-bundle-1",
        "hash_algorithm": "sha256",
        "report_path_normalization": "absolute project paths become <PROJECT_ROOT>/...",
        "manifest_self_hash": "omitted",
        "files": {name: {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
                  for name, payload in sorted(files.items())},
    }
    files["MANIFEST.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Refuse to silently replace a previously shared bundle.
    with output.open("xb") as handle:
        with zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name, payload in sorted(files.items()):
                info = zipfile.ZipInfo(name, date_time=ZIP_TIMESTAMP)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    result = {"output": str(output.resolve()), "files": len(files),
              "bytes": output.stat().st_size,
              "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = build_bundle(args.root, args.output)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
