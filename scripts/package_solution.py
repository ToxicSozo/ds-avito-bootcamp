"""Собирает небольшой воспроизводимый архив исходного кода для организаторов.

В архив включаются только явно выбранные файлы исходного кода и документации. Данные,
модели, учётные данные и локальное окружение никогда не попадают
в архив через рекурсивное включение каталогов.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from bootcamp_ranker.provenance import staging_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = Path("data")
FIXED_FILES = tuple(Path(name) for name in (
    "pyproject.toml",
    "requirements.txt",
    "README.md",
    ".gitignore",
    ".gitattributes",
    ".github/workflows/tests.yml",
    "scripts/package_solution.py",
    "data/.gitkeep",
    "experiments/__init__.py",
    "experiments/common.py",
    "experiments/capacity.py",
    "experiments/peer_search.py",
    "src/bootcamp_ranker/__init__.py",
    "src/bootcamp_ranker/__main__.py",
    "src/bootcamp_ranker/_official_packer.py",
    "src/bootcamp_ranker/cli.py",
    "src/bootcamp_ranker/context_features.py",
    "src/bootcamp_ranker/data.py",
    "src/bootcamp_ranker/evidence.py",
    "src/bootcamp_ranker/features.py",
    "src/bootcamp_ranker/metrics.py",
    "src/bootcamp_ranker/model.py",
    "src/bootcamp_ranker/model.json",
    "src/bootcamp_ranker/peer_features.py",
    "src/bootcamp_ranker/pipeline.py",
    "src/bootcamp_ranker/provenance.py",
    "src/bootcamp_ranker/resources.py",
    "src/bootcamp_ranker/submission.py",
    "src/bootcamp_ranker/text_features.py",
    "src/bootcamp_ranker/verification.py",
    "tests/test_data.py",
    "tests/test_features.py",
    "tests/test_metrics.py",
    "tests/test_text_features.py",
    "tests/test_pipeline.py",
    "tests/test_release.py",
    "tests/test_verify_submission.py",
    "tests/test_package.py",
    "tests/test_peer_features.py",
    "docs/methodology.md",
    "docs/reproduce.md",
    "docs/assets/cover.svg",
    "docs/assets/pipeline.svg",
    "docs/assets/validation.svg",
    "docs/assets/ndcg.svg",
))
ZIP_TIMESTAMP = (2000, 1, 1, 0, 0, 0)
RUN_INSTRUCTIONS = """РАНЖИРОВАНИЕ ОБЪЯВЛЕНИЙ

1. Распакуйте архив. Нужен Python 3.12.
2. macOS/Linux: python3.12 -m venv .venv && source .venv/bin/activate
   Windows: создайте .venv и активируйте .venv\\Scripts\\Activate.ps1
3. Выполните python -m pip install -r requirements.txt
   Затем python -m pip install -e . --no-deps
4. Выполните python -m unittest discover -s tests -v
5. Добавьте train.csv.gz, test.csv.gz, sample_submission.csv
   в data/.
6. Команды: README.md, раздел «Запуск»; детали — docs/reproduce.md.

Данные и модели не включены. Официальный упаковщик включён.
MANIFEST.json содержит SHA-256 и размер каждого другого файла архива.
"""


def source_files(root: Path) -> list[Path]:
    """Возвращает уникальные файлы из списка разрешённых, отклоняя выходы за пределы проекта и символические ссылки."""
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
        files[name] = payload
    files["README_RUN.txt"] = RUN_INSTRUCTIONS.encode("utf-8")
    manifest = {
        "format": "bootcamp-source-bundle-1",
        "hash_algorithm": "sha256",
        "manifest_self_hash": "omitted",
        "files": {name: {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
                  for name, payload in sorted(files.items())},
    }
    files["MANIFEST.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    # Публикуем только полный ZIP и не заменяем ранее распространённый архив.
    with staging_file(output) as staging:
        with staging.open("wb") as handle:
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
