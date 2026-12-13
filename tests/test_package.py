"""Проверяет границы, хеши и воспроизводимость публичного пакета исходников."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile


_path = Path(__file__).resolve().parents[1] / "scripts/package_solution.py"
_spec = importlib.util.spec_from_file_location("package_solution", _path)
package = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(package)


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "project"
        self.root.mkdir()
        for relative in package.FIXED_FILES:
            self.write(relative, b"required source\n")
        self.write("src/bootcamp_ranker/main.py", b"print('source')\n")
        self.write("tests/test_example.py", b"# a test\n")

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, relative, payload):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path

    def test_only_allowlisted_sources_enter_archive(self):
        excluded = [
            "reports/old_variants.json", "reports/old_evaluation.json", "experiments/old_private.py",
            ".env", ".venv/secret.txt", ".tools/uv.exe", "private.py", "private.json",
            "materials/reference/book.pdf", "artifacts/model.cbm", "reports/raw.csv",
            "src/bootcamp_ranker/__pycache__/main.pyc", "src/bootcamp_ranker/nested/private.py",
            "src/bootcamp_ranker.egg-info/PKG-INFO", "tests/private.txt",
            (package.DATA_DIRECTORY / "train.csv.gz").as_posix(),
            (package.DATA_DIRECTORY / "test.csv.gz").as_posix(),
            (package.DATA_DIRECTORY / "sample_submission.csv").as_posix(),
        ]
        for name in excluded:
            self.write(name, b"EXCLUDED-SENTINEL")
        result = package.build_bundle(self.root)
        with zipfile.ZipFile(result["output"]) as archive:
            names = archive.namelist()
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(names, sorted(names))
            self.assertTrue(set(excluded).isdisjoint(names))
            for name in names:
                path = PurePosixPath(name)
                self.assertFalse(path.is_absolute())
                self.assertNotIn("..", path.parts)
                self.assertNotIn(b"EXCLUDED-SENTINEL", archive.read(name))
            self.assertIn("README_RUN.txt", names)
            self.assertIn("MANIFEST.json", names)
            self.assertIn("docs/methodology.md", names)
            self.assertEqual(set(names) - {"README_RUN.txt", "MANIFEST.json"},
                             {path.as_posix() for path in package.FIXED_FILES})

    def test_manifest_hashes_match_every_other_member(self):
        result = package.build_bundle(self.root)
        with zipfile.ZipFile(result["output"]) as archive:
            manifest = json.loads(archive.read("MANIFEST.json"))
            self.assertEqual(set(manifest["files"]), set(archive.namelist()) - {"MANIFEST.json"})
            for name, expected in manifest["files"].items():
                payload = archive.read(name)
                self.assertEqual(expected["bytes"], len(payload))
                self.assertEqual(expected["sha256"], hashlib.sha256(payload).hexdigest())

    def test_identical_sources_produce_identical_bytes_and_existing_output_is_preserved(self):
        first = self.root / "dist/first.zip"
        second = self.root / "dist/second.zip"
        a = package.build_bundle(self.root, first)
        b = package.build_bundle(self.root, second)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertEqual(a["sha256"], b["sha256"])
        before = first.read_bytes()
        with self.assertRaises(FileExistsError):
            package.build_bundle(self.root, first)
        self.assertEqual(first.read_bytes(), before)
        with zipfile.ZipFile(first) as archive:
            self.assertTrue(all(info.date_time == package.ZIP_TIMESTAMP for info in archive.infolist()))

    def test_missing_required_source_fails_without_output(self):
        (self.root / "pyproject.toml").unlink()
        with self.assertRaises(FileNotFoundError):
            package.build_bundle(self.root)
        self.assertFalse((self.root / "dist/bootcamp-solution.zip").exists())

    def test_only_explicitly_named_verifier_is_included(self):
        self.write("src/bootcamp_ranker/verification.py", b"# independent verifier\n")
        self.write("scripts/light_check.py", b"# bounded local validation\n")
        self.write("docs/methodology.md", b"# study notes\n")
        self.write("scripts/private_script.py", b"EXCLUDED-SENTINEL")
        result = package.build_bundle(self.root)
        with zipfile.ZipFile(result["output"]) as archive:
            self.assertIn("src/bootcamp_ranker/verification.py", archive.namelist())
            self.assertNotIn("scripts/light_check.py", archive.namelist())
            self.assertIn("docs/methodology.md", archive.namelist())
            self.assertNotIn("scripts/private_script.py", archive.namelist())

    def test_requirements_match_uv_lock(self):
        project = Path(__file__).resolve().parents[1]
        lock = tomllib.loads((project / "uv.lock").read_text(encoding="utf-8"))
        expected = {package["name"]: package["version"] for package in lock["package"]
                    if package["name"] != "bootcamp-ranker"}
        actual = dict(line.split("==", 1) for line in
                      (project / "requirements.txt").read_text(encoding="utf-8").splitlines()
                      if line and not line.startswith("#"))
        self.assertEqual(actual, expected)

    def test_real_repository_archive_imports_outside_checkout(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "solution.zip"
            package.build_bundle(project, archive_path)
            extracted = root / "extracted"
            with zipfile.ZipFile(archive_path) as archive:
                archive.extractall(extracted)
            code = (
                "import sys; sys.path.insert(0, " + repr(str(extracted / "src")) + "); "
                "from bootcamp_ranker.pipeline import DEFAULT_CONFIG, read_json; "
                "from bootcamp_ranker.provenance import source_identity; "
                "c=read_json(DEFAULT_CONFIG); assert c['format']=='ranker-config-3'; "
                "assert c['feature_count']==96; assert c['source_sha256']==source_identity(); "
                "print('archive import and fingerprints: OK')"
            )
            environment = os.environ.copy()
            environment.pop("PYTHONPATH", None)
            result = subprocess.run([sys.executable, "-c", code], cwd=root, env=environment,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
