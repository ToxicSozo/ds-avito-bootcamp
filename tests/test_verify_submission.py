"""Фикстуры независимой проверки без импорта официального кодировщика и конвейера."""

import base64
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zlib

import numpy as np
import pandas as pd

from bootcamp_ranker.verification import index_dtype, main, verify_submission


class VerifySubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.csv = self.root / "submission.csv"
        self.packed = self.root / "packed.txt"
        self.keys = [("q", str(i)) for i in range(12)] + [("z", item) for item in ("b", "a", "c")]
        self.scores = {(search, item): (1 if search == "z" and item == "c" else 0)
                       for search, item in self.keys}
        self.write_inputs()
        self.write_payload()

    def tearDown(self):
        self.temporary.cleanup()

    def write_inputs(self):
        frame = pd.DataFrame(self.keys, columns=["search_id", "item_id"])
        frame.iloc[::-1].to_csv(self.data / "test.csv.gz", index=False)
        frame.sample(frac=1, random_state=19).assign(score=0).to_csv(
            self.data / "sample_submission.csv", index=False)
        frame["score"] = [self.scores[key] for key in self.keys]
        frame.sample(frac=1, random_state=41).to_csv(self.csv, index=False)

    def fixture_content(self, indices=None):
        groups = {}
        digest = hashlib.sha256()
        for search, item in sorted(self.keys):
            digest.update(f"{len(search)}:{search}{len(item)}:{item}".encode("utf-8"))
            groups.setdefault(search, []).append(item)
        if indices is None:
            indices = []
            for search, items in groups.items():
                ranked = sorted(items, key=lambda item: (-self.scores[(search, item)], item))[:10]
                indices.extend(items.index(item) for item in ranked)
        width = 1 if max(map(len, groups.values())) <= 256 else (
            2 if max(map(len, groups.values())) <= 65536 else 4)
        raw = b"".join(int(index).to_bytes(width, byteorder="little") for index in indices)
        encoded = base64.b64encode(zlib.compress(raw)).decode("ascii")
        return f"BOOTCAMP-TOP10-1\n{digest.hexdigest()}\n{encoded}\n"

    def write_payload(self, indices=None):
        self.packed.write_text(self.fixture_content(indices), encoding="ascii")

    def verify(self):
        return verify_submission(self.data, self.csv, self.packed)

    def test_all_groups_and_lexical_numeric_looking_ties_are_verified(self):
        result = self.verify()
        self.assertEqual(result["candidate_rows"], 15)
        self.assertEqual(result["searches"], 2)
        self.assertEqual(result["top10_slots"], 13)
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(result["index_bytes"], 1)
        for identity in result["files"].values():
            self.assertEqual(len(identity["sha256"]), 64)
            self.assertNotIn(str(self.root), identity["file"])

    def test_fingerprint_mismatch_is_rejected(self):
        lines = self.packed.read_text(encoding="ascii").splitlines()
        lines[1] = "0" * 64
        self.packed.write_text("\n".join(lines) + "\n", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.verify()

    def test_out_of_bounds_duplicate_wrong_order_and_extra_slots_are_rejected(self):
        expected = list(range(10)) + [2, 0, 1]
        bad = {
            "outside": [255] + expected[1:],
            "repeats": [0, 0] + expected[2:],
            "differs": [1, 0] + expected[2:],
            "count": expected + [0],
        }
        for message, indices in bad.items():
            with self.subTest(message=message):
                self.write_payload(indices)
                with self.assertRaisesRegex(ValueError, message):
                    self.verify()

    def test_nonfinite_or_nonnumeric_scores_are_rejected(self):
        for value in (np.nan, np.inf, -np.inf, "not-a-score"):
            with self.subTest(value=value):
                predictions = pd.read_csv(self.csv, dtype={"score": object})
                predictions.loc[0, "score"] = value
                predictions.to_csv(self.csv, index=False)
                with self.assertRaisesRegex(ValueError, "finite"):
                    self.verify()
                self.write_inputs()

    def test_missing_extra_duplicate_and_empty_candidate_pairs_are_rejected(self):
        original = pd.read_csv(self.csv, dtype={"search_id": str, "item_id": str})
        bad = [original.iloc[:-1], pd.concat([original, original.iloc[:1]], ignore_index=True),
               original.assign(item_id=lambda x: ["unexpected"] + x.item_id.tolist()[1:]),
               original.assign(search_id=lambda x: [""] + x.search_id.tolist()[1:])]
        for frame in bad:
            with self.subTest(rows=len(frame)):
                frame.to_csv(self.csv, index=False)
                with self.assertRaises(ValueError):
                    self.verify()

    def test_template_set_mismatch_is_rejected(self):
        template = pd.read_csv(self.data / "sample_submission.csv", dtype=str)
        template.loc[0, "item_id"] = "unexpected"
        template.to_csv(self.data / "sample_submission.csv", index=False)
        with self.assertRaisesRegex(ValueError, "sample_submission"):
            self.verify()

    def test_schema_and_malformed_streams_are_rejected(self):
        original = self.packed.read_text(encoding="ascii")
        lines = original.splitlines()
        compressed = base64.b64decode(lines[2])
        bad_payloads = ["not_base64!", base64.b64encode(compressed[:-2]).decode("ascii"),
                        base64.b64encode(compressed + b"trailing").decode("ascii")]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                self.packed.write_text("\n".join([lines[0], lines[1], payload]) + "\n", encoding="ascii")
                with self.assertRaises(ValueError):
                    self.verify()
        self.packed.write_text(original, encoding="ascii")
        frame = pd.read_csv(self.csv)
        frame["extra"] = 1
        frame.to_csv(self.csv, index=False)
        with self.assertRaisesRegex(ValueError, "exactly"):
            self.verify()

    def test_two_byte_index_format_is_decoded(self):
        self.keys = [("q", str(i)) for i in range(257)]
        self.scores = {key: int(key[1]) for key in self.keys}
        self.write_inputs()
        self.write_payload()
        result = self.verify()
        self.assertEqual(result["index_bytes"], 2)
        self.assertEqual(result["top10_slots"], 10)

    def test_index_width_boundaries(self):
        self.assertEqual(index_dtype(256).itemsize, 1)
        self.assertEqual(index_dtype(257).itemsize, 2)
        self.assertEqual(index_dtype(65536).itemsize, 2)
        self.assertEqual(index_dtype(65537).itemsize, 4)

    def test_evidence_file_is_written_exclusively(self):
        output = self.root / "evidence.json"
        args = ["--data-dir", str(self.data), "--submission", str(self.csv),
                "--packed", str(self.packed), "--output", str(output)]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            main(args)
        result = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(result["candidate_rows"], 15)
        before = output.read_bytes()
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as repeated:
                main(args)
        self.assertEqual(repeated.exception.code, 2)
        self.assertEqual(before, output.read_bytes())


if __name__ == "__main__":
    unittest.main()
