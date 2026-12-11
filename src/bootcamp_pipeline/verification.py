"""Independently verify the full CSV and compact top-10 answer locally.

This program does not import the official encoder or the training pipeline.
It decodes the documented binary format and compares every position with
an independently constructed ranking of the submitted scores.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd


ROOT = Path.cwd()
DEFAULT_DATA_DIR = ROOT / "materials" / "DS Bootcamp Classic ML + LLM 27w1"
KEYS = ["search_id", "item_id"]
HEADER = "BOOTCAMP-TOP10-1"
CUTOFF = 10


def file_identity(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def read_keys(path: Path, label: str) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=KEYS, dtype={key: "string" for key in KEYS},
                        keep_default_na=False)
    validate_keys(frame, label)
    return frame


def validate_keys(frame: pd.DataFrame, label: str) -> None:
    if frame.empty:
        raise ValueError(f"{label}: candidate set is empty")
    keys = frame[KEYS]
    if keys.isna().any().any() or keys.eq("").any().any():
        raise ValueError(f"{label}: candidate identifiers must be nonempty")
    if keys.duplicated().any():
        raise ValueError(f"{label}: duplicate search_id,item_id pair")


def sorted_keys(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(KEYS).reset_index(drop=True)


def candidate_fingerprint(keys: pd.DataFrame) -> str:
    """Length-prefixed UTF-8 keys in lexicographic candidate order."""
    digest = hashlib.sha256()
    for search, item in keys[KEYS].itertuples(index=False, name=None):
        digest.update(f"{len(search)}:{search}{len(item)}:{item}".encode("utf-8"))
    return digest.hexdigest()


def index_dtype(maximum_group_size: int) -> np.dtype:
    if maximum_group_size <= 256:
        return np.dtype("u1")
    if maximum_group_size <= 65536:
        return np.dtype("<u2")
    return np.dtype("<u4")


def decode_indices(packed: Path, fingerprint: str, dtype: np.dtype,
                   expected_slots: int) -> np.ndarray:
    """Decode with a strict output-size bound from the known candidates."""
    lines = packed.read_text(encoding="ascii").splitlines()
    if len(lines) != 3 or lines[0] != HEADER:
        raise ValueError("Packed answer must contain the header, fingerprint and payload")
    if lines[1] != fingerprint:
        raise ValueError("Packed candidate fingerprint does not match test")
    expected_bytes = expected_slots * dtype.itemsize
    try:
        compressed = base64.b64decode(lines[2], validate=True)
        decoder = zlib.decompressobj()
        raw = decoder.decompress(compressed, expected_bytes + 1)
    except (binascii.Error, zlib.error, ValueError) as error:
        raise ValueError("Packed payload is not valid base64/zlib") from error
    if len(raw) != expected_bytes:
        raise ValueError("Packed index count differs from the required top-10 slots")
    if not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
        raise ValueError("Packed zlib stream is truncated, oversized or has trailing data")
    return np.frombuffer(raw, dtype=dtype).astype(np.int64)


def verify_submission(data_dir: Path | str, submission: Path | str,
                       packed: Path | str) -> dict:
    data_dir, submission, packed = Path(data_dir), Path(submission), Path(packed)
    candidate_path = data_dir / "test.csv.gz"
    template_path = data_dir / "sample_submission.csv"
    candidates = sorted_keys(read_keys(candidate_path, "test"))
    template = sorted_keys(read_keys(template_path, "sample_submission"))
    if not candidates.equals(template):
        raise ValueError("sample_submission and test contain different candidate pairs")
    del template

    predictions = pd.read_csv(submission, dtype={key: "string" for key in KEYS},
                              keep_default_na=False, float_precision="round_trip")
    if len(predictions.columns) != 3 or set(predictions.columns) != {*KEYS, "score"}:
        raise ValueError("Submission must contain exactly search_id,item_id,score")
    validate_keys(predictions, "submission")
    predictions = sorted_keys(predictions)
    if not candidates.equals(predictions[KEYS]):
        raise ValueError("Submission and test contain different candidate pairs")
    scores = pd.to_numeric(predictions.score, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Each submitted score must be a finite number")

    fingerprint = candidate_fingerprint(candidates)
    group_codes, searches = pd.factorize(candidates.search_id, sort=False)
    sizes = np.bincount(group_codes)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    top_counts = np.minimum(sizes, CUTOFF)
    expected_slots = int(top_counts.sum())
    dtype = index_dtype(int(sizes.max()))
    indices = decode_indices(packed, fingerprint, dtype, expected_slots)
    slot_groups = np.repeat(np.arange(len(sizes)), top_counts)
    if (indices >= sizes[slot_groups]).any():
        raise ValueError("Packed index is outside its search candidate range")
    absolute_indices = starts[slot_groups] + indices
    if len(np.unique(absolute_indices)) != expected_slots:
        raise ValueError("Packed answer repeats a candidate within a search")

    # Candidates are already sorted by the string item ID.  Their absolute
    # index is therefore an independent lexical tie-breaker within a search.
    order = np.lexsort((np.arange(len(candidates)), -scores, group_codes))
    rank_in_search = np.arange(len(candidates)) - np.repeat(starts, sizes)
    top_order = order[rank_in_search < CUTOFF]
    expected_indices = top_order - starts[group_codes[top_order]]
    unequal = np.flatnonzero(indices != expected_indices)
    if len(unequal):
        first = int(unequal[0])
        search = str(searches[slot_groups[first]])
        raise ValueError(
            f"Packed top-10 differs from submitted scores in {len(unequal)} slots; "
            f"first search={search!r}, index={indices[first]}, expected={expected_indices[first]}"
        )

    return {
        "method": "independent full candidate-set and decoded top-10 verification",
        "candidate_rows": len(candidates),
        "searches": len(searches),
        "top10_slots": expected_slots,
        "largest_search": int(sizes.max()),
        "index_bytes": dtype.itemsize,
        "candidate_fingerprint": fingerprint,
        "score_range": [float(scores.min()), float(scores.max())],
        "checks": {
            "test_and_template_pairs_identical": True,
            "submission_pairs_identical_to_test": True,
            "candidate_pairs_unique_and_nonempty": True,
            "all_scores_finite": True,
            "packed_fingerprint_matches_test": True,
            "packed_slot_count_exact": True,
            "packed_indices_in_range_and_unique_per_search": True,
            "every_packed_top10_matches_scores_and_lexical_ties": True,
        },
        "files": {"test": file_identity(candidate_path), "template": file_identity(template_path),
                  "submission": file_identity(submission), "packed": file_identity(packed)},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--submission", type=Path, default=ROOT / "artifacts" / "submission.csv")
    parser.add_argument("--packed", type=Path, default=ROOT / "artifacts" / "submission-top10.txt")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "submission_verification.json")
    args = parser.parse_args(argv)
    try:
        report = verify_submission(args.data_dir, args.submission, args.packed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
    except (ValueError, OSError, UnicodeError) as error:
        parser.exit(2, f"Verification failed: {error}\n")
    print(json.dumps({key: report[key] for key in ("candidate_rows", "searches", "top10_slots", "checks")}, indent=2))
    print(f"Evidence saved: {args.output}")


if __name__ == "__main__":
    main()
