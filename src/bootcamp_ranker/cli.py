"""Команды обучения, прогноза и проверки ответа."""

import argparse
import json
from pathlib import Path

from .pipeline import (
    DEFAULT_CONFIG, DEFAULT_DATA, compare_predictions, fit_release,
    predict_release, write_json,
)
from .provenance import file_identity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "predict", "check"):
        part = commands.add_parser(name)
        part.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
        part.add_argument("--threads", type=int, choices=(1, 2), default=2)
        if name == "fit":
            part.add_argument("--config", dest="selection", type=Path, default=DEFAULT_CONFIG)
        part.add_argument("--model", type=Path, required=True)
        if name in {"predict", "check"}:
            part.add_argument("--output", type=Path, required=True)
            part.add_argument("--report", type=Path, required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--baseline", type=Path, required=True)
    compare.add_argument("--report", type=Path, required=True)
    pack = commands.add_parser("pack")
    pack.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    pack.add_argument("--submission", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    verify.add_argument("--submission", type=Path, required=True)
    verify.add_argument("--packed", type=Path, required=True)
    verify.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    from bootcamp_ranker.resources import below_normal

    below_normal()
    try:
        if (args.command in {"predict", "check"}
                and args.output.resolve() == args.report.resolve()):
            raise ValueError("Prediction output and report must be different files")
        if getattr(args, "report", None) is not None and args.report.exists():
            raise FileExistsError(f"Report output already exists: {args.report}")
        if args.command == "fit":
            result = fit_release(args.model, args.data_dir, args.selection, args.threads)
        elif args.command in {"predict", "check"}:
            result = predict_release(
                args.model, args.output, args.data_dir, args.threads, check=args.command == "check",
            )
            write_json(args.report, result)
        elif args.command == "compare":
            result = compare_predictions(args.candidate, args.baseline)
            write_json(args.report, result)
        elif args.command == "pack":
            from bootcamp_ranker.submission import pack_file

            pack_file(args.submission, args.output, args.data_dir)
            result = {"output": str(args.output.resolve()), **file_identity(args.output)}
        elif args.command == "verify":
            from bootcamp_ranker.verification import verify_submission

            result = verify_submission(args.data_dir, args.submission, args.packed)
            write_json(args.report, result)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Release failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0
