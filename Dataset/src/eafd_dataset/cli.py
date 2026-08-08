from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .config import load_config, refresh_config_hashes
from .exceptions import EAFDDatasetError
from .pipeline import (
    create_preview,
    discover_metadata,
    generate_dataset,
    index_dataset,
    inspect_inputs,
    validate_run,
)


def _path(value: str) -> Path:
    return Path(value).expanduser()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eafd-dataset",
        description="EAFD Dataset-stage source mapping and domain randomization",
    )
    parser.add_argument("-c", "--config", type=_path, help="YAML overlay; defaults to configs/default.yaml")
    parser.add_argument("--seed", type=int, help="Override run.seed")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Read-only input and metadata audit")
    inspect_parser.add_argument("input_root", type=_path)
    inspect_parser.add_argument("--metadata", type=_path)

    index_parser = subparsers.add_parser("index", help="Create normalized source manifests")
    index_parser.add_argument("input_root", type=_path)
    index_parser.add_argument("--metadata", type=_path)
    index_parser.add_argument("-o", "--output", required=True, type=_path)
    index_parser.add_argument("--allow-unmatched", action="store_true")
    index_parser.add_argument("--overwrite", action="store_true")

    generate_parser = subparsers.add_parser("generate", aliases=["synthesize"], help="Generate synthetic images")
    generate_parser.add_argument("--manifest", required=True, type=_path)
    generate_parser.add_argument("--source-root", required=True, type=_path)
    generate_parser.add_argument("-o", "--output", required=True, type=_path)
    generate_parser.add_argument("--variants", type=int)
    generate_parser.add_argument("--exclude-fold", type=int)
    generate_parser.add_argument("--resume", action="store_true")
    generate_parser.add_argument("--overwrite", action="store_true")
    generate_parser.add_argument(
        "--workers", type=int, help="CPU worker processes; default comes from execution.workers"
    )
    generate_parser.add_argument("--max-in-flight", type=int)

    validate_parser = subparsers.add_parser("validate", help="Validate manifests, folds, and hashes")
    validate_parser.add_argument("output", type=_path)

    run_parser = subparsers.add_parser("run", help="Index, generate, and validate")
    run_parser.add_argument("input_root", type=_path)
    run_parser.add_argument("--metadata", type=_path)
    run_parser.add_argument("-o", "--output", required=True, type=_path)
    run_parser.add_argument("--variants", type=int)
    run_parser.add_argument("--exclude-fold", type=int)
    run_parser.add_argument("--allow-unmatched", action="store_true")
    run_parser.add_argument("--overwrite", action="store_true")
    run_parser.add_argument("--workers", type=int)
    run_parser.add_argument("--max-in-flight", type=int)

    preview_parser = subparsers.add_parser("preview", help="Create a static QC contact sheet")
    preview_parser.add_argument("output", type=_path)
    preview_parser.add_argument("-o", "--destination", required=True, type=_path)
    preview_parser.add_argument("--limit", type=int, default=24)
    return parser


def _config(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    if args.seed is not None:
        config["run"]["seed"] = args.seed
        refresh_config_hashes(config)
    return config


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        config = _config(args)
        if args.command == "inspect":
            metadata = discover_metadata(args.input_root, args.metadata)
            _print(inspect_inputs(args.input_root, metadata, config))
        elif args.command == "index":
            metadata = discover_metadata(args.input_root, args.metadata)
            _print(
                index_dataset(
                    args.input_root,
                    metadata,
                    args.output,
                    config,
                    allow_unmatched=args.allow_unmatched,
                    overwrite=args.overwrite,
                )
            )
        elif args.command in {"generate", "synthesize"}:
            _print(
                generate_dataset(
                    args.manifest,
                    args.source_root,
                    args.output,
                    config,
                    variants=args.variants,
                    exclude_fold=args.exclude_fold,
                    resume=args.resume,
                    overwrite=args.overwrite,
                    workers=args.workers,
                    max_in_flight=args.max_in_flight,
                )
            )
        elif args.command == "validate":
            result = validate_run(args.output)
            _print(result)
            return 0 if result["valid"] else 2
        elif args.command == "run":
            metadata = discover_metadata(args.input_root, args.metadata)
            index_dataset(
                args.input_root,
                metadata,
                args.output,
                config,
                allow_unmatched=args.allow_unmatched,
                overwrite=args.overwrite,
            )
            generation = generate_dataset(
                args.output / "manifests" / "source.jsonl",
                args.input_root,
                args.output,
                config,
                variants=args.variants,
                exclude_fold=args.exclude_fold,
                resume=False,
                overwrite=args.overwrite,
                workers=args.workers,
                max_in_flight=args.max_in_flight,
            )
            validation = validate_run(args.output)
            _print({"generation": generation, "validation": validation})
            return 0 if validation["valid"] else 2
        elif args.command == "preview":
            destination = create_preview(args.output, args.destination, limit=args.limit)
            _print({"preview": str(destination.resolve())})
        return 0
    except (EAFDDatasetError, FileNotFoundError, FileExistsError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
