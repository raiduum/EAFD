from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .assets import build_asset_bank
from .background_index import prepare_background_manifest
from .config import load_config, validate_config
from .indexer import index_raw_folder
from .pipeline import generate_dataset, prepare_raw_data
from .roi_seal import seal_production_rois
from .utils import read_json


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eafd-raw-synth",
        description="Build image-only EAFD synthesis data from flat RGB+mask raw folders.",
    )
    parser.add_argument("--config", type=Path, help="YAML override configuration")
    parser.add_argument(
        "--device", help="Override synthesis device, e.g. cuda, mps, or cpu"
    )
    parser.add_argument("--batch-size", type=int, help="Override GPU batch size")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index = subparsers.add_parser("index", help="Validate and index the flat raw folder")
    index.add_argument("--raw-dir", type=Path, required=True)
    index.add_argument("--annotation-manifest", type=Path)
    index.add_argument("--manifest", type=Path, required=True)

    seal = subparsers.add_parser(
        "seal-rois",
        help="Persist producer-side specimen ROI geometry for cross-platform use",
    )
    seal.add_argument("--raw-dir", type=Path, required=True)
    seal.add_argument("--annotation-manifest", type=Path, required=True)
    seal.add_argument("--output-manifest", type=Path, required=True)
    seal.add_argument(
        "--artifact-directory",
        type=Path,
        default=Path(".eafd_batch/production_nominal_roi_v1"),
    )

    assets = subparsers.add_parser("build-assets", help="Build the real factor asset bank")
    assets.add_argument("--manifest", type=Path, required=True)
    assets.add_argument("--output", type=Path, required=True)

    def add_donor_prepare(name: str, *, help_text: str) -> None:
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--raw-dir", type=Path, required=True)
        command.add_argument("--annotation-manifest", type=Path)
        command.add_argument("--work-dir", type=Path, required=True)

    add_donor_prepare(
        "prepare-donors",
        help_text="Validate annotated damage data and build a donor asset bank",
    )
    add_donor_prepare(
        "prepare",
        help_text="Deprecated alias for prepare-donors",
    )

    backgrounds = subparsers.add_parser(
        "prepare-backgrounds",
        help="Prepare source-only Normal RGB images as clean backgrounds",
    )
    backgrounds.add_argument("--raw-dir", type=Path, required=True)
    backgrounds.add_argument("--work-dir", type=Path, required=True)
    backgrounds.add_argument("--manifest", type=Path)

    generate = subparsers.add_parser(
        "generate", help="Synthesize from one background manifest and donor banks"
    )
    background_source = generate.add_mutually_exclusive_group(required=True)
    background_source.add_argument(
        "--background-manifest",
        type=Path,
        help="Background-only v1 manifest produced by prepare-backgrounds",
    )
    background_source.add_argument(
        "--manifest",
        type=Path,
        help="Deprecated annotated-background raw manifest",
    )
    generate.add_argument(
        "--asset-bank",
        type=Path,
        action="append",
        required=True,
        help="Donor asset bank root; repeat for multiple banks",
    )
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--start-index", type=int, default=0)
    generate.add_argument("--count", type=int)

    run = subparsers.add_parser("run", help="Prepare and generate in one command")
    run.add_argument("--raw-dir", type=Path, required=True)
    run.add_argument("--annotation-manifest", type=Path)
    run.add_argument("--work-dir", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--start-index", type=int, default=0)
    run.add_argument("--count", type=int)
    return parser


def _config(arguments: argparse.Namespace) -> dict[str, Any]:
    config = load_config(arguments.config)
    if arguments.device:
        config["synthesis"]["device"] = arguments.device
        if not str(arguments.device).startswith("cuda"):
            config["synthesis"]["require_cuda"] = False
    if arguments.batch_size is not None:
        config["synthesis"]["batch_size"] = arguments.batch_size
    validate_config(config)
    return config


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    config = _config(arguments)
    if arguments.command == "seal-rois":
        output = seal_production_rois(
            arguments.raw_dir,
            arguments.annotation_manifest,
            arguments.output_manifest,
            artifact_directory=arguments.artifact_directory,
        )
    elif arguments.command == "index":
        result = index_raw_folder(
            arguments.raw_dir,
            config=config,
            manifest_path=arguments.manifest,
            annotation_manifest_path=arguments.annotation_manifest,
        )
        output = result["summary"]
    elif arguments.command == "build-assets":
        result = build_asset_bank(
            read_json(arguments.manifest),
            output_root=arguments.output,
            config=config,
        )
        output = result["summary"]
    elif arguments.command in {"prepare", "prepare-donors"}:
        raw, assets = prepare_raw_data(
            arguments.raw_dir,
            arguments.work_dir,
            config=config,
            annotation_manifest_path=arguments.annotation_manifest,
        )
        output = {"raw": raw["summary"], "assets": assets["summary"]}
    elif arguments.command == "prepare-backgrounds":
        output = prepare_background_manifest(
            arguments.raw_dir,
            arguments.work_dir,
            manifest_path=arguments.manifest,
        )["summary"]
    elif arguments.command == "generate":
        output = generate_dataset(
            arguments.background_manifest or arguments.manifest,
            arguments.asset_bank,
            arguments.output,
            config=config,
            start_index=arguments.start_index,
            count=arguments.count,
        )
    elif arguments.command == "run":
        raw, _ = prepare_raw_data(
            arguments.raw_dir,
            arguments.work_dir,
            config=config,
            annotation_manifest_path=arguments.annotation_manifest,
        )
        output = generate_dataset(
            raw,
            arguments.work_dir / "asset_bank",
            arguments.output,
            config=config,
            start_index=arguments.start_index,
            count=arguments.count,
        )
    else:  # pragma: no cover
        raise AssertionError(arguments.command)
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
