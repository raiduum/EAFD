from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from .constants import ALL_MASK_TYPES, FACTORS, IMAGE_EXTENSIONS, OVERALL_MASK
from .errors import InputContractError
from .evidence import evaluate_connected_microcrack
from .mask_io import decode_binary_mask
from .records import MaskRecord, ParsedName, RawSampleRecord
from .regions import grouped_regions
from .utils import relative_posix, sha256_file, stable_digest, write_json_atomic


_SAMPLE = r"(?P<sample>-?\d+_\d+_\d+)"
_FACTOR = "|".join(re.escape(value) for value in ALL_MASK_TYPES)
_MASK_RE = re.compile(
    rf"^{_SAMPLE}_(?P<factor>{_FACTOR})_"
    r"(?P<confidence>Low|Medium|High)"
    r"(?:_(?P<confirmation>Not_Confirmed|Confirmed))?$",
    re.IGNORECASE,
)
_ORIGINAL_RE = re.compile(rf"^{_SAMPLE}$")
_COPY_RE = re.compile(r"^(?P<base>.*)\((?P<copy>\d+)\)$")


def parse_flat_filename(path: str | Path) -> ParsedName:
    source = Path(path)
    if source.suffix.lower() not in IMAGE_EXTENSIONS:
        raise InputContractError(f"UNSUPPORTED_EXTENSION: {source.name}")
    logical_stem = source.stem
    copy_index: int | None = None
    copy_match = _COPY_RE.fullmatch(logical_stem)
    if copy_match:
        logical_stem = copy_match.group("base")
        copy_index = int(copy_match.group("copy"))

    mask_match = _MASK_RE.fullmatch(logical_stem)
    if mask_match:
        sample_id = mask_match.group("sample")
        temperature, condition, specimen = (int(part) for part in sample_id.split("_"))
        factor = mask_match.group("factor").lower()
        confirmation = mask_match.group("confirmation")
        if confirmation is not None:
            confirmation = confirmation.lower()
        if factor != OVERALL_MASK and confirmation is not None:
            raise InputContractError(
                f"CONFIRMATION_ON_FACTOR_MASK: {source.name}; confirmation is overall-only"
            )
        return ParsedName(
            role="mask",
            sample_id=sample_id,
            temperature_c=temperature,
            condition_token=condition,
            specimen_token=specimen,
            factor=factor,
            confidence=mask_match.group("confidence").lower(),
            confirmation=confirmation,
            copy_index=copy_index,
        )

    original_match = _ORIGINAL_RE.fullmatch(logical_stem)
    if original_match:
        sample_id = original_match.group("sample")
        temperature, condition, specimen = (int(part) for part in sample_id.split("_"))
        return ParsedName(
            role="original",
            sample_id=sample_id,
            temperature_c=temperature,
            condition_token=condition,
            specimen_token=specimen,
            copy_index=copy_index,
        )
    raise InputContractError(f"UNRECOGNIZED_FILENAME: {source.name}")


def _image_metadata(path: Path) -> tuple[int, int, str]:
    try:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened)
            width, height = image.size
            mode = image.mode
    except Exception as exc:
        raise InputContractError(f"DECODE_FAILED: {path}: {exc}") from exc
    return width, height, mode


def _valid_components(
    factor: str,
    binary: np.ndarray,
    config: dict[str, Any],
) -> int:
    if not binary.any():
        return 0
    if factor == "connected_microcracks":
        return int(
            evaluate_connected_microcrack(binary, config["evidence"])[
                "qualifying_component_count"
            ]
        )
    if factor == OVERALL_MASK:
        _, count = ndimage.label(
            binary, structure=np.ones((3, 3), dtype=np.uint8)
        )
        return int(count)
    return len(
        grouped_regions(
            binary,
            grouping_gap_pixels=int(
                config["assets"]["grouping_gap_pixels"][factor]
            ),
            minimum_pixels=int(config["assets"]["minimum_pixels"][factor]),
        )
    )


def index_raw_folder(
    raw_root: str | Path,
    *,
    config: dict[str, Any],
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(raw_root).resolve()
    if not root.is_dir():
        raise InputContractError(f"raw root is not a directory: {root}")
    grouped: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    candidates = sorted(
        (
            path
            for path in root.iterdir()
            if path.is_file()
            and not path.name.startswith(".")
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.casefold(),
    )
    for path in candidates:
        try:
            parsed = parse_flat_filename(path)
        except InputContractError as exc:
            errors.append(str(exc))
            continue
        group = grouped.setdefault(
            parsed.sample_id, {"original": None, "masks": {}}
        )
        if parsed.role == "original":
            if group["original"] is not None:
                errors.append(
                    f"DUPLICATE_SOURCE: {parsed.sample_id}: "
                    f"{group['original'][0].name}, {path.name}"
                )
            else:
                group["original"] = (path, parsed)
        else:
            assert parsed.factor is not None
            if parsed.factor in group["masks"]:
                previous = group["masks"][parsed.factor][0]
                errors.append(
                    f"DUPLICATE_MASK: {parsed.sample_id}/{parsed.factor}: "
                    f"{previous.name}, {path.name}"
                )
            else:
                group["masks"][parsed.factor] = (path, parsed)

    for sample_id, group in grouped.items():
        if group["original"] is None:
            errors.append(f"MISSING_SOURCE: {sample_id}")
        missing = sorted(set(ALL_MASK_TYPES) - set(group["masks"]))
        if missing and bool(config["index"]["strict_complete"]):
            errors.append(f"MISSING_MASK: {sample_id}: {', '.join(missing)}")
    if errors:
        raise InputContractError("\n".join(sorted(errors)))

    samples: list[RawSampleRecord] = []
    file_fingerprint_rows: list[dict[str, str]] = []
    for sample_id in sorted(grouped):
        group = grouped[sample_id]
        if group["original"] is None:
            continue
        image_path, parsed_image = group["original"]
        image_width, image_height, image_mode = _image_metadata(image_path)
        image_hash = sha256_file(image_path)
        file_fingerprint_rows.append(
            {"path": relative_posix(image_path, root), "sha256": image_hash}
        )
        decoded: dict[str, np.ndarray] = {}
        mask_records: dict[str, MaskRecord] = {}
        for factor in ALL_MASK_TYPES:
            if factor not in group["masks"]:
                continue
            mask_path, parsed_mask = group["masks"][factor]
            mask = decode_binary_mask(
                mask_path,
                expected_size=(image_width, image_height),
                config=config["index"],
            )
            decoded[factor] = mask.binary
            black_count = int(np.count_nonzero(mask.binary))
            _, component_count = ndimage.label(
                mask.binary,
                structure=np.ones((3, 3), dtype=np.uint8),
            )
            valid_count = _valid_components(factor, mask.binary, config)
            state = (
                "empty"
                if black_count == 0
                else "valid"
                if valid_count > 0
                else "nonempty_no_valid_component"
            )
            mask_hash = sha256_file(mask_path)
            file_fingerprint_rows.append(
                {"path": relative_posix(mask_path, root), "sha256": mask_hash}
            )
            mask_records[factor] = MaskRecord(
                factor=factor,
                path=relative_posix(mask_path, root),
                sha256=mask_hash,
                width=mask.width,
                height=mask.height,
                mode=mask.mode,
                confidence=str(parsed_mask.confidence),
                confirmation=parsed_mask.confirmation,
                black_pixel_count=black_count,
                black_fraction=black_count / float(image_width * image_height),
                ambiguous_pixel_count=mask.ambiguous_pixel_count,
                connected_component_count=int(component_count),
                valid_component_count=valid_count,
                is_empty=black_count == 0,
                state=state,
            )

        annotation_complete = set(mask_records) == set(ALL_MASK_TYPES)
        warnings: list[str] = []
        any_black = any(record.black_pixel_count > 0 for record in mask_records.values())
        source_role = "clean" if annotation_complete and not any_black else "damaged"
        if annotation_complete:
            factor_union = np.logical_or.reduce([decoded[name] for name in FACTORS])
            overall = decoded[OVERALL_MASK]
            if factor_union.any() and not overall.any():
                raise InputContractError(
                    f"FACTOR_WITH_EMPTY_OVERALL: {sample_id}"
                )
            if overall.any() and not factor_union.any():
                warnings.append("OVERALL_WITHOUT_FACTOR_ATTRIBUTION")
            if factor_union.any() and overall.any():
                expanded_overall = ndimage.binary_dilation(
                    overall,
                    structure=np.ones((3, 3), dtype=bool),
                    iterations=1,
                )
                outside = int(np.count_nonzero(factor_union & ~expanded_overall))
                outside_fraction = outside / float(np.count_nonzero(factor_union))
                if outside_fraction > float(
                    config["index"]["overall_union_missing_tolerance"]
                ):
                    warnings.append(
                        f"FACTOR_OUTSIDE_OVERALL:{outside_fraction:.6f}"
                    )
            overall_record = mask_records[OVERALL_MASK]
            crack_record = mask_records["connected_microcracks"]
            if (
                overall_record.confirmation == "confirmed"
                and crack_record.valid_component_count == 0
            ):
                warnings.append("CONFIRMED_WITHOUT_VALID_CRACK")
        else:
            warnings.append("INCOMPLETE_ANNOTATION")

        samples.append(
            RawSampleRecord(
                sample_id=sample_id,
                temperature_c=parsed_image.temperature_c,
                condition_token=parsed_image.condition_token,
                specimen_token=parsed_image.specimen_token,
                image_path=relative_posix(image_path, root),
                image_sha256=image_hash,
                image_width=image_width,
                image_height=image_height,
                image_mode=image_mode,
                source_copy_index=parsed_image.copy_index,
                masks=mask_records,
                source_role=source_role,
                annotation_complete=annotation_complete,
                warnings=tuple(sorted(warnings)),
            )
        )

    manifest = {
        "schema_version": "eafd.raw_manifest.v1",
        "dataset_fingerprint": stable_digest(sorted(file_fingerprint_rows, key=lambda x: x["path"])),
        "index_config_fingerprint": stable_digest(config["index"]),
        "raw_root": root.as_posix(),
        "factor_order": list(FACTORS),
        "overall_mask": OVERALL_MASK,
        "samples": [sample.to_dict() for sample in samples],
        "summary": {
            "sample_count": len(samples),
            "clean_background_count": sum(
                sample.source_role == "clean" for sample in samples
            ),
            "damaged_background_count": sum(
                sample.source_role == "damaged" for sample in samples
            ),
            "donor_asset_factor_counts": {
                factor: sum(
                    sample.masks.get(factor) is not None
                    and sample.masks[factor].valid_component_count > 0
                    for sample in samples
                )
                for factor in FACTORS
            },
        },
    }
    if manifest_path is not None:
        write_json_atomic(manifest_path, manifest)
    return manifest

