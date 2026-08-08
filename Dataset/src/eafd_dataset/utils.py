from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, TextIO


UNICODE_MINUS_SIGNS = "\u2212\u2012\u2013\u2014\ufe63\uff0d"


def normalize_text(value: Any) -> str:
    """Normalize path/cell text without changing its scientific meaning."""
    text = unicodedata.normalize("NFC", str(value or ""))
    for sign in UNICODE_MINUS_SIGNS:
        text = text.replace(sign, "-")
    return " ".join(text.strip().split())


def normalized_key(value: Any) -> str:
    return unicodedata.normalize("NFKC", normalize_text(value)).casefold()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_hash(*parts: Any) -> str:
    payload = "\x1f".join(canonical_json(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_id(prefix: str, *parts: Any, length: int = 24) -> str:
    return f"{prefix}_{stable_hash(*parts)[:length]}"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def atomic_write_bytes(path: Path, payload: bytes, overwrite: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(path: Path, text: str, overwrite: bool = False) -> None:
    atomic_write_bytes(path, text.encode("utf-8"), overwrite=overwrite)


@contextmanager
def atomic_text_writer(
    path: Path,
    *,
    overwrite: bool = False,
    encoding: str = "utf-8",
    newline: str | None = None,
) -> Iterator[TextIO]:
    """Yield a streamed text writer and atomically publish it on success."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(
            descriptor, "w", encoding=encoding, newline=newline
        ) as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: JSONL record must be an object")
            yield value


def write_json(path: Path, value: Any, overwrite: bool = False) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n", overwrite)


def write_jsonl(path: Path, records: Iterable[Mapping[str, Any]], overwrite: bool = False) -> None:
    text = "".join(canonical_json(dict(record)) + "\n" for record in records)
    atomic_write_text(path, text, overwrite)


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return canonical_json(value)
    if value is None:
        return ""
    return value


def write_csv(path: Path, records: Iterable[Mapping[str, Any]], overwrite: bool = False) -> None:
    rows = [dict(record) for record in records]
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def write_jsonl_and_csv_stream(
    jsonl_path: Path,
    csv_path: Path,
    records: Iterable[Mapping[str, Any]],
    *,
    overwrite: bool = False,
) -> int:
    """Write one-pass records to canonical JSONL and a CSV review copy."""
    if jsonl_path.resolve() == csv_path.resolve():
        raise ValueError("JSONL and CSV destinations must be different paths")
    for path in (jsonl_path, csv_path):
        if path.exists() and not overwrite:
            raise FileExistsError(path)
    iterator = iter(records)
    try:
        first = dict(next(iterator))
    except StopIteration:
        with atomic_text_writer(jsonl_path, overwrite=overwrite):
            with atomic_text_writer(
                csv_path,
                overwrite=overwrite,
                encoding="utf-8-sig",
                newline="",
            ) as csv_stream:
                csv_stream.write("")
        return 0

    fieldnames = list(first)
    fieldname_set = set(fieldnames)
    count = 0
    with atomic_text_writer(jsonl_path, overwrite=overwrite) as jsonl_stream:
        with atomic_text_writer(
            csv_path,
            overwrite=overwrite,
            encoding="utf-8-sig",
            newline="",
        ) as csv_stream:
            writer = csv.DictWriter(csv_stream, fieldnames=fieldnames)
            writer.writeheader()
            for raw_record in chain((first,), iterator):
                record = dict(raw_record)
                if set(record) != fieldname_set:
                    raise ValueError(
                        "Streamed manifest records must share an identical field set"
                    )
                jsonl_stream.write(canonical_json(record) + "\n")
                writer.writerow(
                    {key: _csv_value(record.get(key)) for key in fieldnames}
                )
                count += 1
    return count


def safe_relative(path: Path, root: Path) -> str:
    # Filesystem paths are lineage, not join keys. Preserve every code point and
    # whitespace character so the manifest always resolves to the indexed file.
    return path.resolve().relative_to(root.resolve()).as_posix()
