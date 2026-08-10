from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from importlib.resources import files
from typing import Any, Iterable


def _json_type_matches(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return False


def _display_path(parts: Iterable[str | int]) -> str:
    result = "$"
    for part in parts:
        result += f"[{part}]" if isinstance(part, int) else f".{part}"
    return result


def schema_errors(
    value: Any,
    schema: dict[str, Any],
    *,
    limit: int = 32,
) -> list[str]:
    """Validate the JSON-Schema subset used by EAFD's bundled contracts."""
    errors: list[str] = []

    def fail(path: tuple[str | int, ...], message: str) -> None:
        if len(errors) < limit:
            errors.append(f"{_display_path(path)}: {message}")

    def visit(instance: Any, contract: dict[str, Any], path: tuple[str | int, ...]) -> None:
        if len(errors) >= limit:
            return
        expected_type = contract.get("type")
        if expected_type is not None:
            allowed = [expected_type] if isinstance(expected_type, str) else list(expected_type)
            if not any(_json_type_matches(instance, item) for item in allowed):
                fail(path, f"expected type {' | '.join(allowed)}")
                return
        if "const" in contract and instance != contract["const"]:
            fail(path, f"must equal {contract['const']!r}")
        if "enum" in contract and instance not in contract["enum"]:
            fail(path, f"must be one of {contract['enum']!r}")

        if isinstance(instance, str):
            minimum_length = contract.get("minLength")
            if minimum_length is not None and len(instance) < int(minimum_length):
                fail(path, f"length must be >= {minimum_length}")
            pattern = contract.get("pattern")
            if pattern is not None and re.search(str(pattern), instance) is None:
                fail(path, f"must match pattern {pattern!r}")

        if (
            isinstance(instance, (int, float))
            and not isinstance(instance, bool)
            and math.isfinite(float(instance))
        ):
            if "minimum" in contract and instance < contract["minimum"]:
                fail(path, f"must be >= {contract['minimum']}")
            if "maximum" in contract and instance > contract["maximum"]:
                fail(path, f"must be <= {contract['maximum']}")

        if isinstance(instance, list):
            if "minItems" in contract and len(instance) < int(contract["minItems"]):
                fail(path, f"must contain at least {contract['minItems']} items")
            if "maxItems" in contract and len(instance) > int(contract["maxItems"]):
                fail(path, f"must contain at most {contract['maxItems']} items")
            if contract.get("uniqueItems"):
                canonical = [
                    json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    for item in instance
                ]
                if len(canonical) != len(set(canonical)):
                    fail(path, "items must be unique")
            item_schema = contract.get("items")
            if isinstance(item_schema, dict):
                for index, item in enumerate(instance):
                    visit(item, item_schema, (*path, index))

        if isinstance(instance, dict):
            if "minProperties" in contract and len(instance) < int(
                contract["minProperties"]
            ):
                fail(path, f"must contain at least {contract['minProperties']} properties")
            required = contract.get("required", [])
            for name in required:
                if name not in instance:
                    fail(path, f"missing required property {name!r}")
            properties = contract.get("properties", {})
            for name, child_schema in properties.items():
                if name in instance and isinstance(child_schema, dict):
                    visit(instance[name], child_schema, (*path, name))
            extra_names = set(instance) - set(properties)
            additional = contract.get("additionalProperties", True)
            if additional is False:
                for name in sorted(extra_names):
                    fail((*path, name), "additional property is not allowed")
            elif isinstance(additional, dict):
                for name in sorted(extra_names):
                    visit(instance[name], additional, (*path, name))

    visit(value, schema, ())
    return errors


@lru_cache(maxsize=None)
def load_packaged_schema(name: str) -> dict[str, Any]:
    if name not in {
        "config.schema.json",
        "source_manifest.schema.json",
        "source_manifest_v1.schema.json",
        "synthetic_manifest.schema.json",
    }:
        raise ValueError(f"Unknown EAFD schema: {name}")
    resource = files("eafd_dataset").joinpath("resources", "schemas", name)
    return json.loads(resource.read_text(encoding="utf-8"))
