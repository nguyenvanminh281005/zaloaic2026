"""Strict validator for the JSON Schema vocabulary emitted by data_contract.

No coercion, defaults or external validation service. Schema generation remains
standard draft 2020-12; optional jsonschema tests check interoperability.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class SchemaError(ValueError):
    message: str
    absolute_path: tuple = ()

    def __str__(self): return self.message


def _equal(a, b):
    if isinstance(a, bool) != isinstance(b, bool): return False
    return a == b


class SchemaValidator:
    def __init__(self, schema): self.schema = schema

    def validate(self, value):
        self._validate(self.schema, value, ())

    def iter_errors(self, value):
        try: self.validate(value)
        except SchemaError as exc: yield exc

    def _validate(self, schema, value, path):
        def fail(message): raise SchemaError(message, path)
        if "$ref" in schema:
            target = self.schema
            for key in schema["$ref"].removeprefix("#/").split("/"): target = target[key]
            return self._validate(target, value, path)
        if "oneOf" in schema:
            success, errors = 0, []
            for branch in schema["oneOf"]:
                try: self._validate(branch, value, path); success += 1
                except SchemaError as exc: errors.append(exc)
            if success != 1:
                # A discriminator identifies the branch whose error is actionable.
                for branch, error in zip(schema["oneOf"], errors) if success == 0 else []:
                    props = branch.get("properties", {})
                    if isinstance(value, dict) and any("const" in spec and key in value and _equal(value[key], spec["const"]) for key, spec in props.items()):
                        raise error
                fail("Value must match exactly one schema branch")
            return
        if "const" in schema and not _equal(value, schema["const"]): fail(f"Expected {schema['const']!r}")
        if "enum" in schema and not any(_equal(value, v) for v in schema["enum"]): fail(f"Expected one of {schema['enum']!r}")
        if "type" in schema:
            allowed = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
            actual = "null" if value is None else "boolean" if isinstance(value, bool) else "integer" if isinstance(value, int) else "number" if isinstance(value, float) else "string" if isinstance(value, str) else "array" if isinstance(value, list) else "object" if isinstance(value, dict) else "unsupported"
            if actual not in allowed and not (actual == "integer" and "number" in allowed): fail(f"Expected {allowed}, got {actual}")
            if isinstance(value, float) and not math.isfinite(value): fail("Number must be finite")
        if isinstance(value, dict):
            for key in schema.get("required", []):
                if key not in value: raise SchemaError(f"Missing required field: {key}", (*path, key))
            properties = schema.get("properties", {})
            for key, item in value.items():
                if key not in properties and schema.get("additionalProperties") is False:
                    raise SchemaError(f"Unexpected field: {key}", (*path, key))
                if key in properties: self._validate(properties[key], item, (*path, key))
        if isinstance(value, list):
            if len(value) < schema.get("minItems", 0): fail("Array is too short")
            if "maxItems" in schema and len(value) > schema["maxItems"]: fail("Array is too long")
            if "items" in schema:
                for i, item in enumerate(value): self._validate(schema["items"], item, (*path, i))
        if isinstance(value, str) and len(value) < schema.get("minLength", 0): fail("String is too short")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in schema and value < schema["minimum"]: fail(f"Value must be >= {schema['minimum']}")
