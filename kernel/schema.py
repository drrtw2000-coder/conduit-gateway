from __future__ import annotations

import json
import logging

log = logging.getLogger(__name__)

try:
    import jsonschema
    from jsonschema import Draft202012Validator

    _HAS_JSONSCHEMA = True
except ImportError:
    _HAS_JSONSCHEMA = False
    jsonschema = None  # type: ignore

__all__ = ["matches_schema"]


def matches_schema(obj: object, schema_json: str) -> bool:
    try:
        schema = json.loads(schema_json)
    except (json.JSONDecodeError, ValueError):
        return True  # unparseable schema => accept (unchanged policy)
    if not isinstance(schema, dict):
        return True

    if _HAS_JSONSCHEMA:
        try:
            Draft202012Validator(schema).validate(obj)
            return True
        except jsonschema.ValidationError:
            return False
        except jsonschema.SchemaError:
            log.warning("Invalid JSON schema supplied; accepting by policy")
            return True

    return _shallow_matches(schema, obj)  # dependency-free fallback ONLY if lib absent


def _shallow_matches(schema: dict[str, object], obj: object) -> bool:
    """Best-effort structural validation when ``jsonschema`` is unavailable.

    Mirrors the subset of JSON Schema the degradation pipeline and capability
    prober rely on: object type, required keys, property scalar types, and the
    ``additionalProperties: false`` constraint (rejecting unexpected keys).
    """
    if schema.get("type") != "object":
        return True
    if not isinstance(obj, dict):
        return False

    required = schema.get("required")
    if isinstance(required, list):
        for key in required:
            if key not in obj:
                return False

    properties: dict[str, object] = {}
    raw_props = schema.get("properties")
    if isinstance(raw_props, dict):
        properties = {str(k): v for k, v in raw_props.items()}

    for key, exp in properties.items():
        if not isinstance(exp, dict) or key not in obj:
            continue
        t = exp.get("type")
        if t == "string" and not isinstance(obj[key], str):
            return False
        if (
            isinstance(t, str)
            and t in {"number", "integer"}
            and not isinstance(obj[key], (int, float))
        ):
            return False

    if schema.get("additionalProperties") is False:
        for key in obj:
            if key not in properties:
                return False
    return True
