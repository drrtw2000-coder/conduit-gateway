from kernel.schema import matches_schema

S = '{"type":"object","properties":{"result":{"type":"string"}},"required":["result"],"additionalProperties":false}'


def test_valid_passes():
    assert matches_schema({"result": "ok"}, S) is True


def test_missing_required():
    assert matches_schema({}, S) is False


def test_wrong_type():
    assert matches_schema({"result": 5}, S) is False


def test_additional_props():
    # requires jsonschema installed — it's the whole point of 3.3
    assert matches_schema({"result": "ok", "x": 1}, S) is False


def test_unparseable_accepts():
    assert matches_schema({"a": 1}, "{not json") is True


def test_fallback_rejects_unexpected_keys_when_disallowed():
    """The no-jsonschema fallback must honor additionalProperties: false."""
    from kernel.schema import _shallow_matches

    strict = {
        "type": "object",
        "properties": {"result": {"type": "string"}},
        "required": ["result"],
        "additionalProperties": False,
    }
    assert _shallow_matches(strict, {"result": "ok", "x": 1}) is False
    assert _shallow_matches(strict, {"result": "ok"}) is True


def test_fallback_allows_extra_keys_by_default():
    """Without additionalProperties: false, extra keys are permitted."""
    from kernel.schema import _shallow_matches

    schema = {
        "type": "object",
        "properties": {"result": {"type": "string"}},
        "required": ["result"],
    }
    assert _shallow_matches(schema, {"result": "ok", "x": 1}) is True
