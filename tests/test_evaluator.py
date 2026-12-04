from benchmark.evaluator import evaluate_output, parse_json_object, validate_against_schema

SCHEMA = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}, "b": {"type": "string", "enum": ["x", "y"]}}}


def test_parse_json_variants():
    assert parse_json_object('{"a": 1}')[0] == {"a": 1}
    assert parse_json_object('Sure!\n```json\n{"a": 1}\n```')[0] == {"a": 1}
    assert parse_json_object('text {"a": 1} tail')[0] == {"a": 1}
    assert parse_json_object("nope")[1] == "invalid_json"
    assert parse_json_object("[1,2]")[1] == "json_not_object"
    assert parse_json_object("")[1] == "empty_output"


def test_schema_validation():
    assert validate_against_schema({"a": 1}, SCHEMA) == []
    assert validate_against_schema({}, SCHEMA)
    assert validate_against_schema({"a": True}, SCHEMA)            # bool is not integer
    assert validate_against_schema({"a": 1, "b": "z"}, SCHEMA)      # enum


def test_field_match_normalisation_and_partial_quality():
    spec = {"method": "field_match", "normalise": {"phone": "digits"}}
    schema = {"type": "object", "required": ["name", "phone"], "properties": {"name": {"type": "string"}, "phone": {"type": "string"}}}
    ok = evaluate_output({"name": " ACME inc. ", "phone": "+44 (0)20-7946"}, spec, schema, {"name": "acme inc", "phone": "+44 020 7946"})
    assert ok.success and ok.quality == 1.0
    part = evaluate_output({"name": "x", "phone": "+44 020 7946"}, spec, schema, {"name": "acme", "phone": "+44 020 7946"})
    assert not part.success and part.quality == 0.5


def test_lists_numbers_bools():
    spec = {"method": "field_match"}
    schema = {"type": "object"}
    assert evaluate_output({"l": ["B", "a"], "n": 2.0, "f": False}, spec, schema, {"l": ["a", "b"], "n": 2, "f": False}).success
    assert not evaluate_output({"l": ["a"]}, spec, schema, {"l": ["a", "b"]}).success
    assert not evaluate_output({"f": 0}, spec, schema, {"f": False}).success


def test_rules_and_invalid_output():
    spec = {"method": "rules", "rules": [{"type": "max_words", "field": "s", "value": 3},
                                         {"type": "contains_any", "field": "s", "values": ["delay"]}]}
    schema = {"type": "object", "required": ["s"], "properties": {"s": {"type": "string"}}}
    assert evaluate_output({"s": "a delay"}, spec, schema, {}).success
    r = evaluate_output({"s": "a very long delay text"}, spec, schema, {})
    assert not r.success and r.quality == 0.5
    n = evaluate_output(None, spec, schema, {})
    assert not n.success and not n.valid_json and n.quality == 0.0


def test_schema_failure_blocks_success():
    spec = {"method": "field_match"}
    schema = {"type": "object", "required": ["a", "b"]}
    assert not evaluate_output({"a": 1}, spec, schema, {"a": 1}).success
