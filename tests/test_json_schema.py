import json
import re

import pytest
from pydantic import BaseModel

from outlines_core import Guide, Index, Vocabulary
from outlines_core.json_schema import build_regex_from_schema


def test_build_regex_from_json_schema():
    class FooBar(BaseModel):
        foo: int
        bar: str

    schema = json.dumps(FooBar.model_json_schema())

    regex = build_regex_from_schema(schema)
    expected = """{"foo" : 4 ,"bar":"baz    baz baz bar"}"""
    assert re.fullmatch(regex, expected)

    # any whitespace pattern can be used
    regex = build_regex_from_schema(schema, r"[\n ]*")
    expected = """{     "foo"   :   4, \n\n\n   "bar": "baz    baz baz bar"\n\n}"""
    assert re.fullmatch(regex, expected)


def test_invalid_json():
    with pytest.raises(
        TypeError,
        match="Expected a valid JSON string.",
    ):
        build_regex_from_schema("{'name':")


def test_types_presence_and_not_emptyness():
    from outlines_core.json_schema import (
        BOOLEAN,
        DATE,
        DATE_TIME,
        EMAIL,
        INTEGER,
        NULL,
        NUMBER,
        STRING,
        STRING_INNER,
        TIME,
        URI,
        UUID,
        WHITESPACE,
    )

    assert BOOLEAN
    assert DATE
    assert DATE_TIME
    assert EMAIL
    assert INTEGER
    assert NULL
    assert NUMBER
    assert STRING
    assert STRING_INNER
    assert TIME
    assert URI
    assert UUID
    assert WHITESPACE


@pytest.mark.parametrize(
    "bounds, valid, invalid",
    [
        ({}, ["[]", "[0]", "[0,1]", "[0,1,null]"], ["[1]", "[0,2]", "[0,]"]),
        ({"items": False}, ["[]", "[0]", "[0,1]"], ["[0,1,2]"]),
        ({"minItems": 1, "maxItems": 1}, ["[0]"], ["[]", "[0,1]"]),
        ({"minItems": 1.0, "maxItems": 1.0}, ["[0]"], ["[]", "[0,1]"]),
        ({"maxItems": 0}, ["[]"], ["[0]"]),
        (
            {"items": {"const": 2}, "minItems": 3, "maxItems": 4},
            ["[0,1,2]", "[0, 1, 2, 2]"],
            ["[0,1]", "[0,2,2]", "[0,1,3]", "[0,1,2,2,2]"],
        ),
    ],
)
def test_prefix_items(bounds, valid, invalid):
    schema = {"prefixItems": [{"const": 0}, {"const": 1}], **bounds}
    pattern = re.compile(build_regex_from_schema(json.dumps(schema)))
    for text in valid:
        assert pattern.fullmatch(text), text
    for text in invalid:
        assert not pattern.fullmatch(text), text


@pytest.mark.parametrize(
    "schema",
    [
        {"prefixItems": [True, True], "minItems": 3, "items": False},
        {"prefixItems": [True, False], "minItems": 2},
    ],
)
def test_unsatisfiable_prefix_items(schema):
    with pytest.raises(ValueError, match="No array length satisfies minItems"):
        build_regex_from_schema(json.dumps(schema))


def test_empty_prefix_items_rejected():
    # Draft 2020-12 requires a nonempty prefix, even with an items schema.
    schema = {"prefixItems": [], "items": {"const": 2}, "minItems": 1}
    with pytest.raises(ValueError, match="Unsupported JSON Schema structure"):
        build_regex_from_schema(json.dumps(schema))


def test_partial_prefix_with_typed_tail():
    schema = {
        "prefixItems": [{"const": 0}, {"const": 1}],
        "minItems": 1,
        "items": {"const": 2},
    }
    regex = build_regex_from_schema(json.dumps(schema))
    valid = ["[0]", "[0,1]", "[0,1,2]", "[0,1,2,2]"]
    invalid = ["[]", "[0,2]", "[0,1,3]"]
    tokens = {text: [i] for i, text in enumerate(valid + invalid)}
    guide = Guide(Index(regex, Vocabulary(len(tokens), tokens)))
    assert set(guide.get_tokens()) == set(range(len(valid)))


def test_prefix_items_guide_accepts_empty_array():
    regex = build_regex_from_schema('{"prefixItems": [{"const": 0}]}')
    guide = Guide(Index(regex, Vocabulary(3, {"[]": [0], "[0]": [1], "[1]": [2]})))
    assert set(guide.get_tokens()) == {0, 1}
    guide.advance(0)
    assert guide.is_finished()


def test_false_prefix_item_limits_length():
    regex = build_regex_from_schema('{"prefixItems": [true, false]}')
    assert re.fullmatch(regex, "[]")
    assert re.fullmatch(regex, "[null]")
    assert not re.fullmatch(regex, "[null,1]")


def test_long_optional_prefix():
    schema = {"prefixItems": [{"const": 0}] * 300, "items": False}
    regex = build_regex_from_schema(json.dumps(schema))
    tokens = {"[]": [0], "[0]": [1], "[1]": [2]}
    guide = Guide(Index(regex, Vocabulary(3, tokens)))
    assert set(guide.get_tokens()) == {0, 1}
    assert re.fullmatch(regex, json.dumps([0] * 300))
    assert not re.fullmatch(regex, json.dumps([0] * 301))


@pytest.mark.parametrize("width", [2, 65])
def test_nested_optional_prefixes(width):
    schema = {"const": 0}
    for level in range(12):
        schema = {
            "prefixItems": [schema] + [{"const": 1}] * (width - 1),
            "items": False,
        }
        if level == 5:
            half_size = len(build_regex_from_schema(json.dumps(schema)))
    regex = build_regex_from_schema(json.dumps(schema))
    assert len(regex) <= 2 * half_size  # Doubling depth must not double each child.
    assert re.fullmatch(regex, "[" * 12 + "0" + "]" * 12)


@pytest.mark.parametrize("bound", [2**32, 2**32 + 1])
def test_unsupported_prefix_tail_bound(bound):
    schema = {
        "prefixItems": [{"const": 0}],
        "items": {"const": 1},
        "maxItems": bound,
    }
    with pytest.raises(ValueError, match="array repetition count"):
        build_regex_from_schema(json.dumps(schema))


def test_nested_long_prefix_guide():
    items = [{"const": 0}] * 64
    inner = {"prefixItems": items, "items": False}
    schema = {"prefixItems": [*items[:-1], inner], "items": False}
    regex = build_regex_from_schema(json.dumps(schema))
    guide = Guide(Index(regex, Vocabulary(2, {"[]": [0], "[0]": [1]})))
    assert set(guide.get_tokens()) == {0, 1}
