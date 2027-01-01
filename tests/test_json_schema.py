import json
import re

import pytest
from pydantic import BaseModel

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


def test_uri_format_index():
    from outlines_core import Index, Vocabulary

    schema = json.dumps({"type": "string", "format": "uri"})
    vocabulary = Vocabulary(256, {bytes([i]): [i] for i in range(256)})
    index = Index(build_regex_from_schema(schema), vocabulary)

    def accepts(index, serialized):
        state = index.get_initial_state()
        for token in serialized.encode("utf-8"):
            if token not in index.get_allowed_tokens(state):
                return False
            state = index.get_next_state(state, token)
        return index.is_final_state(state)

    for value in (
        "file:///tmp/a",
        "gs://bucket/object",
        "mailto:me@example.com",
        "http://127.0.0.1:8000/",
        "http://[::1]:8080/",
        "http://example.com/?q=a%20b#fragment",
    ):
        assert accepts(index, json.dumps(value, ensure_ascii=False)), value

    for value in (
        "//example.com",
        "http://example.com/%6G",
        "http://[::ffff:01.2.3.4]",
        "http://example.com/a b",
        'http://example.com/a"b',
        "http://example.com/a\\b",
    ):
        assert not accepts(index, json.dumps(value, ensure_ascii=False)), value

    array_schema = json.dumps(
        {"type": "array", "items": {"type": "string", "format": "uri"}}
    )
    array_index = Index(build_regex_from_schema(array_schema), vocabulary)
    assert accepts(array_index, '["https://example.com/a","urn:example:b"]')
    assert not accepts(array_index, '["https://example.com/a","not-a-uri"]')
    assert not accepts(array_index, '["https://example.com/a",null]')

    object_schema = json.dumps(
        {
            "type": "object",
            "properties": {
                "u": {"type": "string", "format": "uri"},
                "n": {"type": "integer"},
            },
            "required": ["u", "n"],
        }
    )
    object_index = Index(build_regex_from_schema(object_schema), vocabulary)
    assert accepts(object_index, '{"u":"https://example.com/a","n":1}')
    assert not accepts(object_index, '{"u":"https://example.com/a"b","n":1}')
