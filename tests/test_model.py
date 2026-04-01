from model import parse_page_output


def test_parse_valid_json():
    raw = '{"group": "Invoice-001"}'
    result = parse_page_output(raw, page_num=1)
    assert result == {"page": 1, "group": "Invoice-001", "_parse_failed": False}


def test_parse_strips_markdown_fences():
    raw = '```json\n{"group": "Chapter-2"}\n```'
    result = parse_page_output(raw, page_num=2)
    assert result["group"] == "Chapter-2"
    assert result["_parse_failed"] is False


def test_parse_null_group():
    raw = '{"group": null}'
    result = parse_page_output(raw, page_num=3)
    assert result["group"] is None
    assert result["_parse_failed"] is False


def test_parse_invalid_json_sets_flag():
    raw = "I cannot determine the group for this page."
    result = parse_page_output(raw, page_num=4)
    assert result["group"] is None
    assert result["_parse_failed"] is True


def test_parse_empty_group_string_treated_as_none():
    raw = '{"group": ""}'
    result = parse_page_output(raw, page_num=5)
    assert result["group"] is None
    assert result["_parse_failed"] is False  # JSON parsed OK; empty string normalised to None
