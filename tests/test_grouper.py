import pytest
from grouper import group_pages


def test_empty_input_returns_empty():
    assert group_pages([]) == []


def test_single_group():
    pages = [{"page": 1, "group": "A"}, {"page": 2, "group": "A"}]
    result = group_pages(pages)
    assert result == [{"group": "A", "pages": [1, 2]}]


def test_multiple_groups_preserve_encounter_order():
    pages = [
        {"page": 1, "group": "Invoice-001"},
        {"page": 2, "group": "Invoice-001"},
        {"page": 3, "group": "Invoice-002"},
    ]
    result = group_pages(pages)
    assert result[0] == {"group": "Invoice-001", "pages": [1, 2]}
    assert result[1] == {"group": "Invoice-002", "pages": [3]}


def test_unmatched_pages_appended_last():
    pages = [
        {"page": 1, "group": "A"},
        {"page": 2, "group": None},
        {"page": 3, "group": None},
    ]
    result = group_pages(pages)
    assert result[0] == {"group": "A", "pages": [1]}
    assert result[1] == {"unmatched_pages": [2, 3]}


def test_all_unmatched():
    pages = [{"page": 1, "group": None}, {"page": 2, "group": None}]
    result = group_pages(pages)
    assert result == [{"unmatched_pages": [1, 2]}]


def test_no_unmatched_key_when_all_matched():
    pages = [{"page": 1, "group": "A"}]
    result = group_pages(pages)
    assert len(result) == 1
    assert "unmatched_pages" not in result[0]


def test_missing_page_key_raises():
    with pytest.raises(KeyError):
        group_pages([{"group": "A"}])  # no "page" key


def test_duplicate_page_numbers_are_preserved():
    """Duplicates from caller bugs are passed through, not silently deduplicated.
    The grouper does not validate uniqueness — that's the caller's responsibility."""
    pages = [
        {"page": 1, "group": "A"},
        {"page": 1, "group": "A"},  # duplicate
    ]
    result = group_pages(pages)
    assert result == [{"group": "A", "pages": [1, 1]}]


def test_missing_group_key_treated_as_unmatched():
    """A dict with no 'group' key at all should behave like group=None."""
    pages = [{"page": 1}]  # no "group" key
    result = group_pages(pages)
    assert result == [{"unmatched_pages": [1]}]
