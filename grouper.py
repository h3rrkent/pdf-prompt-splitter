def group_pages(pages: list[dict]) -> list[dict]:
    """Group per-page inference results by group label.

    Args:
        pages: List of {"page": int, "group": str | None} dicts.
               "page" key is required; raises KeyError if missing.

    Returns:
        List of {"group": str, "pages": [int]} dicts in encounter order,
        with an optional trailing {"unmatched_pages": [int]} entry.
    """
    groups: dict[str, list[int]] = {}
    unmatched: list[int] = []

    for item in pages:
        page_num = item["page"]  # required — raises KeyError if missing
        label = item.get("group")
        if label is None:
            unmatched.append(page_num)
        else:
            groups.setdefault(label, []).append(page_num)

    result = [{"group": k, "pages": v} for k, v in groups.items()]
    if unmatched:
        result.append({"unmatched_pages": unmatched})
    return result
