from datetime import datetime

import pytest

from eviloom.completion import complete_local_evidence


def _t(value):
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")


CATALOG = {
    "anchor-b": (_t("2024-01-01 10:10:00"), "city"),
    "anchor-a": (_t("2024-01-01 10:00:00"), "city"),
    "same-delta-a": (_t("2024-01-01 10:09:00"), "city"),
    "same-delta-b": (_t("2024-01-01 10:11:00"), "city"),
    "near-a": (_t("2024-01-01 10:01:00"), "city"),
    "far": (_t("2024-01-01 10:30:01"), "city"),
    "other-city": (_t("2024-01-01 10:10:00"), "elsewhere"),
}


def test_order_deduplication_and_cap():
    plan = complete_local_evidence(["anchor-b", "missing", "anchor-a", "anchor-b"], ["anchor-a", "anchor-b"], CATALOG,
                                   window_minutes=15, per_anchor=3, max_added=3)
    assert plan.anchors == ["anchor-b", "anchor-a"]
    # All three are 60 s from their nearest anchor and first proposed by anchor-b, so IDs break the tie.
    assert plan.added_ids == ["near-a", "same-delta-a", "same-delta-b"]
    assert [row["append_order"] for row in plan.added] == [1, 2, 3]
    near = plan.added[0]
    assert near["first_anchor_id"] == "anchor-b" and near["min_abs_delta_seconds"] == 60.0


def test_min_delta_and_first_anchor_are_independent():
    catalog = {"anchor-early": (_t("2024-01-01 10:00:00"), "city"), "anchor-late": (_t("2024-01-01 10:07:00"), "city"),
               "shared": (_t("2024-01-01 10:08:00"), "city"), "later": (_t("2024-01-01 10:06:00"), "city")}
    plan = complete_local_evidence(["anchor-early", "anchor-late"], ["anchor-early", "anchor-late"], catalog, max_added=6)
    shared = next(row for row in plan.added if row["id"] == "shared")
    assert shared["min_abs_delta_seconds"] == 60.0 and shared["first_anchor_order"] == 0


def test_window_is_inclusive_and_city_must_match():
    catalog = {"anchor": (_t("2024-01-01 10:00:00"), "c"), "edge": (_t("2024-01-01 10:15:00"), "c"),
               "late": (_t("2024-01-01 10:15:01"), "c"), "elsewhere": (_t("2024-01-01 10:01:00"), "d")}
    plan = complete_local_evidence(["anchor"], ["anchor"], catalog, window_minutes=15, per_anchor=3, max_added=6)
    assert plan.added_ids == ["edge"]


def test_only_candidate_images_are_anchors():
    plan = complete_local_evidence(["anchor-a", "email1"], ["email1"], CATALOG)
    assert plan.anchors == [] and plan.added_ids == []


def test_invalid_arguments():
    with pytest.raises(ValueError):
        complete_local_evidence([], [], CATALOG, window_minutes=-1)
    with pytest.raises(ValueError):
        complete_local_evidence([], [], CATALOG, max_added=-1)
