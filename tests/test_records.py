import json

import pytest

from eviloom.memory import records as R


def test_media_and_email_rendering():
    entry = {"image_path": "x/20240501_120000.jpg", "timestamp": "2024-05-01 12:00:00", "location_name": "Porto",
             "short_caption": "s", "caption": "c", "ocr_text": None, "tags": ["a", "b"]}
    assert R.render_media_record(entry, "20240501_120000", "image") == (
        "ID: 20240501_120000\nType: image\nTimestamp: 2024-05-01 12:00:00\nLocation: Porto\n"
        "Short Caption: s\nCaption: c\nOCR: \nTags: a, b")
    assert R.render_email_record({"id": "email1", "timestamp": "t", "short_summary": "s", "detail": "d"}) == (
        "ID: email1\nTimestamp: t\nSummary: s\nDetail: d")


def test_corpus_order_and_card_deduplication(memory, tmp_path):
    cards = tmp_path / "cards.json"
    cards.write_text(json.dumps([{"id": "tier__a", "modality": "tier", "text": "A"},
                                 {"id": "tier__a", "modality": "tier", "text": "dup"},
                                 {"id": "email0", "modality": "tier", "text": "clash"}]))
    corpus = R.load_corpus(memory.images, memory.videos, memory.emails, cards=cards)
    assert corpus.modalities == ["image"] * 8 + ["video"] * 2 + ["email"] * 3 + ["tier"]
    assert corpus.base_size == 13 and corpus.ids[-1] == "tier__a" and corpus.texts[-1] == "A"
    assert corpus.index_of["email0"] == 10
    assert corpus.fingerprint == R.order_fingerprint(corpus.ids)


def test_metadata_indexes(memory):
    dates = R.build_date_index(memory.images, memory.videos, memory.emails)
    cities = R.build_city_index(memory.images, memory.videos, memory.emails)
    assert str(dates["20240501_100000"]) == "2024-05-01" and str(dates["email1"]) == "2024-04-21"
    assert cities["20240501_120000"] == "porto, portugal" and cities["email0"] == ""


def test_image_catalog_is_strict(tmp_path):
    good = [{"image_path": "a/x.jpg", "timestamp": "2024-01-01 10:00:00", "city": " Porto "}]
    path = tmp_path / "images.json"
    path.write_text(json.dumps(good))
    assert R.build_image_catalog(path)["x"][1] == "porto"
    for bad in ([{**good[0], "timestamp": "2024-01-01"}], [{**good[0], "city": ""}], good + good):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            R.build_image_catalog(path)
