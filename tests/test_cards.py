from eviloom.memory.cards.format import assemble_cards
from eviloom.memory.cards.merchant import build_merchant_cards, normalise_merchant, transaction_candidates
from eviloom.memory.cards.persona import build_persona
from eviloom.memory.cards.place import build_place_cards
from eviloom.utils import write_json


def test_merchant_and_trip_spend_cards():
    txns = {
        "e1": {"email_id": "e1", "ts": "2024-08-10", "is_transaction": True, "merchant": "amazon.co.uk", "total": 15.5,
               "currency": "GBP", "category": "shopping", "items": "cable"},
        "e2": {"email_id": "e2", "ts": "2024-08-12", "is_transaction": True, "merchant": "Amazon", "total": 24.5,
               "currency": "GBP", "category": "shopping", "items": "adapter"},
        "e3": {"email_id": "e3", "ts": "2024-09-01", "is_transaction": False, "merchant": "Newsletter", "total": 99.0},
    }
    trips = [{"trip_id": "trip__2024-08-10__bangkok", "city": "bangkok", "date_lo": "2024-08-09", "date_hi": "2024-08-15"}]
    out = build_merchant_cards(txns, trips=trips)
    assert out["n_txns"] == 2 and out["grand_total"] == 40.0
    [merchant] = out["merchant_cards"]
    assert merchant["merchant"] == "Amazon" and merchant["total"] == 40.0 and merchant["txn_ids"] == ["e1", "e2"]
    [trip] = out["trip_spend_cards"]
    assert trip["total"] == 40.0 and trip["card"].startswith("Trip to Bangkok 2024-08-09..2024-08-15: GBP 40.0")


def test_transaction_candidates_need_a_keyword_and_an_amount():
    emails = [{"id": "a", "short_summary": "Your order", "detail": "Total £12.50"},
              {"id": "b", "short_summary": "Your order", "detail": "no amount"},
              {"id": "c", "short_summary": "Hello", "detail": "€5"}]
    assert [e["id"] for e in transaction_candidates(emails)] == ["a"]
    assert normalise_merchant("www.shop.co.uk/basket") == "Www.Shop"


def test_place_and_venue_cards():
    media = [{"city": "Cambridge, UK", "timestamp": f"2024-05-0{d} 09:00:00",
              "location_name": "Peterhouse Chapel, Cambridge"} for d in range(1, 7)]
    media.append({"city": "London, UK", "timestamp": "2024-06-10 15:00:00", "location_name": "King's Cross"})
    out = build_place_cards(media)
    assert out["home"] == "Cambridge"
    assert [(c["place"], c["tag"]) for c in out["place_cards"]] == [("Cambridge", "HOME"), ("London", "visited")]
    assert out["place_cards"][0]["visits"] == [("2024-05-01", "2024-05-06", 6)]
    assert [v["venue"] for v in out["venue_cards"]] == ["Peterhouse Chapel"]


def test_card_records_keep_the_original_identifiers(tmp_path):
    merchant = {"merchant_cards": [{"merchant": "Amazon", "total": 40.0, "currency": "GBP", "n": 2,
                                    "date_lo": "2024-08-10", "date_hi": "2024-08-12", "txn_ids": ["e1"], "card": "x"}],
                "trip_spend_cards": [{"city": "bangkok", "total": 40.0, "n": 2, "card": "t1"},
                                     {"city": "rome", "total": 9.0, "n": 1, "card": "t2"}]}
    place = {"place_cards": [{"place": "Cambridge", "tag": "HOME", "n": 7, "visits": []}],
             "venue_cards": [{"venue": "Peterhouse Chapel", "n": 6}, {"venue": "King's Cross", "n": 5}]}
    write_json(tmp_path / "m.json", merchant)
    write_json(tmp_path / "p.json", place)
    ids = [c["id"] for c in assemble_cards(merchant=tmp_path / "m.json", place=tmp_path / "p.json")]
    # Trip-spend cards have no merchant and venue cards no place, so each group shares one identifier.
    assert ids == ["tier__merchant__amazon", "tier__merchant__unknown", "tier__place__cambridge",
                   "tier__place__unknown_place"]


def test_persona_secondary_home_needs_home_activity_captions():
    media = ([{"city": "Cambridge, UK", "timestamp": f"2024-05-0{d} 10:00:00", "caption": "cooking at home",
               "short_caption": "home"} for d in range(1, 7)]
             + [{"city": "Shanghai, China", "timestamp": f"2024-06-0{d} 10:00:00", "caption": "my apartment kitchen",
                 "short_caption": "at home"} for d in range(1, 5)]
             + [{"city": "London, UK", "timestamp": f"2024-07-0{d} 12:00:00", "caption": "museum visit",
                 "short_caption": "gallery"} for d in range(1, 6)])
    emails = [{"id": "e1", "timestamp": "2024-01-01", "short_summary": "Wi-Fi router setup", "detail": "static ip"},
              {"id": "e2", "timestamp": "2024-01-02", "short_summary": "Dinner", "detail": "see you"}]
    persona = build_persona(media, emails)
    home, timeline, config = persona["blocks"]
    # London has more items than Shanghai, but only Shanghai has captions about being at home.
    assert persona["home_keys"] == ["cambridge", "shanghai"]
    assert home["value"] == ("Primary home: Cambridge (6 items, 40% of geotagged corpus).\n"
                             "Secondary home: Shanghai (4 home-activity items).")
    assert timeline["value"] == "Trips (absolute dates):\n- 2024-07-01..2024-07-05  London (5 items)"
    assert config["value"] == "- candidate [e1 2024-01-01]: Wi-Fi router setup"
