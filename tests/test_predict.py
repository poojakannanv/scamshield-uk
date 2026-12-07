"""Tests for the plain-Python predictor.

The first tests use a tiny hand-made model so the maths can be checked
by hand. The last ones use the real exported model/model.json.
"""

import math

import pytest

from scamshield.predict import MODEL_PATH, load_model, predict, terms_in

TINY = {
    "threshold": 0.5,
    "intercept": -1.0,
    "terms": {
        "refund": [2.0, 3.0],
        "xxurl": [1.0, 4.0],
        "see you": [1.5, -2.0],
    },
}


def test_terms_include_words_and_pairs():
    counts = terms_in("See you at the pub")
    assert counts["see"] == 1
    assert counts["see you"] == 1
    assert counts["the pub"] == 1


def test_links_become_one_token():
    assert terms_in("claim at https://hmrc-refund.example/now")["xxurl"] == 1


def test_probability_matches_hand_calculation():
    # "refund" weight 2.0 and "xxurl" weight 1.0, scaled to length 1
    length = math.sqrt(2.0**2 + 1.0**2)
    score = (2.0 / length) * 3.0 + (1.0 / length) * 4.0 - 1.0
    expected = 1 / (1 + math.exp(-score))

    result = predict("Refund https://hmrc-refund.example", TINY)

    assert result["probability"] == pytest.approx(expected)
    assert result["is_scam"] is True
    assert [t["term"] for t in result["top_terms"]] == ["refund", "xxurl"]


def test_unknown_words_fall_back_to_the_intercept():
    result = predict("zzzz qqqq", TINY)
    assert result["probability"] == pytest.approx(1 / (1 + math.exp(1.0)))
    assert result["is_scam"] is False
    assert result["top_terms"] == []


def test_negative_terms_are_not_listed_as_red_flags():
    result = predict("see you", TINY)
    assert result["top_terms"] == []


needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="model/model.json not exported")


@needs_model
def test_real_model_flags_an_obvious_scam():
    text = "HMRC: You are due a tax refund of £320. Claim now at https://hmrc-claims.example"
    assert predict(text, load_model())["is_scam"] is True


@needs_model
def test_real_model_passes_an_everyday_message():
    text = "Running ten minutes late, save me a seat and order me a coffee"
    assert predict(text, load_model())["is_scam"] is False
