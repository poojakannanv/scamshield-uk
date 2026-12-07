"""Score a message with the exported model, using only the standard library.

The trained scikit-learn pipeline is exported to model/model.json
(see scamshield/export.py). This module repeats the same maths in plain
Python, so the deployed API needs no scikit-learn or numpy:

    1. normalise the text          (same function as training)
    2. split into words and pairs  (same rule as TfidfVectorizer)
    3. weight each term: (1 + ln(count)) * idf, then scale to length 1
    4. score = sum(weight * coefficient) + intercept
    5. probability = 1 / (1 + e^-score)
"""

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from scamshield.preprocess import prepare

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "model.json"

# The default scikit-learn token rule: words of two or more characters.
_TOKEN = re.compile(r"(?u)\b\w\w+\b")


@lru_cache(maxsize=1)
def load_model(path: Path = MODEL_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def terms_in(text: str) -> Counter:
    """Count single words and pairs of neighbouring words."""
    words = _TOKEN.findall(prepare(text))
    pairs = [f"{a} {b}" for a, b in zip(words, words[1:])]
    return Counter(words + pairs)


def predict(text: str, model: dict | None = None, top: int = 5) -> dict:
    """Return the scam probability and the terms that raised it most."""
    model = model or load_model()
    known = model["terms"]  # term -> [idf, coefficient]

    weights = {
        term: (1.0 + math.log(count)) * known[term][0]
        for term, count in terms_in(text).items()
        if term in known
    }
    length = math.sqrt(sum(w * w for w in weights.values()))

    contributions = {
        term: (weight / length) * known[term][1] for term, weight in weights.items()
    }
    score = sum(contributions.values()) + model["intercept"]
    probability = 1.0 / (1.0 + math.exp(-score))

    raised = sorted(contributions.items(), key=lambda item: item[1], reverse=True)
    return {
        "probability": probability,
        "is_scam": probability >= model["threshold"],
        "top_terms": [
            {"term": term, "contribution": round(value, 4)}
            for term, value in raised[:top]
            if value > 0
        ],
    }
