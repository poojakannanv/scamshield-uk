"""Export the trained model to model/model.json and check it.

Run from the repository root, after training:
    uv run --group train python -m scamshield.train
    uv run --group train python -m scamshield.export

The export keeps only what prediction needs: for every term, its idf
weight and its logistic regression coefficient, plus the intercept.
The check then scores real messages with both scikit-learn and the
plain-Python predictor and fails if they ever disagree.
"""

import json
from pathlib import Path

import joblib

from scamshield.predict import predict
from scamshield.train import MODEL_DIR, load_uci, load_uk

JOBLIB_PATH = MODEL_DIR / "classifier.joblib"
JSON_PATH = MODEL_DIR / "model.json"
THRESHOLD = 0.5
TOLERANCE = 1e-9


def export(pipeline) -> dict:
    vectoriser = pipeline.named_steps["tfidfvectorizer"]
    classifier = pipeline.named_steps["logisticregression"]

    # prediction in predict.py assumes exactly these settings
    assert vectoriser.ngram_range == (1, 2)
    assert vectoriser.sublinear_tf and vectoriser.use_idf and vectoriser.norm == "l2"

    idf = vectoriser.idf_
    coefficients = classifier.coef_[0]
    terms = {
        term: [float(idf[index]), float(coefficients[index])]
        for term, index in sorted(vectoriser.vocabulary_.items())
    }
    return {
        "description": "TF-IDF (1-2 word terms) + logistic regression. term -> [idf, coefficient]",
        "threshold": THRESHOLD,
        "intercept": float(classifier.intercept_[0]),
        "terms": terms,
    }


def check(pipeline, model: dict, texts: list[str]) -> float:
    """Return the largest probability difference between the two predictors."""
    expected = pipeline.predict_proba(texts)[:, 1]
    worst = 0.0
    for text, want in zip(texts, expected):
        got = predict(text, model)["probability"]
        worst = max(worst, abs(got - float(want)))
    return worst


def main() -> None:
    pipeline = joblib.load(JOBLIB_PATH)
    model = export(pipeline)
    JSON_PATH.write_text(json.dumps(model, ensure_ascii=False) + "\n", encoding="utf-8")

    texts = load_uci()[0] + load_uk()[0]
    worst = check(pipeline, model, texts)

    size_kb = JSON_PATH.stat().st_size / 1024
    print(f"Exported {len(model['terms'])} terms to {JSON_PATH} ({size_kb:.0f} KB)")
    print(f"Checked {len(texts)} messages against scikit-learn")
    print(f"Largest probability difference: {worst:.2e}")
    if worst > TOLERANCE:
        raise SystemExit("FAILED: the exported model does not match scikit-learn")
    print("OK: the exported model matches scikit-learn")


if __name__ == "__main__":
    main()
