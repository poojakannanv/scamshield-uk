"""Train the scam classifier and report how well it works.

Run from the repository root:
    uv run --group train python -m scamshield.train

What it does:
1. Loads the UCI SMS Spam Collection and the UK-style examples.
2. Removes duplicates, then holds back 20% of UCI as a test set.
3. Trains two models and compares them:
     - baseline: UCI messages only
     - final:    UCI messages plus the UK examples
4. Scores both on the UCI test set and on the UK examples.
5. Saves the final model to model/classifier.joblib and the
   scores to model/metrics.json.
"""

import csv
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline

from scamshield.preprocess import prepare

ROOT = Path(__file__).resolve().parent.parent
UCI_PATH = ROOT / "data" / "raw" / "SMSSpamCollection"
UK_PATH = ROOT / "data" / "uk_examples" / "uk_examples.csv"
MODEL_DIR = ROOT / "model"

SEED = 42
UK_WEIGHT = 5.0  # each UK example counts as much as 5 UCI messages
UK_FOLDS = 5


def load_uci() -> tuple[list[str], list[int]]:
    """Return de-duplicated (texts, labels). Label 1 = spam, 0 = ham."""
    texts, labels, seen = [], [], set()
    for line in UCI_PATH.read_text(encoding="utf-8").splitlines():
        label, text = line.split("\t", 1)
        if text in seen:
            continue
        seen.add(text)
        texts.append(text)
        labels.append(1 if label == "spam" else 0)
    return texts, labels


def load_uk() -> tuple[list[str], list[int]]:
    with UK_PATH.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [1 if r["label"] == "spam" else 0 for r in rows]


def build_model() -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(
            preprocessor=prepare,
            ngram_range=(1, 2),  # single words and pairs of words
            min_df=2,  # ignore words that appear in only one message
            sublinear_tf=True,
        ),
        LogisticRegression(
            class_weight="balanced",  # spam is only ~13% of the data
            max_iter=1000,
            random_state=SEED,
        ),
    )


def fit(texts: list[str], labels: list[int], weights: list[float] | None = None) -> Pipeline:
    model = build_model()
    model.fit(texts, labels, logisticregression__sample_weight=weights)
    return model


def score(labels: list[int], predictions: list[int]) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", pos_label=1, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "precision": round(float(precision), 3),
        "recall": round(float(recall), 3),
        "f1": round(float(f1), 3),
        "scams_caught": int(tp),
        "scams_missed": int(fn),
        "genuine_flagged": int(fp),
        "genuine_passed": int(tn),
    }


def uk_predictions_with_training(
    train_texts: list[str], train_labels: list[int], uk_texts: list[str], uk_labels: list[int]
) -> list[int]:
    """Predict every UK example with a model that never saw that example.

    There are only 50 UK examples, too few for one fixed test split.
    Instead we split them into 5 folds: train on UCI plus 4 folds,
    predict the remaining fold, and repeat so each example is predicted once.
    """
    predictions = [0] * len(uk_texts)
    folds = StratifiedKFold(n_splits=UK_FOLDS, shuffle=True, random_state=SEED)
    for train_idx, test_idx in folds.split(uk_texts, uk_labels):
        texts = train_texts + [uk_texts[i] for i in train_idx]
        labels = train_labels + [uk_labels[i] for i in train_idx]
        weights = [1.0] * len(train_texts) + [UK_WEIGHT] * len(train_idx)
        model = fit(texts, labels, weights)
        for i, prediction in zip(test_idx, model.predict([uk_texts[i] for i in test_idx])):
            predictions[i] = int(prediction)
    return predictions


def main() -> None:
    uci_texts, uci_labels = load_uci()
    uk_texts, uk_labels = load_uk()

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        uci_texts, uci_labels, test_size=0.2, stratify=uci_labels, random_state=SEED
    )

    # Baseline: UCI only.
    baseline = fit(train_texts, train_labels)
    baseline_uci = score(test_labels, baseline.predict(test_texts))
    baseline_uk = score(uk_labels, baseline.predict(uk_texts))

    # Final: UCI plus UK examples.
    final_uk = score(
        uk_labels, uk_predictions_with_training(train_texts, train_labels, uk_texts, uk_labels)
    )
    final = fit(
        train_texts + uk_texts,
        train_labels + uk_labels,
        [1.0] * len(train_texts) + [UK_WEIGHT] * len(uk_texts),
    )
    final_uci = score(test_labels, final.predict(test_texts))

    metrics = {
        "data": {
            "uci_train": len(train_texts),
            "uci_test": len(test_texts),
            "uk_examples": len(uk_texts),
        },
        "baseline_uci_only": {"uci_test": baseline_uci, "uk_examples": baseline_uk},
        "final_uci_plus_uk": {"uci_test": final_uci, "uk_examples_5_fold": final_uk},
    }

    MODEL_DIR.mkdir(exist_ok=True)
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    joblib.dump(final, MODEL_DIR / "classifier.joblib")

    print(f"UCI train {len(train_texts)}, UCI test {len(test_texts)}, UK {len(uk_texts)}\n")
    header = f"{'':34}{'precision':>10}{'recall':>8}{'f1':>7}{'missed':>8}{'false alarms':>14}"
    print(header)
    for name, result in [
        ("Baseline on UCI test", baseline_uci),
        ("Baseline on UK examples", baseline_uk),
        ("Final on UCI test", final_uci),
        ("Final on UK examples (5-fold)", final_uk),
    ]:
        print(
            f"{name:34}{result['precision']:>10.3f}{result['recall']:>8.3f}{result['f1']:>7.3f}"
            f"{result['scams_missed']:>8}{result['genuine_flagged']:>14}"
        )
    print(f"\nSaved {MODEL_DIR / 'classifier.joblib'} and metrics.json")


if __name__ == "__main__":
    main()
