"""Train the sign classifier from every data/*.csv and save it to models/.

data/my_signs.csv   your own samples (collect.py)
data/asl_now.csv    the ASLNow! open dataset (import_dataset.py)
"""

from __future__ import annotations

import csv
import pickle
from collections import Counter

import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CLASSIFIER_PATH, DATA_DIR, MODELS_DIR, ROW_LEN, landmarks_to_features

# Camera shapes to try when a sample's shape is unknown (4:3 webcam, 16:9 MacBook).
GUESS_ASPECTS = (4 / 3, 16 / 9)


def load_rows():
    files = sorted(DATA_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(
            f"No data in {DATA_DIR}. Run: python import_dataset.py  and/or  python collect.py"
        )
    rows = []
    for path in files:
        n = 0
        with path.open() as f:
            for row in csv.reader(f):
                if len(row) == ROW_LEN:
                    rows.append(row)
                    n += 1
        print(f"  {path.name}: {n} samples")
    return rows


def featurize(rows):
    """Each sample becomes several training rows: mirrored (so left and right
    hands both work) and, if the camera shape is unknown, each guessed shape."""
    X, y = [], []
    for label, hand, aspect, *values in rows:
        lm = np.array(values, dtype=np.float32)
        aspects = (float(aspect),) if float(aspect) > 0 else GUESS_ASPECTS
        for a in aspects:
            for mirror in (False, True):
                X.append(landmarks_to_features(lm, hand or None, a, mirror))
                y.append(label)
    return np.array(X), np.array(y)


def build_model():
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600, early_stopping=True, random_state=0),
    )


def main():
    print("Loading data:")
    rows = load_rows()
    counts = Counter(r[0] for r in rows)
    print(f"{len(rows)} samples, {len(counts)} signs:", dict(sorted(counts.items())))
    if len(counts) < 2:
        raise SystemExit("Need at least 2 different signs to train.")

    if min(counts.values()) >= 5:
        # Split before augmenting, so copies of a test sample never end up in training.
        train_rows, test_rows = train_test_split(
            rows, test_size=0.2, stratify=[r[0] for r in rows], random_state=0
        )
        model = build_model().fit(*featurize(train_rows))
        X_te, y_te = featurize(test_rows)
        print("\nAccuracy per sign on held-out samples:")
        print(classification_report(y_te, model.predict(X_te), zero_division=0))

    model = build_model().fit(*featurize(rows))  # final model uses all data
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with CLASSIFIER_PATH.open("wb") as f:
        pickle.dump(model, f)
    print(f"Saved classifier to {CLASSIFIER_PATH}")
    print("Next: python app.py")


if __name__ == "__main__":
    main()
