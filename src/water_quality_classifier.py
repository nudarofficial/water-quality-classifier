"""Water quality classification with Gaussian Naive Bayes.

Classifies a water sample as Safe (1) or Not Safe (0) from three
measurements: pH, turbidity (NTU) and total dissolved solids (TDS, mg/L).

Usage:
    python src/water_quality_classifier.py
    python src/water_quality_classifier.py --sample 7.2 0.8 300
"""

import argparse
import csv
from pathlib import Path

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "water_samples.csv"
LABELS = {1: "Safe", 0: "Not Safe"}

# Example samples that are not part of the dataset
EXAMPLE_SAMPLES = [
    [7.2, 0.8, 300],   # clear water, normal pH
    [5.6, 7.5, 1000],  # acidic, cloudy, salty
    [8.1, 2.8, 480],   # slightly high pH, still in range
]


def load_data(path=DATA_PATH):
    """Read the CSV file and return features X and labels Y as lists."""
    X, Y = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            X.append([float(row["ph"]), float(row["turbidity_ntu"]), float(row["tds_mg_l"])])
            Y.append(int(row["label"]))
    return X, Y


def train_model(X, Y, test_size=0.3, random_state=42):
    """Split the data, train the model and return it with the test results."""
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=test_size, random_state=random_state
    )
    model = GaussianNB()
    model.fit(X_train, Y_train)
    Y_pred = model.predict(X_test).tolist()
    accuracy = accuracy_score(Y_test, Y_pred)
    return model, Y_test, Y_pred, accuracy


def classify(model, samples):
    """Return 'Safe' or 'Not Safe' for each [pH, turbidity, TDS] sample."""
    return [LABELS[int(p)] for p in model.predict(samples)]


def main():
    parser = argparse.ArgumentParser(description="Classify water samples as Safe or Not Safe.")
    parser.add_argument(
        "--sample", nargs=3, type=float, metavar=("PH", "TURBIDITY", "TDS"),
        help="classify your own sample, e.g. --sample 7.2 0.8 300",
    )
    args = parser.parse_args()

    X, Y = load_data()
    model, Y_test, Y_pred, accuracy = train_model(X, Y)

    print(f"Dataset: {len(X)} samples | train: {len(X) - len(Y_test)} | test: {len(Y_test)}")
    print("Actual results    :", Y_test)
    print("Predicted results :", Y_pred)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print()

    samples = [args.sample] if args.sample else EXAMPLE_SAMPLES
    for i, (sample, result) in enumerate(zip(samples, classify(model, samples)), start=1):
        ph, turbidity, tds = sample
        print(f"Sample {i}: pH={ph:g}, Turbidity={turbidity:g} NTU, TDS={tds:g} mg/L -> {result}")


if __name__ == "__main__":
    main()
