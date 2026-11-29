"""Evaluate the classifier more carefully than a single 70/30 split.

Reports:
- a majority-class baseline (always predict the most common label)
- 5-fold stratified cross-validation accuracy for the baseline and the model
- a confusion matrix and precision/recall on the 70/30 test split,
  with focus on the "Not Safe" class: calling unsafe water "Safe" is the costly error.

Usage:
    python src/evaluate.py
"""

from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB

from water_quality_classifier import load_data, train_model


def cross_validate(X, Y, folds=5, random_state=42):
    """Return mean cross-validation accuracy for the baseline and the model."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    baseline = cross_val_score(DummyClassifier(strategy="most_frequent"), X, Y, cv=cv)
    model = cross_val_score(GaussianNB(), X, Y, cv=cv)
    return baseline.mean(), model.mean(), model


def split_report(X, Y):
    """Confusion matrix and Not Safe precision/recall on the standard 70/30 split."""
    _, Y_test, Y_pred, _ = train_model(X, Y)
    # Rows = actual, columns = predicted, order: Not Safe (0), Safe (1)
    matrix = confusion_matrix(Y_test, Y_pred, labels=[0, 1])
    precision = precision_score(Y_test, Y_pred, pos_label=0, zero_division=0)
    recall = recall_score(Y_test, Y_pred, pos_label=0, zero_division=0)
    return matrix, precision, recall


def main():
    X, Y = load_data()

    baseline_acc, model_acc, fold_scores = cross_validate(X, Y)
    print("5-fold stratified cross-validation (30 samples, 6 per fold)")
    print(f"  Baseline (always 'most frequent'): {baseline_acc:.2f}")
    print(f"  Gaussian Naive Bayes:              {model_acc:.2f}")
    print("  Accuracy per fold:", [round(float(s), 2) for s in fold_scores])
    print()

    matrix, precision, recall = split_report(X, Y)
    print("70/30 test split (9 samples)")
    print("  Confusion matrix (rows = actual, columns = predicted)")
    print("                 Not Safe  Safe")
    print(f"    Not Safe     {matrix[0][0]:>8}  {matrix[0][1]:>4}")
    print(f"    Safe         {matrix[1][0]:>8}  {matrix[1][1]:>4}")
    print(f"  Not Safe precision: {precision:.2f}")
    print(f"  Not Safe recall:    {recall:.2f}  (share of unsafe samples caught)")
    print()
    print("Note: the dataset is synthetic and labelled by a fixed rule, so these")
    print("scores show the workflow, not real-world performance.")


if __name__ == "__main__":
    main()
