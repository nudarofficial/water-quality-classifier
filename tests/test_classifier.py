import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from water_quality_classifier import EXAMPLE_SAMPLES, classify, load_data, train_model


def who_rule(ph, turbidity, tds):
    """Labelling rule used to build the dataset."""
    return int(6.5 <= ph <= 8.5 and turbidity < 4 and tds < 600)


def test_dataset_shape_and_balance():
    X, Y = load_data()
    assert len(X) == 30
    assert all(len(row) == 3 for row in X)
    assert Y.count(1) == 15 and Y.count(0) == 15


def test_labels_follow_rule():
    X, Y = load_data()
    assert all(who_rule(*x) == y for x, y in zip(X, Y))


def test_split_and_accuracy_range():
    X, Y = load_data()
    _, Y_test, Y_pred, accuracy = train_model(X, Y)
    assert len(Y_test) == 9 and len(Y_pred) == 9
    assert set(Y_pred) <= {0, 1}
    assert 0.0 <= accuracy <= 1.0


def test_model_beats_majority_baseline():
    from evaluate import cross_validate

    X, Y = load_data()
    baseline_acc, model_acc, fold_scores = cross_validate(X, Y)
    assert len(fold_scores) == 5
    assert model_acc > baseline_acc


def test_confusion_matrix_covers_test_set():
    from evaluate import split_report

    X, Y = load_data()
    matrix, precision, recall = split_report(X, Y)
    assert matrix.shape == (2, 2) and matrix.sum() == 9
    assert 0.0 <= precision <= 1.0 and 0.0 <= recall <= 1.0


def test_example_predictions():
    X, Y = load_data()
    model, *_ = train_model(X, Y)
    assert classify(model, EXAMPLE_SAMPLES) == ["Safe", "Not Safe", "Safe"]


def test_chart_has_one_point_per_sample():
    from plot_samples import build_svg

    X, Y = load_data()
    svg = build_svg(X, Y)
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    assert svg.count("<circle") == len(X) + 2  # 30 points + 2 legend markers
