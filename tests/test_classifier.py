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


def test_split_and_accuracy():
    X, Y = load_data()
    _, Y_test, Y_pred, accuracy = train_model(X, Y)
    assert len(Y_test) == 9
    assert Y_pred == Y_test
    assert accuracy == 1.0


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
