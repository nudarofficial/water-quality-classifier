"""Plot the dataset (turbidity vs TDS) and save it to assets/samples_scatter.png."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from water_quality_classifier import load_data

OUT = Path(__file__).resolve().parent.parent / "assets" / "samples_scatter.png"


def main():
    X, Y = load_data()
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    for label, name, color in [(1, "Safe", "#2E9E6A"), (0, "Not Safe", "#C8553D")]:
        pts = [x for x, y in zip(X, Y) if y == label]
        ax.scatter([p[1] for p in pts], [p[2] for p in pts], s=45, color=color, label=name)
    ax.set_xlabel("Turbidity (NTU)")
    ax.set_ylabel("TDS (mg/L)")
    ax.set_title("Water samples: turbidity vs total dissolved solids")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
