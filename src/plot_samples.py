"""Plot the dataset (turbidity vs TDS) as an SVG chart: assets/samples_scatter.svg.

Pure Python, no plotting library needed.
"""

from pathlib import Path

from water_quality_classifier import load_data

OUT = Path(__file__).resolve().parent.parent / "assets" / "samples_scatter.svg"

W, H = 720, 440
LEFT, RIGHT, TOP, BOTTOM = 80, 30, 50, 70
X_MAX, Y_MAX = 13, 1600
COLORS = {1: "#2E9E6A", 0: "#C8553D"}


def sx(v):
    return LEFT + v / X_MAX * (W - LEFT - RIGHT)


def sy(v):
    return H - BOTTOM - v / Y_MAX * (H - TOP - BOTTOM)


def build_svg(X, Y):
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W / 2}" y="28" text-anchor="middle" font-size="17" fill="#1F2A33">'
        "Water samples: turbidity vs total dissolved solids</text>",
    ]
    for t in range(0, X_MAX + 1, 2):
        x = sx(t)
        out.append(f'<line x1="{x:.1f}" y1="{TOP}" x2="{x:.1f}" y2="{H - BOTTOM}" stroke="#ececec"/>')
        out.append(f'<text x="{x:.1f}" y="{H - BOTTOM + 20}" text-anchor="middle" font-size="12" fill="#555">{t}</text>')
    for t in range(0, Y_MAX + 1, 200):
        y = sy(t)
        out.append(f'<line x1="{LEFT}" y1="{y:.1f}" x2="{W - RIGHT}" y2="{y:.1f}" stroke="#ececec"/>')
        out.append(f'<text x="{LEFT - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="12" fill="#555">{t}</text>')
    out.append(f'<rect x="{LEFT}" y="{TOP}" width="{W - LEFT - RIGHT}" height="{H - TOP - BOTTOM}" fill="none" stroke="#999"/>')
    out.append(f'<text x="{(LEFT + W - RIGHT) / 2}" y="{H - 25}" text-anchor="middle" font-size="13" fill="#333">Turbidity (NTU)</text>')
    out.append(f'<text x="22" y="{(TOP + H - BOTTOM) / 2}" text-anchor="middle" font-size="13" fill="#333" '
               f'transform="rotate(-90 22 {(TOP + H - BOTTOM) / 2})">TDS (mg/L)</text>')
    for (_, turbidity, tds), label in zip(X, Y):
        out.append(f'<circle cx="{sx(turbidity):.1f}" cy="{sy(tds):.1f}" r="6" fill="{COLORS[label]}" fill-opacity="0.9"/>')
    for i, (label, name) in enumerate([(1, "Safe"), (0, "Not Safe")]):
        y = TOP + 22 + i * 22
        out.append(f'<circle cx="{LEFT + 22}" cy="{y}" r="6" fill="{COLORS[label]}"/>')
        out.append(f'<text x="{LEFT + 34}" y="{y + 4}" font-size="13" fill="#333">{name}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    X, Y = load_data()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(build_svg(X, Y))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
