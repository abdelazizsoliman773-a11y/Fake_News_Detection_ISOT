"""Generate comparison charts from results/final_model_comparison.csv using Python stdlib only."""

import csv
from html import escape
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

with (RESULTS_DIR / "final_model_comparison.csv").open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))


def svg_header(width, height, title):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#202124}.title{font-size:22px;font-weight:bold}.label{font-size:13px}.small{font-size:11px}.grid{stroke:#d8dce2;stroke-width:1}.bar1{fill:#386cb0}.bar2{fill:#ef8a32}</style>',
        f'<text x="{width / 2}" y="32" text-anchor="middle" class="title">{escape(title)}</text>',
    ]


def save_svg(filename, elements):
    elements.append("</svg>")
    (FIGURES_DIR / filename).write_text("\n".join(elements), encoding="utf-8")


def short_name(name):
    return name.replace("TF-IDF + Logistic Regression", "TF-IDF + LR")


# Accuracy and FAKE-class F1 on the shared held-out test set.
width, height = 1080, 510
left, right, top, bottom = 250, 1035, 65, 455
plot_w, plot_h = right - left, bottom - top
elements = svg_header(width, height, "Test-set performance comparison")
for tick in range(0, 11):
    value = tick / 10
    y = bottom - value * plot_h
    elements.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" class="grid"/>')
    elements.append(f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" class="small">{value:.1f}</text>')
group_h = plot_h / len(rows)
bar_h = 12
for index, row in enumerate(rows):
    center = top + (index + 0.5) * group_h
    label = escape(short_name(row["Model"]))
    elements.append(f'<text x="{left - 14}" y="{center + 4:.1f}" text-anchor="end" class="label">{label}</text>')
    for offset, key, css in [(-bar_h - 2, "Accuracy", "bar1"), (2, "F1", "bar2")]:
        value = float(row[key])
        y = center + offset
        elements.append(f'<rect x="{left}" y="{y:.1f}" width="{value * plot_w:.1f}" height="{bar_h}" class="{css}"/>')
        elements.append(f'<text x="{left + value * plot_w + 5:.1f}" y="{y + 10:.1f}" class="small">{value:.4f}</text>')
elements.extend([
    f'<text x="{(left + right) / 2}" y="{height - 16}" text-anchor="middle" class="label">Score (0 to 1)</text>',
    '<rect x="770" y="42" width="13" height="13" class="bar1"/><text x="790" y="53" class="small">Accuracy</text>',
    '<rect x="870" y="42" width="13" height="13" class="bar2"/><text x="890" y="53" class="small">F1 (FAKE positive)</text>',
])
save_svg("test_performance.svg", elements)


# Resource trade-offs use separate panels because units differ.
width, height = 1440, 540
elements = svg_header(width, height, "Training, inference, and model-size trade-offs")
metrics = [
    ("Training time (seconds)", "Training time", "s", 300),
    ("Inference (ms/example)", "Inference", "ms/example", 2),
    ("Saved model size (MB)", "Saved model size", "MB", 50),
]
panel_w, panel_gap, panel_left = 430, 45, 20
label_w, bar_area = 175, 220
top, row_h = 84, 58
for panel, (column, title, unit, target) in enumerate(metrics):
    x0 = panel_left + panel * (panel_w + panel_gap)
    elements.append(f'<text x="{x0 + panel_w / 2}" y="68" text-anchor="middle" class="label">{escape(title)} ({escape(unit)})</text>')
    vals = [(row, float(row[column])) for row in rows if row[column].strip()]
    max_val = max(value for _, value in vals)
    scale_max = max_val if target == 300 else max_val
    for index, (row, value) in enumerate(vals):
        y = top + index * row_h
        label = escape(short_name(row["Model"]))
        elements.append(f'<text x="{x0 + label_w - 8}" y="{y + 16}" text-anchor="end" class="small">{label}</text>')
        bar_w = value / scale_max * bar_area
        elements.append(f'<rect x="{x0 + label_w}" y="{y}" width="{bar_w:.1f}" height="20" class="bar1"/>')
        elements.append(f'<text x="{x0 + label_w + bar_w + 5:.1f}" y="{y + 15}" class="small">{value:g}</text>')
save_svg("efficiency_tradeoffs.svg", elements)

print("Saved:", FIGURES_DIR / "test_performance.svg")
print("Saved:", FIGURES_DIR / "efficiency_tradeoffs.svg")
