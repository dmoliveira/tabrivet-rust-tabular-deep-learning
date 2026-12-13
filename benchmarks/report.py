"""Offline HTML view of the process-level evidence. No browser dependencies."""
import statistics
from html import escape
from pathlib import Path

DESIGN = Path(__file__).resolve().parents[1] / "design"
TASKS = {"binary": "Iris · binary", "multiclass": "Iris · multiclass", "regression": "Bike Sharing"}
QUALITY = {"log_loss": "Log loss ↓", "accuracy": "Accuracy ↑", "macro_f1": "Macro F1 ↑",
           "rmse": "RMSE ↓", "mae": "MAE ↓"}


def quality_table(pairs):
    """Show medians over the same seeds used by the timing workers."""
    if not all("quality" in p for p in pairs):
        return ""
    rows = []
    for task, label in TASKS.items():
        selected = [p["quality"] for p in pairs if p["task"] == task]
        if not selected:
            continue
        for key in selected[0]["TabRivet"]:
            cells = []
            for model in ("TabRivet", "XGBoost"):
                value = statistics.median(p[model][key] for p in selected)
                cells.append(f"<td data-label='{model}'>{value:.4f}</td>")
            rows.append(f"<tr><th scope='row'>{label}</th><td>{QUALITY[key]}</td>{''.join(cells)}</tr>")
    return f"""
    <h2>Validation quality</h2>
    <p>Medians over training seeds. Both TabRivet builds load the same selected weights.
    Tree scores use XGBoost gbtree. Bike Sharing errors are rentals per hour.</p>
    <div class="scroll"><table>
    <thead><tr><th>Task</th><th>Metric</th><th>TabRivet</th><th>XGBoost</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>"""


def write_report(output, metadata):
    styles = (DESIGN / "response.css").read_text()
    script = (DESIGN / "response.js").read_text()
    data = escape((output / "summary.csv").read_text())
    cpu = escape(metadata.get("cpu", metadata["architecture"]))
    platform = escape(metadata.get("os", metadata["platform"]))
    page = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>TabRivet vs XGBoost · CPU inference</title>
<style>{styles}</style>
<body class="tr-report">
<main>
<header><div class="brand">TabRivet <span>/</span> Local benchmark</div>
<h1>CPU inference</h1>
<p>{cpu} · {platform} · One thread · One caller</p></header>
<div class="tr-response"><template>{data}</template></div>
<noscript>Open summary.csv to view the measurements without JavaScript.</noscript>
{quality_table(metadata["pairs"])}
<h2>How to read this run</h2>
<p>Each model ran in a fresh native process per seed, trial and batch size.
We timed the first prediction separately, then made {metadata["warmup"]} warmup calls.
The chart shows the median of per-process statistics. Each request returns the full batch.
Throughput includes loop and result disposal costs.</p>
<p>TabRivet uses a Rust kernel for compact single rows and LibTorch for larger batches.
Standalone uses Rust throughout. XGBoost {escape(metadata["xgboost"])} uses its native dense
prediction API. These measurements exclude process startup, CSV parsing, queueing and
network traffic. Peak RSS includes the runtime, input buffers and verification.</p>
<footer><a href="timings.csv">Per-process CSV</a><a href="summary.csv">Summary CSV</a>
<a href="samples.jsonl.gz">Raw samples</a><a href="manifest.json">Run details</a></footer>
</main>
<script>{script}</script>
</body>
</html>"""
    (output / "report.html").write_text(page + "\n", encoding="utf-8")
