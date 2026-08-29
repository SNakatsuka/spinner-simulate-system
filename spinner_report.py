from __future__ import annotations

import base64
import html
import math
import webbrowser
from pathlib import Path

import pandas as pd


REPORT_CSS = """
:root { color-scheme: light; font-family: Inter, system-ui, sans-serif; }
body { margin: 0; background: #f4f7fb; color: #172033; }
main { max-width: 1180px; margin: auto; padding: 32px 24px 64px; }
h1, h2 { letter-spacing: -0.025em; }
.subtitle { color: #5b667a; margin-top: -8px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin: 24px 0; }
.card, section { background: white; border: 1px solid #dfe5ef; border-radius: 14px; box-shadow: 0 4px 18px rgba(36, 50, 79, .06); }
.card { padding: 18px; }
.card span { display: block; color: #69758a; font-size: .86rem; }
.card strong { display: block; font-size: 1.5rem; margin-top: 7px; }
section { padding: 22px; margin: 18px 0; overflow-x: auto; }
.plots { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; }
.plots figure { margin: 0; }
.plots img { display: block; width: 100%; border-radius: 8px; }
figcaption { color: #667085; font-size: .88rem; margin-top: 8px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { border-bottom: 1px solid #e7ebf2; padding: 8px 10px; text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { background: #f8faff; }
a { color: #175cd3; }
.note { color: #596579; font-size: .9rem; }
"""


def _number(value: object, digits: int = 6) -> str:
    if value is None:
        return "unavailable"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return html.escape(str(value))
    if math.isnan(numeric):
        return "unavailable"
    return f"{numeric:.{digits}g}"


def _image_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _figure(path: Path, caption: str) -> str:
    if not path.exists():
        return ""
    return (
        "<figure>"
        f'<img src="{_image_data_uri(path)}" alt="{html.escape(caption)}">'
        f"<figcaption>{html.escape(caption)}</figcaption>"
        "</figure>"
    )


def _document(title: str, body: str) -> str:
    return (
        "<!doctype html><html lang=\"en\"><head>"
        "<meta charset=\"utf-8\">"
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>{REPORT_CSS}</style>"
        f"</head><body><main>{body}</main></body></html>"
    )


def write_model_report(
    output_dir: Path,
    *,
    model: str,
    n_spins: int,
    distribution: pd.DataFrame,
    player_distribution: pd.DataFrame,
    transition_matrix: pd.DataFrame,
    chi_square: dict,
    mutual_information_bits: float,
) -> Path:
    """Create a self-contained, browser-friendly model report."""

    player_table = player_distribution.pivot(
        index="player",
        columns="result",
        values="probability",
    )
    max_deviation = distribution["deviation"].abs().max()
    plots = "".join(
        [
            _figure(output_dir / "distribution.png", "Sector probability and the ideal 0.1 reference"),
            _figure(output_dir / "transition_matrix.png", "Transition probability P(next | current)"),
            _figure(output_dir / "transition_deviation.png", "Transition probability minus 0.1"),
            _figure(output_dir / "autocorrelation.png", "Numerical autocorrelation by lag"),
        ]
    )
    body = f"""
    <h1>{html.escape(model)} spinner report</h1>
    <p class="subtitle">Reproducible simulation results and diagnostics</p>
    <div class="cards">
      <div class="card"><span>Spins</span><strong>{n_spins:,}</strong></div>
      <div class="card"><span>Chi-square</span><strong>{_number(chi_square.get('statistic'))}</strong></div>
      <div class="card"><span>Chi-square p-value</span><strong>{_number(chi_square.get('p_value'))}</strong></div>
      <div class="card"><span>Lag-1 MI (bits)</span><strong>{_number(mutual_information_bits)}</strong></div>
      <div class="card"><span>Maximum |P−0.1|</span><strong>{_number(max_deviation)}</strong></div>
    </div>
    <section><h2>Visual diagnostics</h2><div class="plots">{plots}</div></section>
    <section><h2>Sector distribution</h2>{distribution.to_html(index=False, float_format=lambda x: f'{x:.6f}')}</section>
    <section><h2>Player distribution</h2>{player_table.to_html(float_format=lambda x: f'{x:.6f}')}</section>
    <section><h2>Transition matrix</h2>{transition_matrix.to_html(float_format=lambda x: f'{x:.5f}')}</section>
    <section><p class="note">The ordinary bootstrap treats observations as IID. Sector-label autocorrelation is a diagnostic, not circular statistics. Physical parameters are illustrative rather than measured values.</p></section>
    """
    report_path = output_dir / "report.html"
    report_path.write_text(_document(f"{model} spinner report", body), encoding="utf-8")
    return report_path


def write_comparison_report(output_root: Path, summary: pd.DataFrame) -> Path:
    links = "".join(
        f'<li><a href="{html.escape(str(model))}/report.html">{html.escape(str(model))} report</a></li>'
        for model in summary["model"]
    )
    figure = _figure(output_root / "model_comparison.png", "Model comparison diagnostics")
    body = f"""
    <h1>Spinner model comparison</h1>
    <p class="subtitle">Model 0 through Model 3 under the same nominal conditions</p>
    <section>{summary.to_html(index=False, float_format=lambda x: f'{x:.7g}')}</section>
    <section><h2>Comparison chart</h2><div class="plots">{figure}</div></section>
    <section><h2>Detailed reports</h2><ul>{links}</ul></section>
    """
    report_path = output_root / "report.html"
    report_path.write_text(_document("Spinner model comparison", body), encoding="utf-8")
    return report_path


def open_report(report_path: Path) -> bool:
    """Open a report in the default browser without failing headless runs."""

    return webbrowser.open(report_path.resolve().as_uri())
