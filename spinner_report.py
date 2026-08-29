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
    mutual_information_bias_bits: float,
    corrected_mutual_information_bits: float,
    transition_test: dict,
    seed: int | None,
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
      <div class="card"><span>Seed</span><strong>{seed if seed is not None else 'not recorded'}</strong></div>
      <div class="card"><span>Chi-square</span><strong>{_number(chi_square.get('statistic'))}</strong></div>
      <div class="card"><span>Chi-square p-value</span><strong>{_number(chi_square.get('p_value'))}</strong></div>
      <div class="card"><span>Raw lag-1 MI (bits)</span><strong>{_number(mutual_information_bits)}</strong></div>
      <div class="card"><span>Estimated MI bias</span><strong>{_number(mutual_information_bias_bits)}</strong></div>
      <div class="card"><span>Bias-corrected MI</span><strong>{_number(corrected_mutual_information_bits)}</strong></div>
      <div class="card"><span>Transition nominal p-value</span><strong>{_number(transition_test.get('p_value'))}</strong></div>
      <div class="card"><span>Maximum |P−0.1|</span><strong>{_number(max_deviation)}</strong></div>
    </div>
    <section><h2>Visual diagnostics</h2><div class="plots">{plots}</div></section>
    <section><h2>Sector distribution</h2>{distribution.to_html(index=False, float_format=lambda x: f'{x:.6f}')}</section>
    <section><h2>Player distribution</h2>{player_table.to_html(float_format=lambda x: f'{x:.6f}')}</section>
    <section><h2>Transition matrix</h2>{transition_matrix.to_html(float_format=lambda x: f'{x:.5f}')}</section>
    <section><p class="note">The ordinary bootstrap treats observations as IID. The transition likelihood-ratio p-value is nominal because adjacent pairs overlap. Sector-label autocorrelation is a diagnostic, not circular statistics. Physical parameters are illustrative rather than measured values.</p></section>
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


def write_sweep_report(
    output_root: Path,
    *,
    summary: pd.DataFrame,
    master_seed: int,
    n_replicates: int,
    mi_equivalence_threshold_bits: float | None,
    deviation_equivalence_threshold: float | None,
) -> Path:
    thresholds = []
    if mi_equivalence_threshold_bits is not None:
        thresholds.append(
            f"MI equivalence threshold: ±{mi_equivalence_threshold_bits:g} bits"
        )
    if deviation_equivalence_threshold is not None:
        thresholds.append(
            "Maximum-deviation equivalence threshold: "
            f"{deviation_equivalence_threshold:g}"
        )
    threshold_text = "<br>".join(map(html.escape, thresholds)) or "Not specified"
    figure = _figure(
        output_root / "sweep.png",
        "Finite-sample decay, confidence bands, rejection rate, and possible plateaus",
    )
    high_n_figure = _figure(
        output_root / "sweep_high_n.png",
        "High-N zoom of bias-corrected mutual information",
    )
    body = f"""
    <h1>Repeated sample-size experiment</h1>
    <p class="subtitle">Distinguishing finite-sample noise from persistent model structure</p>
    <div class="cards">
      <div class="card"><span>Master seed</span><strong>{master_seed}</strong></div>
      <div class="card"><span>Replicates per N</span><strong>{n_replicates}</strong></div>
      <div class="card"><span>Sample sizes</span><strong>{summary['sample_size'].nunique()}</strong></div>
      <div class="card"><span>Equivalence bounds</span><strong style="font-size:1rem">{threshold_text}</strong></div>
    </div>
    <section><h2>Convergence diagnostics</h2><div class="plots">{figure}</div></section>
    <section><h2>Residual plateau</h2><div class="plots">{high_n_figure}</div></section>
    <section><h2>Aggregated results</h2>{summary.to_html(index=False, float_format=lambda x: f'{x:.7g}')}</section>
    <section><h2>Data files</h2>
      <ul>
        <li><a href="sweep_results.csv">Every run and resolved seed</a></li>
        <li><a href="sweep_summary.csv">Aggregated confidence intervals</a></li>
        <li><a href="seed_manifest.csv">Independent child-seed schedule</a></li>
        <li><a href="experiment_manifest.json">Complete experiment configuration</a></li>
      </ul>
    </section>
    <section><p class="note">Confidence intervals are empirical quantiles across independent replicates. Model 0 supplies an empirical null baseline. Equivalence is reported only when an explicit practical threshold is supplied. The first-order MI bias approximation can be inaccurate for sparse 10×10 tables at small N. Transition likelihood-ratio p-values remain nominal because adjacent pairs overlap.</p></section>
    """
    report_path = output_root / "report.html"
    report_path.write_text(
        _document("Repeated spinner sample-size experiment", body),
        encoding="utf-8",
    )
    return report_path


def write_control_report(
    output_root: Path,
    *,
    summary: pd.DataFrame,
    master_seed: int,
    n_replicates: int,
) -> Path:
    figure = _figure(
        output_root / "control_mi.png",
        "Player-order and state-inheritance cause controls",
    )
    body = f"""
    <h1>Dependency cause controls</h1>
    <p class="subtitle">Separating player-order structure from physical state inheritance</p>
    <div class="cards">
      <div class="card"><span>Master seed</span><strong>{master_seed}</strong></div>
      <div class="card"><span>Replicates per condition</span><strong>{n_replicates}</strong></div>
      <div class="card"><span>Models</span><strong>Model 2 / Model 3</strong></div>
      <div class="card"><span>Conditions</span><strong>4</strong></div>
    </div>
    <section><h2>Cause decomposition</h2><div class="plots">{figure}</div></section>
    <section><h2>Aggregated results</h2>{summary.to_html(index=False, float_format=lambda x: f'{x:.7g}')}</section>
    <section><h2>Interpretation guide</h2>
      <ul>
        <li><strong>fixed_inherit:</strong> complete current effect.</li>
        <li><strong>random_inherit:</strong> removes fixed player-cycle structure.</li>
        <li><strong>fixed_reset:</strong> removes physical state inheritance.</li>
        <li><strong>random_reset:</strong> removes both mechanisms.</li>
      </ul>
    </section>
    <section><h2>Data files</h2>
      <ul>
        <li><a href="control_results.csv">Every completed control run</a></li>
        <li><a href="control_summary.csv">Aggregated confidence intervals</a></li>
        <li><a href="control_seed_manifest.csv">Independent child-seed schedule</a></li>
        <li><a href="control_manifest.json">Control definitions and configuration</a></li>
      </ul>
    </section>
    <section><p class="note">Reset mode redraws start_turn independently and uniformly from [0, 1) before each spin. Player selection and state reset use control RNG streams separate from the spinner's physical RNG. Parameters remain illustrative rather than measured.</p></section>
    """
    report_path = output_root / "report.html"
    report_path.write_text(
        _document("Spinner dependency cause controls", body),
        encoding="utf-8",
    )
    return report_path


def write_phase_kernel_report(
    output_root: Path,
    *,
    summary: pd.DataFrame,
    master_seed: int,
    n_replicates: int,
) -> Path:
    """Write a self-contained report for the mechanism diagnostic experiment."""

    largest_size = int(summary["sample_size"].max())
    high_n = summary[summary["sample_size"] == largest_size].copy()
    high_n = high_n[
        [
            "model",
            "condition",
            "n_replicates",
            "corrected_mi_mean",
            "corrected_mi_ci_lower",
            "corrected_mi_ci_upper",
            "phase_harmonic_1_amplitude_mean",
        ]
    ]
    inherited = high_n[high_n["condition"] == "inherit"]
    model2_mi = inherited.loc[
        inherited["model"] == "model2",
        "corrected_mi_mean",
    ]
    model3_mi = inherited.loc[
        inherited["model"] == "model3",
        "corrected_mi_mean",
    ]
    observed = []
    if not model2_mi.empty:
        observed.append(
            f"Model 2 inherited-state corrected MI: {model2_mi.iloc[0]:.7g} bits."
        )
    if not model3_mi.empty:
        observed.append(
            f"Model 3 inherited-state corrected MI: {model3_mi.iloc[0]:.7g} bits."
        )
    observed_html = "".join(f"<li>{html.escape(item)}</li>" for item in observed)
    plots = "".join(
        [
            _figure(
                output_root / "phase_kernel.png",
                "Fractional stopping-distance distributions in turns",
            ),
            _figure(
                output_root / "phase_harmonics.png",
                "Circular Fourier amplitudes of the increment kernel",
            ),
            _figure(
                output_root / "phase_reset_mi.png",
                "Inherited state versus continuous and sector-center resets",
            ),
        ]
    )
    body = f"""
    <h1>Fractional-turn phase-kernel diagnostics</h1>
    <p class="subtitle">Mechanism analysis following the dependency-control experiment</p>
    <div class="cards">
      <div class="card"><span>Master seed</span><strong>{master_seed}</strong></div>
      <div class="card"><span>Replicates per condition</span><strong>{n_replicates}</strong></div>
      <div class="card"><span>Largest sample</span><strong>{largest_size:,}</strong></div>
      <div class="card"><span>Angular unit</span><strong>turn</strong></div>
    </div>
    <section><h2>Question and hypothesis</h2>
      <p><strong>Question:</strong> Why does lag-1 dependence survive player-order randomization but disappear when the angular state is reset?</p>
      <p><strong>Hypothesis:</strong> The stopping distance modulo one turn is not uniform. Adding that increment to the inherited stopping angle therefore forms a non-uniform circular transition kernel.</p>
      <p><strong>Predictions:</strong> inherited Model 2/3 should retain corrected MI; both continuous reset and uniformly selected sector-center reset should approach zero. Harmonic amplitudes quantify non-uniformity of the increment phase.</p>
    </section>
    <section><h2>Diagnostics</h2><div class="plots">{plots}</div></section>
    <section><h2>Largest-N observations</h2><ul>{observed_html}</ul>
      {high_n.to_html(index=False, float_format=lambda x: f'{x:.7g}')}
    </section>
    <section><h2>Research history</h2>
      <ol>
        <li>Sample-size sweeps found a corrected-MI plateau in Models 2/3 despite nearly uniform marginal sector probabilities.</li>
        <li>Player-order controls falsified the initial fixed-cycle explanation.</li>
        <li>State reset removed the plateau, motivating this increment-kernel analysis.</li>
      </ol>
    </section>
    <section><h2>Data and reproducibility</h2>
      <ul>
        <li><a href="phase_results.csv">Every completed diagnostic run</a></li>
        <li><a href="phase_summary.csv">Aggregated MI and confidence intervals</a></li>
        <li><a href="phase_histograms.csv">Increment-phase histograms by player</a></li>
        <li><a href="phase_harmonics.csv">Circular harmonic amplitudes by player</a></li>
        <li><a href="phase_seed_manifest.csv">Independent child-seed schedule</a></li>
        <li><a href="phase_manifest.json">Hypothesis, predictions, and configuration</a></li>
      </ul>
    </section>
    <section><p class="note">The complex Fourier representation is used only in the analysis layer; the simulation core remains turn-based. Confidence intervals are empirical replicate quantiles. These diagnostics establish consistency with a mechanism, not proof of a uniquely identified physical cause. Parameters are illustrative rather than measured.</p></section>
    """
    report_path = output_root / "report.html"
    report_path.write_text(
        _document("Fractional-turn phase-kernel diagnostics", body),
        encoding="utf-8",
    )
    return report_path


def open_report(report_path: Path) -> bool:
    """Open a report in the default browser without failing headless runs."""

    return webbrowser.open(report_path.resolve().as_uri())
