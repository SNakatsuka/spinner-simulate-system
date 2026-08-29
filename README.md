# Spinner Simulate System

A reproducible Monte Carlo framework for comparing an ideal 1–10 spinner with stateful physical models. Internal angular quantities use **turns**, never radians. The bundled physical parameters are illustrative sensitivity-analysis values, not measurements from a real spinner.

## Install

Python 3.11 or newer is required.

```bash
python -m pip install -e ".[test]"
```

## Run one model

```bash
python spinner_sim.py --spins 100000 --model model3 --output spinner_output
```

The terminal shows spin, bootstrap, and analysis progress with elapsed time and ETA. Results include CSV files, PNG charts, and a self-contained `report.html` dashboard.

Open the report automatically after completion:

```bash
python spinner_sim.py --spins 100000 --model model3 --open-report
```

Suppress progress updates for scripts and CI:

```bash
python spinner_sim.py --spins 100000 --model model3 --quiet
```

Generate a fresh seed from operating-system entropy while preserving replayability:

```bash
python spinner_sim.py --spins 100000 --model model3 --seed random
```

The resolved integer seed is printed and stored in `summary.csv` and the HTML report. Pass that integer back to `--seed` to reproduce the run exactly. The default remains the fixed seed `42`.

Use fewer bootstrap resamples for a quick exploratory run:

```bash
python spinner_sim.py --spins 10000 --bootstrap-samples 200
```

## Compare Model 0 through Model 3

```bash
python spinner_sim.py \
  --spins 100000 \
  --compare-all \
  --output spinner_comparison \
  --open-report
```

The top-level report compares lag-1 mutual information and maximum sector-probability deviation, then links to each model's detailed report. Each model report includes:

- sector distribution with the ideal 0.1 reference;
- transition probability heatmap;
- `P(next | current) - 0.1` deviation heatmap;
- lag autocorrelation;
- player and transition tables.

## Repeated sample-size experiment

Use multiple independent replicates to distinguish finite-sample decay from a persistent non-zero plateau:

```bash
python spinner_sim.py \
  --sample-size-sweep 100,300,1000,3000,10000,30000,100000 \
  --replicates 20 \
  --seed random \
  --output spinner_sweep \
  --open-report
```

Every model run receives an independent, recorded child seed derived from the master seed. The sweep writes `experiment_manifest.json`, `seed_manifest.csv`, per-run `sweep_results.csv`, aggregated `sweep_summary.csv`, a convergence chart, and a self-contained HTML report. Completed rows are checkpointed to `sweep_results.csv` during the run, while individual spins are not retained. Reusing one seed across models would not constitute a true common-random-number design because the models consume different numbers of random draws.

Practical equivalence is optional and requires explicit scientific bounds:

```bash
python spinner_sim.py \
  --sample-size-sweep 1000,10000,100000 \
  --replicates 50 \
  --mi-equivalence-threshold 0.0001 \
  --deviation-equivalence-threshold 0.001 \
  --output spinner_equivalence
```

The MI report includes the raw plug-in estimate, its first-order finite-sample bias estimate, and the signed bias-corrected value. Equivalence is declared only when the empirical 95% interval lies completely inside the supplied bound.

## Dependency cause controls

Separate fixed player-cycle structure from physical state inheritance:

```bash
python spinner_sim.py \
  --control-sweep 3000,10000,30000,100000 \
  --replicates 20 \
  --seed random \
  --output spinner_controls \
  --open-report
```

Model 2 and Model 3 are run under four conditions:

- `fixed_inherit`: fixed A→B→C→D order with state inheritance;
- `random_inherit`: independently sampled players with state inheritance;
- `fixed_reset`: fixed player order with an independent uniform start turn before every spin;
- `random_reset`: independently sampled players and independent uniform start turns.

Player selection and state reset use separate control RNG streams, so enabling one control does not alter the other's random sequence. Every run has an independent recorded child seed and is checkpointed to CSV.

## Fractional-turn mechanism diagnostics

After the dependency controls, inspect why inherited state carries predictive
information:

```bash
python spinner_sim.py \
  --phase-kernel-diagnostics 3000,10000,30000,100000 \
  --replicates 20 \
  --seed random \
  --output spinner_phase_kernel \
  --open-report
```

This experiment records the research hypothesis and prior result in
`phase_manifest.json`, then produces:

- fractional stopping-distance (`delta_turns % 1`) histograms for Models 1–3;
- circular harmonic amplitudes by model and player;
- lag-1 MI under inherited state, continuous-uniform reset, and uniformly
  selected sector-center reset;
- replayable per-run results, child seeds, charts, and a self-contained HTML
  research report.

The sector-center reset is a robustness control for Model 3, whose inherited
states lie on sector centers after clicker capture. Circular Fourier conversion
is confined to the analysis-only `spinner_phase.py`; the simulation core still
stores and evolves all angles in turns without radian conversion.

## Test

```bash
pytest
```

GitHub Actions runs the suite on Python 3.11 and 3.12 for every pull request. It also uploads a small sample-size-sweep HTML report as the `spinner-sweep-report` workflow artifact.

The suite checks turn normalization, sector mapping, stopping distance, reproducibility, Model 0 uniformity, transition normalization, progress completion, HTML reporting, phase diagnostics, numerical edge cases, and the no-radians core constraint.
