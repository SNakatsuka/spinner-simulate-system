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

## Test

```bash
pytest
```

The suite checks turn normalization, sector mapping, stopping distance, reproducibility, Model 0 uniformity, transition normalization, progress completion, HTML reporting, numerical edge cases, and the no-radians core constraint.
