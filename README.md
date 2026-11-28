# Checking Singapore Electricity Forecast Reports: Pilot Study

**The Viet Bui and Tien Mai**, Singapore Management University. November 2026.

This repository contains the report, code, data and model logs for a pilot study of how AI-generated analytical reports should be checked before release. Each report states the mean absolute error (MW) of Singapore's National Electricity Market demand forecast against actual market demand for one four-hour block of one week, computed from public half-hourly data published by the Energy Market Authority (EMA).

A small local language model (Qwen2.5-Coder-1.5B-Instruct) chose the analysis plan and the figure to quote. Release policies were compared on eight held-out weeks (48 reports): release as written, inspect the plan and quoted figure, a fixed recheck rule chosen on four calibration weeks, an adaptive coordinator with the same recheck budget, and full recomputation from source.

## Contents

| File | Description |
|---|---|
| `pilot_report.pdf` | Technical report (3 pages): design, results and limitations |
| `DESIGN.txt` | Exploratory design, written before reports were scored |
| `REPLICATION.txt` | How to reproduce the results; model, runtime and checksums |
| `pilot.py` | Code (Python 3.9+, standard library only) |
| `data/half_hourly.csv` | 4,032 public half-hourly records from twelve EMA weekly tables |
| `data/sources.csv` | URLs of the twelve EMA source tables |
| `model_calls.jsonl` | All 144 model calls: inputs, outputs, settings and usage |
| `reports.json`, `decisions.json`, `results.json`, `calibration.json`, `weekly_results.csv` | Outputs written by `pilot.py` |

## Reproduce

```
python3 pilot.py
```

This replays the saved model responses offline and rewrites the output files. Counts and decisions should match; CPU timings depend on the machine.

## Figures cited in the research proposal

- On the 48 held-out model reports, the quoted figure matched the notebook output in 43 cases, and 35 of those 43 were wrong. To check: in `reports.json`, take records with `family == "model"` in the eight held-out weeks (`DESIGN.txt`), count `quote == receipt`, and among those count `|quote - reference| > 0.005`.
- Week of 28 July 2025, block 1: the report quoted 137.03 MW (total system demand, root mean square error); recomputing the requested mean absolute error against NEM demand gives 26.14 MW (`reports.json`).
- Release counts for each policy (for example, 24 correct releases for both budget-matched policies) are in `results.json` and Table 1 of the report. The 43/35 agreement figures are also stated in Section 3 of the report.

## Data source

Energy Market Authority of Singapore, Half-Hourly System Demand Data: https://www.ema.gov.sg/resources/statistics/half-hourly-system-demand-data. The numeric records were transcribed from the published weekly PDF tables listed in `data/sources.csv`. Model weights are not included.

## Citation

T. V. Bui and T. Mai. *Checking Singapore Electricity Forecast Reports: A Pilot Study of Verification Policies.* Technical report and replication files, Singapore Management University, November 2026. https://github.com/atmai-smu/sg-electricity-report-checks
