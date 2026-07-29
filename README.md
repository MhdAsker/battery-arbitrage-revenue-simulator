# Battery Arbitrage Revenue Simulator

> Quantifying the **forecast value gap**: how much annual revenue a 1 MWh /
> 1 MW battery loses when it dispatches on ML day-ahead price forecasts
> instead of perfect foresight of EPEX DE-LU day-ahead prices.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Solver: PuLP/CBC](https://img.shields.io/badge/LP%20Solver-PuLP%2FCBC-orange)

---

## Headline result

**A 1 MWh battery dispatched on XGBoost day-ahead forecasts earns 11.9% less
revenue than one with perfect foresight — €3,856/year.** LightGBM does
slightly better (10.2%, €3,292/year). The gap roughly triples in autumn
volatility and is driven more by *timing* misses (wrong hour) than by raw
price-level error. Full writeup, methodology caveats, and what this means for
real operators: **[RESULTS.md](RESULTS.md)**.

| Scenario | Annualized revenue (×365/335) | Gap vs. perfect foresight |
|---|---|---|
| Perfect foresight | €32,333/yr | — |
| XGBoost-driven dispatch | €28,477/yr | €3,856/yr (11.9%) |
| LightGBM-driven dispatch | €29,041/yr | €3,292/yr (10.2%) |

![Annual revenue comparison](outputs/01_annual_revenue_bar.png)

---

## What this project does

This is a downstream companion to
[`epex-price-forecast-benchmark`](https://github.com/MhdAsker/epex-price-forecast-benchmark),
which trained XGBoost/LightGBM/LSTM/SARIMA models on 25,000+ hours of real
EPEX DE-LU day-ahead prices (2022-2024). This project **never re-fetches or
re-trains anything** — it only loads that project's cached feature matrix and
pretrained XGBoost/LightGBM models, then:

1. Solves a linear program per calendar day to find the revenue-maximizing
   charge/discharge schedule for a 1 MWh / 1 MW battery, given a 24-hour price
   curve, 90% round-trip efficiency, a daily cycle limit, and a degradation
   cost — once against **actual** settled prices (the theoretical ceiling: perfect
   foresight) and once against **recursively generated day-ahead forecasts**
   from the upstream models.
2. Recurses the forecast hour-by-hour within each day rather than reusing the
   upstream project's one-step-ahead predictions, because a real day-ahead
   forecast has to commit to all 24 hours before any of them are observed —
   reusing the true previous hour's price (as the one-step benchmark does)
   would leak information the market doesn't have yet.
3. Realizes revenue for the forecast-driven schedule at the **actual** settled
   price (you're paid the real market price, not your forecast) — the
   difference between that and perfect foresight is the forecast value gap.
4. Decomposes the gap by season, negative-price days, and (if available) a
   sibling project's labeled Dunkelflaute events.

The full LP formulation, battery model, and recursive-forecasting algorithm
are documented directly in the source — see the module docstrings in
`src/optimizer.py` and `src/forecast_dispatch.py` for the rationale behind
every non-obvious choice.

## What it needs from the upstream project

This repo reads (never writes to) two files from
`epex-price-forecast-benchmark`:

| File | Used for |
|---|---|
| `data/processed/features.parquet` | Actual prices + the 23 engineered features (weather/generation forecasts, calendar features, price lags/rolling stats) |
| `models/xgb.pkl`, `models/lgbm.pkl` | Pretrained XGBoost/LightGBM regressors, loaded via `joblib` |

By default the code looks for that repo as a sibling directory
(`../epex-price-forecast-benchmark` relative to a common parent, hardcoded to
this machine's path). If you've cloned it somewhere else, point at it with an
environment variable instead of editing source:

```bash
export EPEX_BENCHMARK_DIR=/path/to/epex-price-forecast-benchmark
```

Optionally, the Dunkelflaute decomposition (Phase 4, Question 3) reads
`data/processed/dunkelflaute_events.parquet` from a second sibling project
(`Dunkelflaute and Price`); override its location the same way:

```bash
export DUNKELFLAUTE_PROJECT_DIR=/path/to/Dunkelflaute-and-Price
```

If that file isn't found, or its events don't overlap this project's test
period (currently the case — see [RESULTS.md](RESULTS.md)), the analysis
prints a clear message and skips the comparison rather than failing.

## How to run it

```bash
pip install -r requirements.txt

python -m src.optimizer            # Phase 2: perfect-foresight LP -> data/processed/*perfect_foresight*
python -m src.forecast_dispatch    # Phase 3: recursive forecasts + forecast-driven LP -> data/processed/*dispatch*
python -m src.analysis              # Phase 4+5: seasonality/negative-price/Dunkelflaute + 4 plots -> outputs/
```

Every stage caches its output to `data/processed/*.parquet` (or
`results/metrics/*.csv`) immediately after computing and checks the cache
before recomputing — re-running any command after the first time is
near-instant. Pass `force_recompute=True` to the relevant function if you
change the battery parameters and need a fresh solve.

`src/forecast_dispatch.py` is the slow step on a cold cache (~90s): it makes
one model prediction per hour per day (8,040 predictions × 2 models) because
the recursive forecast can't be vectorized — see that module's docstring for why.

## Key results

- **Perfect foresight**: €29,675 over the 335-day 2024 test period
  (€32,333/yr annualized)
- **XGBoost-driven dispatch**: €26,136 (€28,477/yr) — an 11.9% gap
- **LightGBM-driven dispatch**: €26,654 (€29,041/yr) — a 10.2% gap
- Recursive day-ahead forecast MAE (~18.7-18.8 €/MWh) is roughly **double**
  the upstream one-step-ahead benchmark MAE (8.6-8.7 €/MWh) — expected, since
  `price_lag_1h` (the single most important upstream feature) isn't available
  for hours 1-23 of a day under true day-ahead commitment
- The gap is concentrated in **autumn** (mean €18.62/day for XGBoost in
  Sep-Nov vs €6.6-7.0/day in spring/summer) — see the monthly boxplot below
- Point-accuracy and dispatch value diverge: LightGBM's recursive MAE
  (18.72 €/MWh) is statistically tied with XGBoost's (18.83), but it captures
  more revenue — what matters for arbitrage is hour-ranking, not price level

Full numbers, methodology caveats (LP assumptions, single-cycle constraint,
no intraday/balancing markets modelled), and operator takeaways:
**[RESULTS.md](RESULTS.md)**.

### Plots

| | |
|---|---|
| ![Daily gap time series](outputs/02_daily_gap_timeseries.png) | ![Monthly boxplot](outputs/03_monthly_boxplot.png) |
| ![Example day comparison](outputs/04_example_day_comparison.png) | |

---

## Project structure

```
Battery-Optimisation-Energy/
├── RESULTS.md                   # headline number, methodology caveats, operator takeaways
├── requirements.txt
├── data/processed/               # cached forecasts, dispatch schedules, daily revenue (Parquet)
├── results/metrics/               # gap_by_month.csv, gap_by_season.csv, gap_by_negative_price_day.csv
├── outputs/                     # the 4 plots referenced above
└── src/
    ├── battery.py                # Battery dataclass (capacity, power, efficiency, degradation cost)
    ├── optimizer.py               # per-day LP dispatch solver (PuLP/CBC) + rolling multi-day simulation
    ├── forecast_dispatch.py       # recursive (leakage-free) day-ahead forecasting + forecast-driven dispatch
    └── analysis.py                # seasonality / negative-price / Dunkelflaute decomposition + all plots
```

## Assumptions worth knowing before trusting the numbers

- One LP per calendar day, SoC carried forward continuously — not a single
  joint optimization over the whole test period
- 90% round-trip efficiency split symmetrically (√0.9 per leg), full 0-1 MWh
  SoC range, ≤1 MWh charged per day (roughly a one-cycle/day cap), 3 €/MWh
  throughput cost as a degradation proxy
- No intraday or balancing-market participation modelled — a real operator
  can partially correct a bad day-ahead position after gate closure; this
  simulation cannot
- Test period is 335 days (2024-01-01 to 2024-11-30), not a full calendar
  year, and single-year only — 2022-2023 was the forecasting models' training
  data and is excluded to avoid evaluating them on memorized data

See the docstrings in `src/battery.py` and `src/optimizer.py` for the full
rationale behind each of these.

## License

MIT
