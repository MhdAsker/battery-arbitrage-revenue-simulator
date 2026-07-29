# Battery Arbitrage Revenue Simulator — Conventions

Read this file at the start of every phase instead of re-deriving assumptions.
It is the single source of truth for file paths, data schema, the battery
model, the LP formulation, and the forecasting methodology.

## Goal

Quantify the **forecast value gap**: how much annual revenue a 1 MWh/1 MW
battery loses when it dispatches on ML price forecasts (XGBoost, LightGBM)
instead of perfect foresight of EPEX DE-LU day-ahead prices.

This project builds on `epex-price-forecast-benchmark` — it never re-fetches
or re-trains. It only *loads* that project's cached data and trained models.

## Upstream project (read-only source of truth)

Absolute path (Windows, this machine):
`C:\Users\asker\Documents\GenAIProjects\epex-price-forecast-benchmark`

| Asset | Path | Notes |
|---|---|---|
| Feature matrix | `data/processed/features.parquet` | 25,225 rows, hourly, DatetimeIndex, `datetime64[us]`, 2022-01-14 23:00 → 2024-11-30 23:00 |
| XGBoost model | `models/xgb.pkl` | `joblib.load` → fitted `xgb.XGBRegressor`. MAE 8.60 €/MWh |
| LightGBM model | `models/lgbm.pkl` | `joblib.load` → fitted `lgb.LGBMRegressor`. MAE 8.69 €/MWh |
| (not used) | `models/lstm.pt`, `models/sarima.pkl` | Out of scope per project decision — XGBoost + LightGBM only |

**Never write to the upstream project directory.** Only read from it.

### Feature schema (`features.parquet`)

Target column: `price_eur_mwh`. Excluded from features: `price_eur_mwh`,
`negative_price_flag`.

`FEATURE_COLS` **must** be computed dynamically as
`[c for c in df.columns if c not in {"price_eur_mwh", "negative_price_flag"}]`
— this reproduces the exact column order `run_benchmark.py` used when it
called `.values` on the DataFrame before fitting (no stored feature names in
the pickled models, so order is positional and must match exactly). Do not
hardcode the list.

The 23 features split into two groups with different leakage implications
for recursive forecasting (see below):

- **Safe / already-known-ahead columns** (reused as-is from the parquet for
  any target day, no recomputation needed): `wind_onshore_mw`,
  `wind_offshore_mw`, `solar_mw`, `gen_forecast_mw`, `wind_total_mw` (these
  are ENTSO-E *forecast* queries, i.e. legitimately known before delivery
  day), plus all time features (`hour`, `day_of_week`, `month`,
  `is_weekend`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `month_sin`,
  `month_cos`).
- **Price-derived columns that must be recomputed recursively, not read
  from the parquet, when forecasting hours within the target day**:
  `price_lag_1h`, `price_lag_24h`, `price_lag_168h`, `price_lag_336h`,
  `price_roll_mean_24h`, `price_roll_std_24h`, `price_roll_mean_168h`,
  `price_roll_std_168h`. See "Recursive day-ahead forecasting" below for why.

Test period actually available: **2024-01-01 00:00 → 2024-11-30 23:00**
(335 days, 8,040 hours) — NOT a full calendar year. Report results both as
"totals over the 335-day test period" and as an annualized figure
(`× 365/335`); don't silently call it "annual" without the caveat.

## This project's file layout

```
Battery-Optimisation-Energy/
├── SKILL.md                     # this file
├── requirements.txt
├── data/
│   ├── raw/                     # (unused — no raw fetching in this project)
│   └── processed/               # all cached intermediate outputs (Parquet)
│       ├── forecasts_xgb.parquet             # recursive day-ahead forecasts, XGBoost (Phase 3)
│       ├── forecasts_lgbm.parquet            # recursive day-ahead forecasts, LightGBM (Phase 3)
│       ├── dispatch_perfect_foresight.parquet  # hourly schedule, perfect foresight (Phase 2)
│       ├── revenue_perfect_foresight.parquet   # daily revenue, perfect foresight (Phase 2)
│       ├── dispatch_forecast_dispatch.parquet  # hourly schedule, XGBoost-driven (Phase 3)
│       ├── revenue_forecast_dispatch.parquet   # daily actual revenue, XGBoost-driven (Phase 3) -- literal name the user requested
│       ├── dispatch_lgbm_dispatch.parquet      # hourly schedule, LightGBM-driven (Phase 3)
│       └── revenue_lgbm_dispatch.parquet       # daily actual revenue, LightGBM-driven (Phase 3)
├── results/
│   └── metrics/                 # gap_by_month.csv, gap_by_season.csv, gap_by_negative_price_day.csv (Phase 4)
├── outputs/                     # Phase 5 PNGs (per explicit user instruction, not results/plots/)
│   ├── 01_annual_revenue_bar.png
│   ├── 02_daily_gap_timeseries.png
│   ├── 03_monthly_boxplot.png
│   └── 04_example_day_comparison.png
└── src/
    ├── battery.py                # Battery dataclass + physical constants
    ├── optimizer.py               # LP dispatch solver (PuLP/CBC)
    ├── forecast_dispatch.py       # recursive forecast generation + rolling simulation driver
    └── analysis.py                # gap decomposition (seasonality, negative prices, Dunkelflaute) + all 4 plots
```

**Scope caveat baked into Phase 4/5 outputs:** forecast-driven scenarios only
exist for the 2024 test period (335 days) — 2022-2023 was the upstream
models' training data, so forecasting on it would be leaky/overfit and is
deliberately excluded. Any "annual"/"2022-2024"-sounding framing in plots or
writeups is scoped down to this single test period and labeled as such, not
fabricated across years that were never simulated.

**Dunkelflaute join result:** the sibling project's `dunkelflaute_events.parquet`
has 6 labeled events (2020-2024), but none overlap 2024-01-01..2024-11-30
(nearest: ends 2023-12-02; next starts 2024-12-10, 10 days after this
project's test-period cutoff). `dunkelflaute_analysis()` in `src/analysis.py`
implements the join and comparison but currently has no overlapping days to
run it on — this is a data-availability gap, not a missing file.

**Caching rule:** every expensive computation (recursive forecasts, LP
dispatch schedules, daily revenue) writes to `data/processed/*.parquet`
immediately after computing. Every script/function checks whether its output
file already exists before recomputing — re-runs should be near-instant. Use
a `force_recompute: bool = False` parameter on cache-producing functions.

## Battery model (`src/battery.py`)

Base case — **revised** during Phase 2 (superseding the original 10%-90% SoC
band decision; the user's Phase 2 spec was explicit about full-range SoC and
added a cycle limit that didn't exist in the original design):

| Parameter | Value | Notes |
|---|---|---|
| Energy capacity | 1.0 MWh | |
| Power rating | 1.0 MW | 1C — full charge or discharge in 1 hour |
| Round-trip efficiency (η_RT) | 90% | |
| One-way efficiency (η_c = η_d) | √0.90 ≈ 0.94868 | η_c · η_d = η_RT convention — applied symmetrically to charge and discharge legs, not all loss on one side |
| SoC band | 0%–100% of capacity (0.0–1.0 MWh) | **Changed from 10-90%** per explicit Phase 2 instruction: "state of charge between 0 and 1 MWh at all times" |
| Initial SoC | 50% (0.5 MWh) | At start of simulation only (2024-01-01 00:00) |
| Cycle limit | ≤ 1.0 MWh charged per day | **New in Phase 2.** Caps the LP to ~1 full cycle/day even if the day's price curve has multiple profitable peak-trough pairs. Operating-policy constraint, not a physical limit. |
| Degradation / cycling cost | 3 €/MWh of throughput | Applied to `charge_mwh + discharge_mwh` each hour, subtracted from revenue. Kept from the original decision even though Phase 2's constraint list didn't restate it — it's a `Battery` field, trivially zeroable if a pure-arbitrage number is ever needed. |
| Timestep | 1 hour | Matches EPEX day-ahead hourly resolution |

SoC evolution: `soc[t+1] = soc[t] + η_c · charge_mw[t] · dt − discharge_mw[t] · dt / η_d`

## LP formulation (`src/optimizer.py`)

One LP is solved **per calendar day** (24 hourly timesteps), not one shot
over the whole test period — this matches how day-ahead battery arbitrage
actually works: the whole next day's schedule is committed at once, before
any of its hours are realized.

- **Decision variables** (continuous, per hour t = 0..23):
  `charge_mw[t] ∈ [0, 1.0]`, `discharge_mw[t] ∈ [0, 1.0]`
- **State variable**: `soc[t] ∈ [0.1, 0.9]` MWh, `t = 0..24` (24 = end of day, becomes next day's start)
- **Objective** (maximize): `Σ_t ( discharge_mw[t]·price[t] − charge_mw[t]·price[t] − degradation_cost·(charge_mw[t] + discharge_mw[t]) )`
- **Constraints**: SoC recursion (above), SoC bounds, power bounds, `soc[0] = starting_soc` (carried over from previous day's `soc[24]`)
- **No binary "not simultaneous charge/discharge" variable needed**: round-trip
  losses (η_RT < 1) plus the strictly-positive degradation cost make
  simultaneous charge+discharge strictly revenue-negative in every case, so
  the LP relaxation never chooses it. This keeps the problem a pure LP
  (fast, no MILP solver needed). Verify this assumption holds if
  `degradation_cost` is ever set to 0 *and* efficiency to 100% — that
  combination would need an explicit mutual-exclusivity constraint.
- **Solver**: PuLP with bundled CBC (`pulp.PULP_CBC_CMD(msg=False)`)
- **Terminal SoC**: free (within bounds) — no constraint forcing the battery
  back to any specific level at day end; this is a rolling horizon.

Two prices are fed through the *same* optimizer function, producing three
scenarios simulated day-by-day across all 335 test days with SoC carried
forward continuously:

1. **Perfect foresight**: optimize against actual `price_eur_mwh` — the
   theoretical upper bound.
2. **XGBoost-driven**: optimize against the recursive XGBoost forecast for
   that day, but **realize revenue using actual prices** (you commit the
   schedule based on your forecast, but you get paid the real settled
   day-ahead price — this gap *is* the forecast value gap).
3. **LightGBM-driven**: same, with the LightGBM forecast.

## Recursive day-ahead forecasting (`src/forecast_dispatch.py`)

Day-ahead gate closure means the **entire next day's 24 hourly prices are
forecast at once**, before any of that day's actual prices are observed.
`price_lag_1h` for hour 5 of day D is therefore NOT the true actual price at
hour 4 of D (that would leak future information the market doesn't have yet)
— it must be the model's own prediction for hour 4 of D.

Algorithm, run once per day D in the test period:

1. Maintain a running `history` array of prices: real actuals for every
   timestamp `< D`, and this day's own predictions appended as they're made
   for timestamps `≥ D, < current hour`.
2. For hour `h = 0..23` of day D:
   - Pull the row for `(D, h)` from `features.parquet` for the safe columns
     (weather/generation forecasts, time features) — used as-is.
   - Recompute the price-derived columns from `history`:
     `lag_1h = history[-1]`, `lag_24h = history[-24]`,
     `lag_168h = history[-168]`, `lag_336h = history[-336]`,
     `roll_mean_24h/std_24h = mean/std(history[-24:])`,
     `roll_mean_168h/std_168h = mean/std(history[-168:])`
     (std uses `ddof=1` to match pandas `.rolling().std()` default).
   - Assemble the 23-column feature vector in `FEATURE_COLS` order, call
     `model.predict()`, append the prediction to `history`.
3. The day's 24 predictions are the day-ahead forecast fed to the optimizer.

At `D = 2024-01-01`, `history` already has ≥336h of real actuals available
from `features.parquet` (data starts 2022-01-14), so all lags are real for
day 1 — no bootstrapping problem.

This is more expensive than a vectorized batch `.predict()` call (23 model
calls per day × 335 days per model) but is the only leakage-free way to
reuse these particular trained models for a true day-ahead forecast. Cache
the result immediately (`forecasts_xgb.parquet`, `forecasts_lgbm.parquet`)
so this only ever runs once.

## Revenue accounting

For every scenario, hourly revenue = `discharge_mw[t]·actual_price[t] −
charge_mw[t]·actual_price[t] − degradation_cost·(charge_mw[t]+discharge_mw[t])`.
Perfect foresight optimizes and realizes on the same price series, so for
that scenario alone, objective value == realized revenue. For the
forecast-driven scenarios, the LP's objective value (computed on forecast
prices) is discarded after solving — only the **schedule** (charge/discharge
decisions) is kept, and revenue is recomputed against actual prices.

**Forecast value gap** (the project's headline metric) =
`perfect_foresight_revenue − forecast_driven_revenue`, reported in € over
the 335-day test period, annualized (`× 365/335`), and as a % of the
perfect-foresight revenue.

## Environment

No `.env`/API keys needed (no fetching). Dependencies: `pandas`, `numpy`,
`pyarrow`, `joblib`, `xgboost`, `lightgbm`, `pulp`, `matplotlib`, `seaborn`.
