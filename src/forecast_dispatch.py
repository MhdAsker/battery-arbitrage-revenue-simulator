"""Recursive day-ahead price forecasting + forecast-driven battery dispatch.

===============================================================================
WHY RECURSIVE FORECASTING (read this before touching the algorithm below)
===============================================================================
Day-ahead gate closure means the ENTIRE next day's 24 hourly prices are
forecast and committed at once, before any of that day's actual prices are
observed. The upstream models (xgb.pkl, lgbm.pkl) were trained with
`price_lag_1h` as a feature -- literally "the actual price one hour ago".
For hour 5 of day D, the true previous hour (hour 4 of D) is NOT known yet
at forecast time if we're forecasting all 24 hours of D simultaneously. Using
the real historical value there would leak information the day-ahead market
doesn't have, and would make the resulting "forecast value gap" artificially
small -- the whole point of this project.

The fix: forecast hour 0 of D using real lags (all from D-1 and earlier --
those ARE known). Then for hour 1, use the model's OWN hour-0 prediction as
`price_lag_1h`. For hour 2, use the hour-1 prediction, and so on, all the way
through hour 23. Rolling/window features (`price_roll_mean_24h` etc.) are
similarly recomputed from a running history buffer of "real actuals before D
+ predictions made so far within D", never from ground truth prices inside D.

This is strictly harder to get right than a single vectorized `.predict()`
call, but it's the only leakage-free way to reuse these particular trained
models for a genuine day-ahead forecast. See SKILL.md for the full writeup.
===============================================================================
"""

from __future__ import annotations

import warnings

import joblib
import numpy as np
import pandas as pd

# The upstream models were trained on bare numpy arrays (no column names).
# sklearn's input validation warns on every single-row predict() call below
# because LightGBM stores auto-generated feature names internally either
# way -- purely cosmetic, predictions are positionally correct either way.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

from src.battery import Battery
from src.optimizer import (
    PROCESSED_DIR,
    TEST_END,
    TEST_START,
    UPSTREAM_FEATURES_PATH,
    UPSTREAM_ROOT,
    load_actual_prices,
    run_rolling_simulation,
)

UPSTREAM_MODELS_DIR = UPSTREAM_ROOT / "models"

TARGET_COL = "price_eur_mwh"
EXCLUDE_COLS = {"price_eur_mwh", "negative_price_flag"}

### KEY CONCEPT ###
# These 8 columns are the ONLY ones that must be recomputed recursively.
# Everything else in FEATURE_COLS (weather/generation forecasts, calendar
# features) is safe to read straight from features.parquet for any day in
# 2024, because those ENTSO-E series are themselves forecast queries --
# legitimately published before delivery day, not leaked ground truth.
PRICE_DERIVED_COLS = [
    "price_lag_1h",
    "price_lag_24h",
    "price_lag_168h",
    "price_lag_336h",
    "price_roll_mean_24h",
    "price_roll_std_24h",
    "price_roll_mean_168h",
    "price_roll_std_168h",
]


def load_feature_cols(df: pd.DataFrame) -> list[str]:
    ### KEY CONCEPT ###
    # Must match run_benchmark.py's derivation exactly: FEATURE_COLS =
    # [c for c in df.columns if c not in EXCLUDE_COLS]. The pickled models
    # were fit on `.values` (a bare numpy array, no column names attached),
    # so prediction is purely POSITIONAL -- get this order wrong and the
    # model silently reads e.g. `hour` where it expects `solar_mw`.
    return [c for c in df.columns if c not in EXCLUDE_COLS]


def load_upstream_model(model_name: str):
    path = UPSTREAM_MODELS_DIR / f"{model_name}.pkl"
    return joblib.load(path)


def recursive_forecast_day(
    model,
    df: pd.DataFrame,
    feature_cols: list[str],
    day_start: pd.Timestamp,
    history_actual: np.ndarray,
) -> np.ndarray:
    """Forecast all 24 hours of `day_start` using only information available
    before that day begins, recursing the model's own predictions forward
    for the price-derived features. Returns an array of 24 predicted prices.
    """
    history = list(history_actual)  # actual prices strictly before day_start
    day_index = pd.date_range(day_start, periods=24, freq="h")
    preds = np.empty(24, dtype=float)

    for h, ts in enumerate(day_index):
        row = df.loc[ts, feature_cols].copy()

        # Overwrite the leaky price-derived columns with recursively-safe values.
        row["price_lag_1h"] = history[-1]
        row["price_lag_24h"] = history[-24]
        row["price_lag_168h"] = history[-168]
        row["price_lag_336h"] = history[-336]

        window_24 = np.asarray(history[-24:], dtype=float)
        window_168 = np.asarray(history[-168:], dtype=float)
        row["price_roll_mean_24h"] = window_24.mean()
        row["price_roll_std_24h"] = window_24.std(ddof=1)  # matches pandas .rolling().std() default
        row["price_roll_mean_168h"] = window_168.mean()
        row["price_roll_std_168h"] = window_168.std(ddof=1)

        X = row[feature_cols].to_numpy(dtype=float).reshape(1, -1)
        pred = float(model.predict(X)[0])

        preds[h] = pred
        history.append(pred)  # this hour's prediction feeds hour h+1's lag_1h

    return preds


def build_day_ahead_forecasts(
    model_name: str,
    force_recompute: bool = False,
) -> pd.Series:
    """Generate (or load cached) recursive day-ahead forecasts for every day
    in the test period. Returns a pd.Series indexed by timestamp."""
    cache_path = PROCESSED_DIR / f"forecasts_{model_name}.parquet"
    if cache_path.exists() and not force_recompute:
        return pd.read_parquet(cache_path)["forecast_price_eur_mwh"]

    df = pd.read_parquet(UPSTREAM_FEATURES_PATH)
    feature_cols = load_feature_cols(df)
    model = load_upstream_model(model_name)

    full_actual_prices = df[TARGET_COL]
    test_dates = pd.date_range(TEST_START, TEST_END, freq="D")

    rows: list[dict] = []
    for day_start in test_dates:
        history_actual = full_actual_prices[full_actual_prices.index < day_start].to_numpy()
        if len(history_actual) < 336:
            continue  # would need bootstrap handling; doesn't occur in this dataset
        preds = recursive_forecast_day(model, df, feature_cols, day_start, history_actual)
        day_index = pd.date_range(day_start, periods=24, freq="h")
        for ts, p in zip(day_index, preds):
            rows.append({"timestamp": ts, "forecast_price_eur_mwh": p})

    out = pd.DataFrame(rows).set_index("timestamp")
    out.to_parquet(cache_path)
    return out["forecast_price_eur_mwh"]


def _print_forecast_diagnostics(model_name: str, forecast: pd.Series, actual: pd.Series) -> None:
    aligned = pd.DataFrame({"forecast": forecast, "actual": actual}).dropna()
    mae = float((aligned["forecast"] - aligned["actual"]).abs().mean())
    rmse = float(np.sqrt(((aligned["forecast"] - aligned["actual"]) ** 2).mean()))
    print(f"\n--- {model_name.upper()} recursive day-ahead forecast quality ---")
    print(f"MAE  : {mae:.2f} EUR/MWh   (upstream one-step-ahead benchmark MAE was ~8.6-8.7 EUR/MWh)")
    print(f"RMSE : {rmse:.2f} EUR/MWh")
    print(
        "Recursive MAE is expected to exceed the one-step benchmark figure: "
        "errors compound through the day as later hours depend on the model's "
        "own earlier predictions instead of true lagged prices."
    )


def run_forecast_scenario(
    model_name: str,
    revenue_filename_stem: str,
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """End-to-end: build recursive forecasts for `model_name`, then dispatch
    the battery against those forecasts and realize revenue at actual prices.
    """
    forecast = build_day_ahead_forecasts(model_name, force_recompute=force_recompute)
    actual = load_actual_prices()

    _print_forecast_diagnostics(model_name, forecast, actual)

    battery = Battery()
    hourly_df, daily_df = run_rolling_simulation(
        objective_prices=forecast,
        actual_prices=actual,
        battery=battery,
        scenario_name=revenue_filename_stem,
        force_recompute=force_recompute,
    )
    return hourly_df, daily_df


def _print_gap_summary(
    perfect_daily: pd.DataFrame, forecast_daily: pd.DataFrame, model_label: str
) -> None:
    merged = perfect_daily.merge(
        forecast_daily, on="date", suffixes=("_perfect", "_forecast")
    )
    n_days = len(merged)
    perfect_total = merged["revenue_eur_perfect"].sum()
    forecast_total = merged["revenue_eur_forecast"].sum()
    gap_total = perfect_total - forecast_total
    gap_pct = 100 * gap_total / perfect_total

    perfect_annual = perfect_total * 365 / n_days
    forecast_annual = forecast_total * 365 / n_days
    gap_annual = gap_total * 365 / n_days

    print(f"\n{'=' * 60}")
    print(f"FORECAST VALUE GAP -- {model_label}")
    print(f"{'=' * 60}")
    print(f"Days compared               : {n_days}")
    print(f"Perfect foresight revenue   : EUR {perfect_total:,.2f}  (test period)  |  EUR {perfect_annual:,.2f}/yr annualized")
    print(f"{model_label} dispatch revenue: EUR {forecast_total:,.2f}  (test period)  |  EUR {forecast_annual:,.2f}/yr annualized")
    print(f"Forecast value gap          : EUR {gap_total:,.2f}  (test period)  |  EUR {gap_annual:,.2f}/yr annualized")
    print(f"Gap as % of perfect foresight: {gap_pct:.1f}%")


def main() -> None:
    # Perfect foresight must already be cached from Phase 2; load it rather
    # than recomputing.
    perfect_daily_path = PROCESSED_DIR / "revenue_perfect_foresight.parquet"
    if not perfect_daily_path.exists():
        raise RuntimeError(
            "Perfect foresight results not found -- run `python -m src.optimizer` first."
        )
    perfect_daily = pd.read_parquet(perfect_daily_path)

    _, xgb_daily = run_forecast_scenario(
        model_name="xgb",
        revenue_filename_stem="forecast_dispatch",  # -> revenue_forecast_dispatch.parquet
    )
    _print_gap_summary(perfect_daily, xgb_daily, "XGBoost")

    _, lgbm_daily = run_forecast_scenario(
        model_name="lgbm",
        revenue_filename_stem="lgbm_dispatch",  # -> revenue_lgbm_dispatch.parquet
    )
    _print_gap_summary(perfect_daily, lgbm_daily, "LightGBM")


if __name__ == "__main__":
    main()
