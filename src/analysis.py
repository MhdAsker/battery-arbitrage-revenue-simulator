"""Decomposition of the forecast value gap: seasonality, negative-price days,
and (if available) Dunkelflaute events from the sibling wind/solar project.

Answers three questions (see SKILL.md for the underlying revenue definitions):
1. Which months/seasons does the forecast hurt most?
2. Is the gap larger on days with at least one negative price hour?
3. Do Dunkelflaute days (from ../Dunkelflaute and Price) show a larger gap?
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.optimizer import PROCESSED_DIR, TEST_END, TEST_START, UPSTREAM_FEATURES_PATH

METRICS_DIR = Path(__file__).resolve().parent.parent / "results" / "metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Fixed categorical palette (validated: adjacent-pair CVD delta-E clears the
# colorblind-safe gate) -- same three colors, same order, in every plot.
COLOR_PERFECT = "#2a78d6"   # blue
COLOR_XGB = "#eb6834"       # orange
COLOR_LGBM = "#1baf7a"      # aqua
COLOR_GRID = "#e1e0d9"
COLOR_AXIS = "#c3c2b7"
COLOR_MUTED = "#898781"
COLOR_INK = "#0b0b0b"
COLOR_SECONDARY_INK = "#52514e"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "axes.edgecolor": COLOR_AXIS,
        "axes.labelcolor": COLOR_SECONDARY_INK,
        "text.color": COLOR_INK,
        "xtick.color": COLOR_MUTED,
        "ytick.color": COLOR_MUTED,
        "grid.color": COLOR_GRID,
        "axes.grid": True,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb",
        "savefig.facecolor": "#fcfcfb",
    }
)

# Sibling project, read-only, same machine. Contains labeled low-wind/low-solar
# "Dunkelflaute" events derived independently of this project's price data.
# Override DUNKELFLAUTE_PROJECT_DIR if that repo lives elsewhere on your machine.
DUNKELFLAUTE_PROJECT_DIR = Path(
    os.environ.get(
        "DUNKELFLAUTE_PROJECT_DIR",
        r"C:\Users\asker\Documents\GenAIProjects\Dunkelflaute and Price",
    )
)
DUNKELFLAUTE_EVENTS_PATH = DUNKELFLAUTE_PROJECT_DIR / "data" / "processed" / "dunkelflaute_events.parquet"

_MONTH_TO_SEASON = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}


def load_gap_table() -> pd.DataFrame:
    """Merge perfect-foresight + both forecast-driven daily revenue series
    into one tidy table with per-model forecast-value-gap columns."""
    perfect = pd.read_parquet(PROCESSED_DIR / "revenue_perfect_foresight.parquet")
    xgb = pd.read_parquet(PROCESSED_DIR / "revenue_forecast_dispatch.parquet")
    lgbm = pd.read_parquet(PROCESSED_DIR / "revenue_lgbm_dispatch.parquet")

    df = perfect[["date", "revenue_eur"]].rename(columns={"revenue_eur": "revenue_perfect"})
    df = df.merge(
        xgb[["date", "revenue_eur"]].rename(columns={"revenue_eur": "revenue_xgb"}), on="date"
    )
    df = df.merge(
        lgbm[["date", "revenue_eur"]].rename(columns={"revenue_eur": "revenue_lgbm"}), on="date"
    )

    df["gap_xgb"] = df["revenue_perfect"] - df["revenue_xgb"]
    df["gap_lgbm"] = df["revenue_perfect"] - df["revenue_lgbm"]

    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b")
    df["season"] = df["month"].map(_MONTH_TO_SEASON)

    return df.sort_values("date").reset_index(drop=True)


def add_negative_price_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Flag each day with whether at least one of its 24 hours had a
    negative settled day-ahead price."""
    prices = pd.read_parquet(UPSTREAM_FEATURES_PATH, columns=["price_eur_mwh"])
    prices = prices.loc[TEST_START:TEST_END]
    daily_min = prices["price_eur_mwh"].resample("D").min()
    neg_days = set(daily_min[daily_min < 0].index.normalize())

    df = df.copy()
    df["has_negative_price_hour"] = df["date"].dt.normalize().isin(neg_days)
    return df


def seasonal_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    monthly = (
        df.groupby(["month", "month_name"])
        .agg(
            n_days=("gap_xgb", "size"),
            mean_gap_xgb=("gap_xgb", "mean"),
            mean_gap_lgbm=("gap_lgbm", "mean"),
            total_gap_xgb=("gap_xgb", "sum"),
            total_gap_lgbm=("gap_lgbm", "sum"),
        )
        .reset_index()
        .sort_values("month")
    )
    seasonal = (
        df.groupby("season")
        .agg(
            n_days=("gap_xgb", "size"),
            mean_gap_xgb=("gap_xgb", "mean"),
            mean_gap_lgbm=("gap_lgbm", "mean"),
        )
        .reset_index()
    )
    return monthly, seasonal


def negative_price_analysis(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("has_negative_price_hour")
        .agg(
            n_days=("gap_xgb", "size"),
            mean_gap_xgb=("gap_xgb", "mean"),
            mean_gap_lgbm=("gap_lgbm", "mean"),
        )
        .reset_index()
    )
    return grouped


def dunkelflaute_analysis(df: pd.DataFrame) -> pd.DataFrame | None:
    if not DUNKELFLAUTE_EVENTS_PATH.exists():
        print(
            "Dunkelflaute events file not found at "
            f"{DUNKELFLAUTE_EVENTS_PATH} -- skipping Dunkelflaute connection."
        )
        return None

    events = pd.read_parquet(DUNKELFLAUTE_EVENTS_PATH)
    test_start = pd.Timestamp(TEST_START, tz="UTC")
    test_end = pd.Timestamp(TEST_END + " 23:59:59", tz="UTC") if "23:00" not in TEST_END else pd.Timestamp(TEST_END, tz="UTC")

    overlap = events[(events["end"] >= test_start) & (events["start"] <= test_end)]

    if overlap.empty:
        nearest_before = events[events["end"] < test_start].sort_values("end").tail(1)
        nearest_after = events[events["start"] > test_end].sort_values("start").head(1)
        print(
            f"Found {len(events)} labeled Dunkelflaute events (2020-2024) in the sibling "
            "'Dunkelflaute and Price' project, but NONE overlap this project's "
            f"{TEST_START} to {TEST_END} test period."
        )
        if not nearest_before.empty:
            row = nearest_before.iloc[0]
            print(f"  Nearest event before: {row['start'].date()} -> {row['end'].date()}")
        if not nearest_after.empty:
            row = nearest_after.iloc[0]
            print(f"  Nearest event after : {row['start'].date()} -> {row['end'].date()}")
        print("Skipping the quantitative Dunkelflaute-vs-gap comparison -- no overlapping days exist.")
        return None

    # (Would only run if a future data update adds a 2024-in-range event.)
    event_days: set[pd.Timestamp] = set()
    for _, row in overlap.iterrows():
        span = pd.date_range(row["start"].tz_localize(None).normalize(), row["end"].tz_localize(None).normalize(), freq="D")
        event_days.update(span)

    df = df.copy()
    df["is_dunkelflaute"] = df["date"].dt.normalize().isin(event_days)
    grouped = (
        df.groupby("is_dunkelflaute")
        .agg(n_days=("gap_xgb", "size"), mean_gap_xgb=("gap_xgb", "mean"), mean_gap_lgbm=("gap_lgbm", "mean"))
        .reset_index()
    )
    return grouped


### ===========================================================================
### PHASE 5 -- VISUALIZATIONS
### ===========================================================================
### Note on scope: the upstream forecasting models only have a 2024 (335-day)
### out-of-sample test period -- 2022-2023 was their training data, and
### forecasting on training data would be trivially leaky/overfit, so it's
### excluded here. Plots that could suggest multi-year (2022-2024) coverage
### are therefore scoped to the single 2024-01-01..2024-11-30 test period and
### labeled as such, rather than fabricating years we didn't simulate.
### ===========================================================================


def plot_annual_revenue_bar(df: pd.DataFrame) -> None:
    n_days = len(df)
    totals = {
        "Perfect\nForesight": df["revenue_perfect"].sum(),
        "XGBoost": df["revenue_xgb"].sum(),
        "LightGBM": df["revenue_lgbm"].sum(),
    }
    annualized = {k: v * 365 / n_days for k, v in totals.items()}
    colors = [COLOR_PERFECT, COLOR_XGB, COLOR_LGBM]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    bars = ax.bar(list(annualized.keys()), list(annualized.values()), color=colors, width=0.55, zorder=3)

    for bar, value in zip(bars, annualized.values()):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 500,
            f"EUR {value:,.0f}", ha="center", va="bottom",
            fontsize=11, color=COLOR_INK, fontweight="bold",
        )

    perfect_val = annualized["Perfect\nForesight"]
    for label, key in [("XGBoost", "XGBoost"), ("LightGBM", "LightGBM")]:
        gap = perfect_val - annualized[key]
        gap_pct = 100 * gap / perfect_val
        bar = bars[list(annualized.keys()).index(key)]
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() / 2,
            f"-EUR {gap:,.0f}\n({gap_pct:.1f}%)", ha="center", va="center",
            fontsize=9.5, color="white", fontweight="bold",
        )

    ax.set_ylabel("Annualized revenue (EUR/year)")
    ax.set_title(
        "1 MWh Battery: Perfect Foresight vs. Forecast-Driven Dispatch\n"
        f"(annualized from the {n_days}-day 2024 test period, x365/{n_days})",
        fontsize=12, pad=14,
    )
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "01_annual_revenue_bar.png", dpi=150)
    plt.close(fig)


def plot_daily_gap_timeseries(df: pd.DataFrame) -> None:
    d = df.sort_values("date").set_index("date")
    roll_xgb = d["gap_xgb"].rolling(30, min_periods=10).mean()
    roll_lgbm = d["gap_lgbm"].rolling(30, min_periods=10).mean()

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axhline(0, color=COLOR_AXIS, linewidth=0.8, zorder=1)

    ax.plot(d.index, d["gap_xgb"], color=COLOR_XGB, alpha=0.25, linewidth=0.8, zorder=2)
    ax.plot(d.index, d["gap_lgbm"], color=COLOR_LGBM, alpha=0.25, linewidth=0.8, zorder=2)

    ax.plot(d.index, roll_xgb, color=COLOR_XGB, linewidth=2.2, label="XGBoost (30-day mean)", zorder=3)
    ax.plot(d.index, roll_lgbm, color=COLOR_LGBM, linewidth=2.2, label="LightGBM (30-day mean)", zorder=3)

    ax.set_ylabel("Revenue gap vs. perfect foresight (EUR/day)")
    ax.set_title(
        "Daily Forecast Value Gap -- 2024 Test Period (335 days)\n"
        "No Dunkelflaute events from the sibling project fall within this window (checked, none found)",
        fontsize=12, pad=14,
    )
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "02_daily_gap_timeseries.png", dpi=150)
    plt.close(fig)


def plot_monthly_boxplot(df: pd.DataFrame) -> None:
    month_order = (
        df[["month", "month_name"]].drop_duplicates().sort_values("month")["month_name"].tolist()
    )
    fig, ax = plt.subplots(figsize=(11, 5.5))

    n_months = len(month_order)
    positions_xgb = np.arange(n_months) - 0.18
    positions_lgbm = np.arange(n_months) + 0.18

    data_xgb = [df.loc[df["month_name"] == m, "gap_xgb"].values for m in month_order]
    data_lgbm = [df.loc[df["month_name"] == m, "gap_lgbm"].values for m in month_order]

    box_style = dict(widths=0.32, patch_artist=True, showfliers=False, medianprops=dict(color=COLOR_INK, linewidth=1.4))

    bp1 = ax.boxplot(data_xgb, positions=positions_xgb, **box_style)
    bp2 = ax.boxplot(data_lgbm, positions=positions_lgbm, **box_style)

    for box in bp1["boxes"]:
        box.set(facecolor=COLOR_XGB, alpha=0.75, edgecolor=COLOR_XGB)
    for box in bp2["boxes"]:
        box.set(facecolor=COLOR_LGBM, alpha=0.75, edgecolor=COLOR_LGBM)
    for whisk_cap_key in ("whiskers", "caps"):
        for line in bp1[whisk_cap_key]:
            line.set(color=COLOR_XGB)
        for line in bp2[whisk_cap_key]:
            line.set(color=COLOR_LGBM)

    ax.set_xticks(np.arange(n_months))
    ax.set_xticklabels(month_order)
    ax.set_ylabel("Daily revenue gap vs. perfect foresight (EUR/day)")
    ax.set_title(
        "Seasonality of the Forecast Value Gap -- 2024 Test Period\n"
        "Autumn (Sep-Nov) shows the largest and most volatile gap for both models",
        fontsize=12, pad=14,
    )

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=COLOR_XGB, alpha=0.75, label="XGBoost"),
        plt.Rectangle((0, 0), 1, 1, facecolor=COLOR_LGBM, alpha=0.75, label="LightGBM"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "03_monthly_boxplot.png", dpi=150)
    plt.close(fig)


def plot_example_day(df: pd.DataFrame) -> None:
    ### KEY CONCEPT ###
    # The Perfect Foresight column's price panel has only one line (actual ==
    # objective for that scenario). The XGBoost column shows BOTH the actual
    # settled price (solid) and the forecast price that the schedule was
    # actually optimized against (dashed) -- this is what makes the mechanism
    # visible: wherever the dashed and solid lines disagree on where the
    # peak/trough sits, the schedule below ends up trading at the wrong hour.
    worst_date = df.sort_values("gap_xgb", ascending=False).iloc[0]["date"]

    perfect_hourly = pd.read_parquet(PROCESSED_DIR / "dispatch_perfect_foresight.parquet")
    xgb_hourly = pd.read_parquet(PROCESSED_DIR / "dispatch_forecast_dispatch.parquet")

    perfect_day = perfect_hourly[perfect_hourly["date"] == worst_date].sort_values("hour")
    xgb_day = xgb_hourly[xgb_hourly["date"] == worst_date].sort_values("hour")

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 7), sharey="row", sharex="col",
        gridspec_kw={"height_ratios": [2, 1]},
    )

    price_ymax = max(perfect_day["actual_price_eur_mwh"].max(), xgb_day["actual_price_eur_mwh"].max(),
                      xgb_day["objective_price_eur_mwh"].max()) * 1.1
    power_ylim = 1.15

    # --- Perfect foresight column ---
    ax = axes[0, 0]
    ax.plot(perfect_day["hour"], perfect_day["actual_price_eur_mwh"], color=COLOR_PERFECT, linewidth=2, label="Actual price")
    ax.set_ylim(0, price_ymax)
    ax.set_title("Perfect Foresight", fontsize=12, color=COLOR_PERFECT, fontweight="bold")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.legend(frameon=False, loc="upper left", fontsize=9)

    ax = axes[1, 0]
    ax.bar(perfect_day["hour"], perfect_day["charge_mw"], color=COLOR_PERFECT, alpha=0.9, width=0.8, label="Charge (MW)")
    ax.bar(perfect_day["hour"], -perfect_day["discharge_mw"], color=COLOR_PERFECT, alpha=0.5, width=0.8, label="Discharge (MW)")
    ax.axhline(0, color=COLOR_AXIS, linewidth=0.8)
    ax.set_ylim(-power_ylim, power_ylim)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Charge (+) / Discharge (-) MW")
    ax.legend(frameon=False, loc="upper left", fontsize=9)

    # --- XGBoost-driven column ---
    ax = axes[0, 1]
    ax.plot(xgb_day["hour"], xgb_day["actual_price_eur_mwh"], color=COLOR_PERFECT, linewidth=2, label="Actual price")
    ax.plot(xgb_day["hour"], xgb_day["objective_price_eur_mwh"], color=COLOR_XGB, linewidth=2, linestyle="--", label="XGBoost forecast")
    ax.set_ylim(0, price_ymax)
    ax.set_title("XGBoost-Driven Dispatch", fontsize=12, color=COLOR_XGB, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=9)

    ax = axes[1, 1]
    ax.bar(xgb_day["hour"], xgb_day["charge_mw"], color=COLOR_XGB, alpha=0.9, width=0.8, label="Charge (MW)")
    ax.bar(xgb_day["hour"], -xgb_day["discharge_mw"], color=COLOR_XGB, alpha=0.5, width=0.8, label="Discharge (MW)")
    ax.axhline(0, color=COLOR_AXIS, linewidth=0.8)
    ax.set_ylim(-power_ylim, power_ylim)
    ax.set_xlabel("Hour of day")
    ax.legend(frameon=False, loc="upper left", fontsize=9)

    perfect_rev = perfect_day["hourly_revenue_eur"].sum()
    xgb_rev = xgb_day["hourly_revenue_eur"].sum()
    fig.suptitle(
        f"{pd.Timestamp(worst_date).date()} -- largest single-day XGBoost forecast value gap\n"
        f"Perfect foresight: EUR {perfect_rev:.2f}   |   XGBoost-driven (realized): EUR {xgb_rev:.2f}   "
        f"|   Gap: EUR {perfect_rev - xgb_rev:.2f}",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUTPUTS_DIR / "04_example_day_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    df = load_gap_table()
    df = add_negative_price_flag(df)

    print("=" * 60)
    print("QUESTION 1 -- Seasonal pattern")
    print("=" * 60)
    monthly, seasonal = seasonal_analysis(df)
    print("\n--- By month ---")
    print(monthly.to_string(index=False))
    print("\n--- By season ---")
    print(seasonal.to_string(index=False))
    monthly.to_csv(METRICS_DIR / "gap_by_month.csv", index=False)
    seasonal.to_csv(METRICS_DIR / "gap_by_season.csv", index=False)

    worst_month = monthly.sort_values("mean_gap_xgb", ascending=False).iloc[0]
    best_month = monthly.sort_values("mean_gap_xgb", ascending=True).iloc[0]
    print(
        f"\nWorst month for XGBoost gap: {worst_month['month_name']} "
        f"(mean EUR {worst_month['mean_gap_xgb']:.2f}/day)"
    )
    print(
        f"Best month for XGBoost gap : {best_month['month_name']} "
        f"(mean EUR {best_month['mean_gap_xgb']:.2f}/day)"
    )

    print("\n" + "=" * 60)
    print("QUESTION 2 -- Negative price events")
    print("=" * 60)
    neg_price = negative_price_analysis(df)
    print(neg_price.to_string(index=False))
    neg_price.to_csv(METRICS_DIR / "gap_by_negative_price_day.csv", index=False)

    if len(neg_price) == 2:
        with_neg = neg_price[neg_price["has_negative_price_hour"]].iloc[0]
        without_neg = neg_price[~neg_price["has_negative_price_hour"]].iloc[0]
        ratio = with_neg["mean_gap_xgb"] / without_neg["mean_gap_xgb"]
        print(
            f"\nDays with a negative price hour ({int(with_neg['n_days'])} days): "
            f"mean XGBoost gap EUR {with_neg['mean_gap_xgb']:.2f}/day"
        )
        print(
            f"Days without ({int(without_neg['n_days'])} days): "
            f"mean XGBoost gap EUR {without_neg['mean_gap_xgb']:.2f}/day"
        )
        print(f"Negative-price days have a {ratio:.1f}x larger mean gap")

    print("\n" + "=" * 60)
    print("QUESTION 3 -- Dunkelflaute connection")
    print("=" * 60)
    dunkelflaute_analysis(df)

    print("\n" + "=" * 60)
    print("PHASE 5 -- Generating plots")
    print("=" * 60)
    plot_annual_revenue_bar(df)
    plot_daily_gap_timeseries(df)
    plot_monthly_boxplot(df)
    plot_example_day(df)
    print(f"Saved 4 plots to {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
