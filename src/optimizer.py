"""Per-day battery dispatch LP + rolling multi-day simulation driver.

===============================================================================
LP FORMULATION (one instance solved per calendar day, 24 hourly timesteps)
===============================================================================

Decision variables (all continuous, t = 0..23):
    charge[t]    in [0, power_mw]      grid-side MW drawn to charge the cell
    discharge[t] in [0, power_mw]      grid-side MW delivered from the cell
State variable (t = 0..24, t=24 is the start-of-next-day carry-over value):
    soc[t]       in [soc_min_mwh, soc_max_mwh]

Objective (maximize), where `price[t]` is whatever price series is being
optimized against (actual prices for perfect foresight, forecast prices for
forecast-driven dispatch -- see run_rolling_simulation):

    sum_t ( discharge[t]*price[t] - charge[t]*price[t]
            - degradation_cost_eur_per_mwh * (charge[t] + discharge[t]) )

Constraints:
    soc[0] = starting_soc_mwh                                   (carry-over)
    soc[t+1] = soc[t] + eta*charge[t] - discharge[t]/eta   for all t  (physics)
    soc_min_mwh <= soc[t] <= soc_max_mwh                   for all t  (capacity)
    0 <= charge[t], discharge[t] <= power_mw               for all t  (power)
    sum_t charge[t] <= max_daily_charge_mwh                           (cycle limit)

Why solve per-day instead of once over the whole test period? Real day-ahead
battery arbitrage commits an entire next day's schedule at once, before any
of that day's prices are realized. Solving one day at a time with SoC carried
from the previous day's solution reproduces that commitment structure, and
is exactly what lets us later swap in forecast prices for the objective while
keeping the physical setup identical to the perfect-foresight case.
===============================================================================
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pulp

from src.battery import Battery

### KEY CONCEPT ###
# This project never re-fetches or re-trains -- it only reads the upstream
# forecasting project's cached features and pickled models. The default path
# below is this machine's clone; override EPEX_BENCHMARK_DIR (env var or .env)
# if the upstream repo lives somewhere else, e.g. after `git clone` on another
# machine: `EPEX_BENCHMARK_DIR=/path/to/epex-price-forecast-benchmark`.
UPSTREAM_ROOT = Path(
    os.environ.get(
        "EPEX_BENCHMARK_DIR",
        r"C:\Users\asker\Documents\GenAIProjects\epex-price-forecast-benchmark",
    )
)
UPSTREAM_FEATURES_PATH = UPSTREAM_ROOT / "data" / "processed" / "features.parquet"

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

TEST_START = "2024-01-01"
TEST_END = "2024-11-30 23:00:00"


@dataclass
class DispatchResult:
    charge_mw: np.ndarray       # shape (24,)
    discharge_mw: np.ndarray    # shape (24,)
    soc_mwh: np.ndarray         # shape (25,) -- soc_mwh[0]=start, soc_mwh[24]=end
    objective_revenue_eur: float  # LP's own objective value on the prices it was fed


def load_actual_prices(
    start: str = TEST_START, end: str = TEST_END
) -> pd.Series:
    """Load real EPEX DE-LU day-ahead prices for the test period from the
    upstream forecasting project. Read-only -- never writes to that repo."""
    df = pd.read_parquet(UPSTREAM_FEATURES_PATH, columns=["price_eur_mwh"])
    return df.loc[start:end, "price_eur_mwh"]


def solve_day(
    prices: np.ndarray,
    battery: Battery,
    starting_soc_mwh: float,
) -> DispatchResult:
    """Solve the 24-hour dispatch LP for one calendar day.

    `prices` is whatever price series the schedule should be OPTIMIZED
    against -- this is the only place forecast vs. actual prices matters.
    Realized revenue against a (possibly different) actual price series is
    computed separately by `realize_revenue`.
    """
    n = len(prices)
    if n != 24:
        raise ValueError(f"solve_day expects exactly 24 hourly prices, got {n}")

    eta = battery.one_way_efficiency

    prob = pulp.LpProblem("battery_dispatch_day", pulp.LpMaximize)

    charge = [
        pulp.LpVariable(f"charge_{t}", lowBound=0, upBound=battery.power_mw)
        for t in range(n)
    ]
    discharge = [
        pulp.LpVariable(f"discharge_{t}", lowBound=0, upBound=battery.power_mw)
        for t in range(n)
    ]
    soc = [
        pulp.LpVariable(f"soc_{t}", lowBound=battery.soc_min_mwh, upBound=battery.soc_max_mwh)
        for t in range(n + 1)
    ]

    prob += soc[0] == starting_soc_mwh

    for t in range(n):
        ### KEY CONCEPT ###
        # Efficiency is applied ASYMMETRICALLY in direction even though the
        # constant (eta) is the same on both sides: charging MULTIPLIES the
        # grid-side MW by eta (only eta of what you draw from the grid
        # actually lands in the cell -- the rest is heat/conversion loss).
        # Discharging DIVIDES the grid-side MW by eta (to deliver 1 MWh to
        # the grid you must pull MORE than 1 MWh out of the cell, since eta
        # of the cell's stored energy is lost before it reaches the meter).
        # Get this backwards (e.g. multiply on both legs) and the battery
        # would appear to manufacture energy on the discharge side --
        # round-trip efficiency would silently become >100%.
        prob += soc[t + 1] == soc[t] + eta * charge[t] - discharge[t] / eta

    ### KEY CONCEPT ###
    # Cycle limit: caps total grid-side energy CHARGED over the day at
    # max_daily_charge_mwh (default 1.0 MWh = one full cycle). Without this,
    # the LP is free to charge/discharge multiple times in a single day
    # whenever the price curve has more than one profitable peak-trough pair
    # (e.g. cheap overnight AND cheap midday solar surplus, with two evening
    # peaks). Real operators often impose a cycle cap to manage warranty
    # cycle-life limits, not because the hardware is incapable of cycling
    # more -- this constraint is an operating-policy choice, not physics.
    prob += pulp.lpSum(charge) <= battery.max_daily_charge_mwh

    revenue_terms = [
        discharge[t] * float(prices[t]) - charge[t] * float(prices[t])
        - battery.degradation_cost_eur_per_mwh * (charge[t] + discharge[t])
        for t in range(n)
    ]
    prob += pulp.lpSum(revenue_terms)

    ### KEY CONCEPT ###
    # No binary "not simultaneous charge+discharge" variable is used. This is
    # a pure LP (continuous only), which solves near-instantly and needs no
    # MILP solver. It's safe because both the round-trip loss (eta < 1) and
    # the degradation cost (> 0) make simultaneous charge+discharge strictly
    # revenue-negative versus doing neither -- the LP relaxation never picks
    # it. This assumption BREAKS if you ever set degradation_cost to 0 AND
    # round_trip_efficiency to 1.0 simultaneously: at that point charging and
    # discharging the same hour becomes revenue-neutral and the solver could
    # return a degenerate (but harmless) solution mixing the two. Add an
    # explicit mutual-exclusivity constraint (binary indicator variable) if
    # you ever need that combination of parameters.
    status = prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"LP did not solve to optimality: {pulp.LpStatus[status]}")

    charge_vals = np.array([pulp.value(c) for c in charge], dtype=float)
    discharge_vals = np.array([pulp.value(d) for d in discharge], dtype=float)
    soc_vals = np.array([pulp.value(s) for s in soc], dtype=float)
    objective_value = float(pulp.value(prob.objective))

    return DispatchResult(
        charge_mw=charge_vals,
        discharge_mw=discharge_vals,
        soc_mwh=soc_vals,
        objective_revenue_eur=objective_value,
    )


def realize_revenue(
    charge_mw: np.ndarray,
    discharge_mw: np.ndarray,
    actual_prices: np.ndarray,
    battery: Battery,
) -> float:
    ### KEY CONCEPT ###
    # This is deliberately a SEPARATE function from the LP objective. For
    # perfect foresight, objective prices == actual prices, so this just
    # reproduces the LP's own objective value. For forecast-driven dispatch
    # (Phase 3), the schedule (charge_mw/discharge_mw) is decided against
    # FORECAST prices inside solve_day, but the battery is paid at the real
    # settled day-ahead price -- that mismatch, evaluated here, is the
    # forecast value gap.
    return float(
        np.sum(
            discharge_mw * actual_prices
            - charge_mw * actual_prices
            - battery.degradation_cost_eur_per_mwh * (charge_mw + discharge_mw)
        )
    )


def run_rolling_simulation(
    objective_prices: pd.Series,
    actual_prices: pd.Series,
    battery: Battery,
    scenario_name: str,
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Roll the per-day LP across every calendar day common to both price
    series, carrying SoC forward. Returns (hourly_df, daily_df) and caches
    both to data/processed/.

    `objective_prices` drives what the LP optimizes against (forecast or
    actual). `actual_prices` is always the real settled price, used to
    realize revenue on the resulting schedule. Pass the same series for both
    to get the perfect-foresight scenario.
    """
    hourly_path = PROCESSED_DIR / f"dispatch_{scenario_name}.parquet"
    daily_path = PROCESSED_DIR / f"revenue_{scenario_name}.parquet"

    if hourly_path.exists() and daily_path.exists() and not force_recompute:
        return pd.read_parquet(hourly_path), pd.read_parquet(daily_path)

    dates = pd.DatetimeIndex(sorted(set(objective_prices.index.normalize())))

    soc = battery.initial_soc_mwh
    hourly_rows: list[dict] = []
    daily_rows: list[dict] = []

    for date in dates:
        day_index = pd.date_range(date, periods=24, freq="h")
        try:
            obj_day = objective_prices.reindex(day_index).to_numpy()
            act_day = actual_prices.reindex(day_index).to_numpy()
        except KeyError:
            continue
        if np.isnan(obj_day).any() or np.isnan(act_day).any():
            continue  # incomplete boundary day -- skip rather than fabricate

        result = solve_day(obj_day, battery, soc)
        hourly_revenue = (
            result.discharge_mw * act_day
            - result.charge_mw * act_day
            - battery.degradation_cost_eur_per_mwh * (result.charge_mw + result.discharge_mw)
        )
        day_revenue = float(hourly_revenue.sum())

        for h in range(24):
            hourly_rows.append(
                {
                    "timestamp": day_index[h],
                    "date": date,
                    "hour": h,
                    "objective_price_eur_mwh": obj_day[h],
                    "actual_price_eur_mwh": act_day[h],
                    "charge_mw": result.charge_mw[h],
                    "discharge_mw": result.discharge_mw[h],
                    "soc_start_mwh": result.soc_mwh[h],
                    "soc_end_mwh": result.soc_mwh[h + 1],
                    "hourly_revenue_eur": hourly_revenue[h],
                }
            )

        daily_rows.append(
            {
                "date": date,
                "revenue_eur": day_revenue,
                "total_charge_mwh": float(result.charge_mw.sum()),
                "total_discharge_mwh": float(result.discharge_mw.sum()),
                "cycles_used": float(result.charge_mw.sum()) / battery.max_daily_charge_mwh,
            }
        )

        soc = result.soc_mwh[-1]  # carry SoC into the next day

    hourly_df = pd.DataFrame(hourly_rows)
    daily_df = pd.DataFrame(daily_rows)

    hourly_df.to_parquet(hourly_path)
    daily_df.to_parquet(daily_path)

    return hourly_df, daily_df


def _print_summary(daily_df: pd.DataFrame, hourly_df: pd.DataFrame) -> None:
    n_days = len(daily_df)
    total_revenue = daily_df["revenue_eur"].sum()
    annualized = total_revenue * 365 / n_days

    print("=" * 60)
    print("PERFECT FORESIGHT DISPATCH -- SUMMARY")
    print("=" * 60)
    print(f"Test period days simulated : {n_days}")
    print(f"Total revenue (test period): EUR {total_revenue:,.2f}")
    print(f"Annualized (x365/{n_days})   : EUR {annualized:,.2f}")
    print(f"Average revenue per day    : EUR {total_revenue / n_days:,.2f}")

    print("\n--- Best 10 days ---")
    print(
        daily_df.sort_values("revenue_eur", ascending=False)
        .head(10)[["date", "revenue_eur", "total_charge_mwh", "total_discharge_mwh"]]
        .to_string(index=False)
    )

    print("\n--- Worst 10 days ---")
    print(
        daily_df.sort_values("revenue_eur", ascending=True)
        .head(10)[["date", "revenue_eur", "total_charge_mwh", "total_discharge_mwh"]]
        .to_string(index=False)
    )

    # Sanity check: pick the single best day and show the full hourly schedule
    best_date = daily_df.sort_values("revenue_eur", ascending=False).iloc[0]["date"]
    example = hourly_df[hourly_df["date"] == best_date].sort_values("hour")

    print(f"\n--- Example day schedule: {pd.Timestamp(best_date).date()} (best day) ---")
    print(
        example[
            [
                "hour",
                "actual_price_eur_mwh",
                "charge_mw",
                "discharge_mw",
                "soc_start_mwh",
                "soc_end_mwh",
                "hourly_revenue_eur",
            ]
        ].to_string(index=False)
    )

    # Sanity check: do charge hours correspond to the cheapest hours, and
    # discharge hours to the most expensive hours, on this example day?
    prices_sorted = example.sort_values("actual_price_eur_mwh")
    cheapest_hours = set(prices_sorted.head(6)["hour"])
    priciest_hours = set(prices_sorted.tail(6)["hour"])
    charge_hours = set(example.loc[example["charge_mw"] > 0.01, "hour"])
    discharge_hours = set(example.loc[example["discharge_mw"] > 0.01, "hour"])

    print("\n--- Sanity check ---")
    print(f"6 cheapest hours of the day : {sorted(cheapest_hours)}")
    print(f"Hours the LP chose to charge: {sorted(charge_hours)}")
    print(f"6 priciest hours of the day : {sorted(priciest_hours)}")
    print(f"Hours the LP chose to discharge: {sorted(discharge_hours)}")
    print(
        f"Charge hours subset of 6 cheapest?  {charge_hours.issubset(cheapest_hours)}"
    )
    print(
        f"Discharge hours subset of 6 priciest? {discharge_hours.issubset(priciest_hours)}"
    )


def main() -> None:
    battery = Battery()
    actual_prices = load_actual_prices()
    hourly_df, daily_df = run_rolling_simulation(
        objective_prices=actual_prices,
        actual_prices=actual_prices,
        battery=battery,
        scenario_name="perfect_foresight",
    )
    _print_summary(daily_df, hourly_df)


if __name__ == "__main__":
    main()
