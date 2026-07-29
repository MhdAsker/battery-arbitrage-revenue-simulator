# Results

## Headline number

**A 1 MWh / 1 MW battery dispatched on XGBoost day-ahead price forecasts earns
11.9% less revenue than one dispatched with perfect foresight of the same
prices — equivalent to €3,856/year (annualized from a €3,539 gap over the
335-day 2024 test period).** A LightGBM-driven battery does slightly better,
losing 10.2% (€3,292/year). Perfect foresight itself nets €32,333/year
(annualized); XGBoost-driven dispatch nets €28,477/year; LightGBM-driven
nets €29,041/year.

The gap is not evenly distributed. It roughly triples in autumn (mean
€18.62/day in Sep-Nov vs €6.6-7.0/day in spring/summer for XGBoost), tracking
the sharpest price spikes in the dataset (e.g. a €820/MWh hour on 2024-11-06).
On the single worst day for XGBoost (2024-09-04), perfect foresight earned
€193.16 against a realized €65.58 — the forecast correctly saw *a* peak and
trough coming that day but misjudged *when*, shifting the charge decision from
hour 12 (true cheapest) to hour 0, and the discharge from hour 17 (true peak,
€320/MWh) to hour 18 (already declining). Point-accuracy and dispatch-relevant
accuracy are not the same thing: LightGBM's recursive day-ahead MAE (18.72
€/MWh) is statistically indistinguishable from XGBoost's (18.83 €/MWh), yet it
leaves less revenue on the table — what matters for arbitrage is getting the
*relative ranking* of hours right within a day, not the absolute price level.

## Methodology, honestly stated

This simulation solves one linear program per calendar day (24 hourly
timesteps: charge/discharge power in [0, 1] MW, state of charge in [0, 1] MWh,
90% round-trip efficiency split as √0.9 on each leg, a cycle limit capping
total daily charging at 1 MWh, and a 3 €/MWh throughput cost as a degradation
proxy), with the battery's state of charge carried continuously from one
day's optimum into the next. Two scenarios are compared: a schedule optimized
against actual settled prices (perfect foresight, the theoretical ceiling) and
schedules optimized against **recursively generated** day-ahead forecasts from
the upstream project's pretrained XGBoost/LightGBM models — recursive because
a genuine day-ahead forecast must predict all 24 hours of a day before any of
them are observed, so each hour's prediction feeds the next hour's "previous
price" feature instead of leaking the true value. In both cases, revenue is
always realized at the real settled price; only the forecast-driven case has a
mismatch between the price used to decide the schedule and the price used to
pay for it — that mismatch is the entire "forecast value gap" this project
measures. What this does *not* model: intraday or balancing-market
participation (a real operator can partially correct a bad day-ahead position
after gate closure, which this simulation cannot), forecast uncertainty
(dispatch here treats the point forecast as certain, rather than hedging
against its own error distribution), degradation beyond a flat €/MWh proxy, or
any multi-day/strategic optimization beyond the single-cycle daily cap. The
test window is also only 335 days (2024-01-01 to 2024-11-30, not a full
calendar year) and single-year — 2022-2023 was the forecasting models'
training data, so it's excluded here to avoid evaluating them on data they'd
already memorized.

## What this means for real battery operators

The headline gap — roughly 10-12% of achievable arbitrage revenue, concentrated
in high-volatility periods rather than spread evenly — is a legitimate "value
of forecasting quality" figure that scales with portfolio size: for a real
100 MWh asset this is an annualized six-figure difference, arguably enough to
justify meaningful spend on forecasting infrastructure. It also argues against
treating a day-ahead point forecast as ground truth in a deterministic
optimizer: since the gap is driven by autumn volatility and single-day timing
misses rather than uniform noise, operators get more value from (a) intraday
re-optimization to correct day-ahead mistakes as actuals arrive, and (b)
robust or stochastic dispatch that hedges against forecast error — especially
around its own known-uncertain periods — than from further squeezing a
point-forecast's MAE. A model that is "worse" by MAE (LightGBM here) can still
be the better dispatch input, so model selection for battery arbitrage should
be validated against realized revenue, not forecast-error metrics alone.
