"""Physical parameters for the 1 MWh / 1 MW BESS used throughout this project.

See SKILL.md "Battery model" section for the rationale behind each default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Battery:
    capacity_mwh: float = 1.0
    power_mw: float = 1.0
    round_trip_efficiency: float = 0.90
    soc_min_mwh: float = 0.0
    soc_max_mwh: float = 1.0
    initial_soc_mwh: float = 0.5
    degradation_cost_eur_per_mwh: float = 3.0
    max_daily_charge_mwh: float = 1.0

    @property
    def one_way_efficiency(self) -> float:
        ### KEY CONCEPT ###
        # Round-trip efficiency (eta_RT = 0.90) is split symmetrically across
        # the charge and discharge legs: eta_c = eta_d = sqrt(eta_RT) ~= 0.9487.
        # This is the standard convention when a single round-trip number is
        # all that's available (no separate charger-loss vs inverter-loss
        # datasheet figures). It changes nothing structurally in the LP --
        # if you later get asymmetric numbers (e.g. 95% charge / 94.7%
        # discharge), replace this one property with two separate constants
        # and use them in place of `eta` on each side of the SoC recursion
        # in optimizer.py.
        return math.sqrt(self.round_trip_efficiency)
