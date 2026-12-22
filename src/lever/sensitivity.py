"""Sensitivity to unobserved confounding: the E-value (VanderWeele & Ding, 2017).

The E-value is the minimum strength of association (risk-ratio scale) that a hidden
confounder would need with both treatment and outcome to explain away the effect.
Large E-values mean the conclusion is robust; values near 1 mean a weak hidden
confounder could erase it.

Continuous outcomes are mapped to the risk-ratio scale with RR ~= exp(0.91 * d),
where d is the standardised mean difference (VanderWeele 2017 approximation).
"""

from __future__ import annotations

import math


def evalue_rr(rr: float) -> float:
    if rr <= 0:
        raise ValueError("risk ratio must be positive")
    rr = rr if rr >= 1 else 1 / rr
    return rr + math.sqrt(rr * (rr - 1))


def evalue_continuous(effect: float, se: float, outcome_sd: float) -> dict[str, float]:
    """E-value for the point estimate and for the CI limit closest to the null."""
    d = effect / outcome_sd
    lo, hi = (effect - 1.96 * se) / outcome_sd, (effect + 1.96 * se) / outcome_sd
    point = evalue_rr(math.exp(0.91 * abs(d)))
    if lo <= 0 <= hi:
        ci = 1.0
    else:
        ci = evalue_rr(math.exp(0.91 * min(abs(lo), abs(hi))))
    return {"evalue_point": point, "evalue_ci": ci, "smd": d}
