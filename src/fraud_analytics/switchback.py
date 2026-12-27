"""Switchback test: a delivery code (OTP) switched on and off over time in each area.

A customer-level A/B test does not suit every rule. Riders and support teams serve all
customers in an area at once, so treating half of them spills over to the other half.
A switchback flips the whole area on or off for a block of hours instead.

Two things make the analysis different from an A/B test, and both are handled here:

* Carry-over: orders placed just before a switch are delivered just after it, so the first
  hour of each block is mixed. It is dropped as a washout.
* Orders in one block are not independent. The p-value comes from re-randomizing the
  block schedule (Fisher randomization test), not from treating orders as separate samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

AREAS = ["Karachi", "Hyderabad", "Lahore", "Faisalabad", "Islamabad", "Peshawar"]
BLOCK_HOURS = 4
HOURS = 24


@dataclass
class SwitchbackResult:
    effect: float  # change in "not received" claims per 100 orders
    p_value: float
    ci_low: float
    ci_high: float
    n_blocks: int


def simulate(days: int = 28, effect: float = -0.9, seed: int = 0) -> pd.DataFrame:
    """Hourly orders and "item not received" claims. `effect` is in claims per 100 orders."""
    rng = np.random.default_rng(seed)
    n_blocks = days * HOURS // BLOCK_HOURS
    hours = np.arange(days * HOURS)
    demand = 40 + 35 * np.clip(np.sin((hours % 24 - 9) / 24 * 2 * np.pi), 0, None)
    frames = []
    for i, area in enumerate(AREAS):
        schedule = rng.integers(0, 2, n_blocks)
        on = np.repeat(schedule, BLOCK_HOURS)
        previous = np.r_[on[0], on[:-1]]
        first_hour = hours % BLOCK_HOURS == 0
        # during the first hour of a block, half of the orders still follow the old state
        exposure = np.where(first_hour, 0.5 * on + 0.5 * previous, on)
        orders = rng.poisson(demand * (1.4 - 0.12 * i))
        evening = np.isin(hours % 24, [19, 20, 21, 22])
        shock = np.repeat(rng.normal(0, 0.35, n_blocks), BLOCK_HOURS)  # shared within a block
        rate = (3.6 + 0.25 * i + 0.8 * evening + shock + effect * exposure) / 100
        frames.append(
            pd.DataFrame(
                {
                    "area": area,
                    "block": np.repeat(np.arange(n_blocks), BLOCK_HOURS),
                    "hour_in_block": hours % BLOCK_HOURS,
                    "otp_on": on,
                    "orders": orders,
                    "claims": rng.binomial(orders, np.clip(rate, 0.001, 1)),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def to_blocks(hourly: pd.DataFrame, washout_hours: int = 1) -> pd.DataFrame:
    """One row per area and block, without the washout hours."""
    kept = hourly[hourly["hour_in_block"] >= washout_hours]
    blocks = kept.groupby(["area", "block"], as_index=False).agg(
        otp_on=("otp_on", "first"), orders=("orders", "sum"), claims=("claims", "sum")
    )
    blocks["rate"] = 100 * blocks["claims"] / blocks["orders"]
    # compare like with like: remove each area's usual level at this time of day
    blocks["slot"] = blocks["block"] % (HOURS // BLOCK_HOURS)
    blocks["adjusted"] = blocks["rate"] - blocks.groupby(["area", "slot"])["rate"].transform("mean")
    return blocks


def _effects(y: np.ndarray, on: np.ndarray, group: np.ndarray) -> np.ndarray:
    """On-minus-off effect for each row of `on`, adjusting the schedule by group as well."""
    x = on.astype(float)
    for g in np.unique(group):
        idx = group == g
        x[:, idx] -= x[:, idx].mean(axis=1, keepdims=True)
    return (x @ y) / (x**2).sum(axis=1)


def analyse(blocks: pd.DataFrame, n_perm: int = 4000, seed: int = 0) -> SwitchbackResult:
    """Effect, randomization p-value and a 95% interval from the same re-randomization."""
    rng = np.random.default_rng(seed)
    y = blocks["adjusted"].to_numpy()
    group = blocks.groupby(["area", "slot"]).ngroup().to_numpy()
    on = blocks["otp_on"].to_numpy()
    effect = float(_effects(y, on[None, :], group)[0])

    # Remove the estimated effect first, so the spread is the noise around it.
    x = on - pd.Series(on).groupby(group).transform("mean").to_numpy()
    schedules = rng.integers(0, 2, (n_perm, len(y)))
    null = _effects(y - effect * x, schedules, group)
    sharp_null = _effects(y, schedules, group)
    p = (1 + (np.abs(sharp_null) >= abs(effect)).sum()) / (1 + n_perm)
    lo, hi = effect + np.percentile(null, [2.5, 97.5])
    return SwitchbackResult(effect, float(p), float(lo), float(hi), len(y))


def naive_interval(hourly: pd.DataFrame) -> tuple[float, float]:
    """The common mistake: pool all orders as if each one had been randomized."""
    g = hourly.groupby("otp_on")[["claims", "orders"]].sum()
    p = g["claims"] / g["orders"]
    se = np.sqrt((p * (1 - p) / g["orders"]).sum())
    diff = p[1] - p[0]
    z = stats.norm.ppf(0.975)
    return 100 * (diff - z * se), 100 * (diff + z * se)


def coverage(runs: int = 200, effect: float = -0.9, seed: int = 1000) -> dict:
    """Repeat the test on fresh data: how often does each 95% interval contain the truth?"""
    hit = naive_hit = found = 0
    with_washout, without = [], []
    for i in range(runs):
        hourly = simulate(effect=effect, seed=seed + i)
        r = analyse(to_blocks(hourly), n_perm=500, seed=i)
        lo, hi = naive_interval(hourly)
        hit += r.ci_low <= effect <= r.ci_high
        naive_hit += lo <= effect <= hi
        found += r.p_value < 0.05
        with_washout.append(r.effect)
        b = to_blocks(hourly, washout_hours=0)
        g = b.groupby(["area", "slot"]).ngroup().to_numpy()
        without.append(_effects(b["adjusted"].to_numpy(), b["otp_on"].to_numpy()[None, :], g)[0])
    return {
        "runs": runs,
        "coverage": float(hit / runs),
        "naive_coverage": float(naive_hit / runs),
        "power": float(found / runs),
        "mean_effect": float(np.mean(with_washout)),
        "mean_effect_no_washout": float(np.mean(without)),
    }


def main() -> None:
    result = analyse(to_blocks(simulate()))
    print(result)
    print(coverage())
    print("no effect, share of false alarms:", coverage(effect=0.0, seed=5000)["power"])


if __name__ == "__main__":
    main()
