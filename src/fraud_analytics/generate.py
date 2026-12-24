"""Synthetic food delivery data with planted abuse patterns.

Everything here is made up. No real customer, order, rider or restaurant data is
used. The generator is seeded, so the same seed always gives the same tables.

Planted patterns (ground truth goes to the `labels` table):

* voucher_ring   - groups of new accounts that share a device and a delivery
                   address, each redeeming the new-user voucher once, then going quiet.
* refund_abuser  - customers who claim "item missing" / "not delivered" refunds on a
                   large share of their orders.
* collusion      - riders who mark orders from one or two partner restaurants as
                   delivered in a few minutes, followed by "not delivered" refund claims.

Two interventions are simulated so they can be measured:

* A/B test (exp_refund_cap, Nov 23 - Dec 20): in the treatment arm a refund is sent
  to manual review when the customer already had 2+ refunds paid in the last 30 days
  or the amount is above Rs 1,500. Review denies most abusive claims and some genuine
  ones; a genuine customer who is denied orders less afterwards.
* City rollout (Lahore, from Nov 16): one new-user voucher per device. Karachi and
  Islamabad keep the old rule, which makes a difference-in-differences design.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

START = datetime(2026, 10, 1)
END = datetime(2026, 12, 21)  # exclusive
AB_START = datetime(2026, 11, 23)
AB_END = datetime(2026, 12, 21)  # exclusive (4 weeks)
ROLLOUT_CITY = "Lahore"
ROLLOUT_DATE = datetime(2026, 11, 16)

CITIES = ["Karachi", "Lahore", "Islamabad"]
CITY_WEIGHTS = [0.5, 0.3, 0.2]
NEW_USER_VOUCHER = "WELCOME50"
PROMO_VOUCHER = "WEEKEND20"
REVIEW_AMOUNT = 1500
REVIEW_PRIOR_REFUNDS = 2


@dataclass
class Tables:
    customers: list = field(default_factory=list)
    orders: list = field(default_factory=list)
    refunds: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    assignments: list = field(default_factory=list)


def variant_for(customer_id: str) -> str:
    """Deterministic 50/50 split, like hashing a user id in an experiment service."""
    h = int(hashlib.sha256(f"exp_refund_cap:{customer_id}".encode()).hexdigest(), 16)
    return "treatment" if h % 2 else "control"


class Generator:
    def __init__(self, seed: int = 42, n_customers: int = 10_000):
        self.rng = np.random.default_rng(seed)
        self.n_customers = n_customers
        self.t = Tables()
        self._order_seq = 0
        self._refund_seq = 0
        self._device_seq = 0
        self._address_seq = 0
        self._cust_seq = 0
        # device_id -> set of customers that already redeemed the new-user voucher
        self.device_voucher_used: dict[str, int] = {}
        self._build_merchants()

    # ---------- ids ----------
    def _new_id(self, prefix: str, attr: str) -> str:
        n = getattr(self, attr) + 1
        setattr(self, attr, n)
        return f"{prefix}{n:06d}"

    def new_device(self) -> str:
        return self._new_id("D", "_device_seq")

    def new_address(self) -> str:
        return self._new_id("A", "_address_seq")

    # ---------- reference data ----------
    def _build_merchants(self) -> None:
        cuisines = ["biryani", "burgers", "pizza", "bbq", "chinese", "desserts", "karahi"]
        self.restaurants = pd.DataFrame(
            {
                "restaurant_id": [f"R{i:04d}" for i in range(1, 301)],
                "city": self.rng.choice(CITIES, 300, p=CITY_WEIGHTS),
                "cuisine": self.rng.choice(cuisines, 300),
            }
        )
        self.riders = pd.DataFrame(
            {
                "rider_id": [f"P{i:04d}" for i in range(1, 401)],
                "city": self.rng.choice(CITIES, 400, p=CITY_WEIGHTS),
            }
        )
        self.rest_by_city = {
            c: self.restaurants.loc[self.restaurants.city == c, "restaurant_id"].to_numpy()
            for c in CITIES
        }
        self.rider_by_city = {
            c: self.riders.loc[self.riders.city == c, "rider_id"].to_numpy() for c in CITIES
        }

    # ---------- helpers ----------
    def rand_time(self, lo: datetime, hi: datetime) -> datetime:
        span = (hi - lo).total_seconds()
        return lo + timedelta(seconds=float(self.rng.uniform(0, span)))

    def add_customer(self, city, signup, device, address, label, ring_id=None) -> str:
        cid = self._new_id("C", "_cust_seq")
        self.t.customers.append(
            {
                "customer_id": cid,
                "city": city,
                "signup_ts": signup,
                "signup_device_id": device,
                "home_address_id": address,
            }
        )
        self.t.labels.append({"customer_id": cid, "label": label, "group_id": ring_id})
        self.t.assignments.append(
            {
                "customer_id": cid,
                "experiment_id": "exp_refund_cap",
                "variant": variant_for(cid),
            }
        )
        return cid

    def voucher_allowed(self, city: str, ts: datetime, device: str) -> bool:
        """Lahore rule after rollout: one new-user voucher per device."""
        if city == ROLLOUT_CITY and ts >= ROLLOUT_DATE:
            return self.device_voucher_used.get(device, 0) == 0
        return True

    def add_order(
        self,
        cid,
        city,
        ts,
        device,
        address,
        gmv,
        voucher=None,
        restaurant=None,
        rider=None,
        delivery_minutes=None,
    ) -> dict:
        oid = self._new_id("O", "_order_seq")
        discount = 0.0
        if voucher == NEW_USER_VOUCHER:
            discount = min(round(gmv * 0.5), 500)
            self.device_voucher_used[device] = self.device_voucher_used.get(device, 0) + 1
        elif voucher == PROMO_VOUCHER:
            discount = min(round(gmv * 0.2), 300)
        if delivery_minutes is None:
            delivery_minutes = float(np.clip(self.rng.normal(33, 9), 12, 90))
        order = {
            "order_id": oid,
            "customer_id": cid,
            "restaurant_id": restaurant or str(self.rng.choice(self.rest_by_city[city])),
            "rider_id": rider or str(self.rng.choice(self.rider_by_city[city])),
            "city": city,
            "order_ts": ts,
            "device_id": device,
            "delivery_address_id": address,
            "payment_method": str(self.rng.choice(["cash", "card", "wallet"], p=[0.55, 0.3, 0.15])),
            "gmv": float(gmv),
            "voucher_code": voucher,
            "discount": float(discount),
            "delivery_minutes": round(delivery_minutes, 1),
        }
        self.t.orders.append(order)
        return order

    def add_refund(self, order, reason, amount, cid, history) -> tuple[str, float]:
        """Apply the refund policy (control or treatment) and record the refund."""
        ts = order["order_ts"] + timedelta(minutes=float(self.rng.uniform(40, 240)))
        in_test = AB_START <= ts < AB_END
        group = variant_for(cid)
        recent_paid = sum(1 for t, paid in history if paid > 0 and ts - t <= timedelta(days=30))
        decision = "auto_approved"
        if in_test and group == "treatment":
            if recent_paid >= REVIEW_PRIOR_REFUNDS or amount > REVIEW_AMOUNT:
                decision = "review"
        paid = amount
        if decision == "review":
            abusive = self._is_abusive(cid)
            deny_p = 0.75 if abusive else 0.15
            if self.rng.random() < deny_p:
                decision, paid = "denied", 0.0
            else:
                decision = "approved_after_review"
        rid = self._new_id("F", "_refund_seq")
        self.t.refunds.append(
            {
                "refund_id": rid,
                "order_id": order["order_id"],
                "customer_id": cid,
                "requested_ts": ts,
                "reason": reason,
                "requested_amount": float(amount),
                "decision": decision,
                "paid_amount": float(paid),
            }
        )
        history.append((ts, paid))
        return decision, paid

    def _is_abusive(self, cid: str) -> bool:
        return self._label.get(cid, "genuine") != "genuine"

    # ---------- populations ----------
    def run(self) -> dict[str, pd.DataFrame]:
        self._label: dict[str, str] = {}
        self._genuine_and_abusers()
        self._voucher_rings()
        self._collusion()
        return self.frames()

    def _order_stream(self, cid, city, devices, addresses, rate, signup, kind):
        """Orders for one customer in time order, with refunds and policy feedback."""
        history: list[tuple[datetime, float]] = []
        ts = max(signup, START)
        first = signup >= START
        churn = 1.0
        while True:
            gap_days = self.rng.exponential(1.0 / (rate * churn))
            ts = ts + timedelta(days=float(gap_days))
            if ts >= END:
                break
            ts = ts.replace(hour=int(self.rng.choice([12, 13, 14, 19, 20, 21, 22, 23])))
            device = devices[0] if self.rng.random() < 0.85 else devices[-1]
            address = addresses[0] if self.rng.random() < 0.8 else addresses[-1]
            gmv = float(np.round(self.rng.lognormal(7.3 if kind == "genuine" else 7.7, 0.45)))
            voucher = None
            if first and self.rng.random() < 0.6 and self.voucher_allowed(city, ts, device):
                voucher = NEW_USER_VOUCHER
            elif ts.weekday() >= 5 and self.rng.random() < 0.15:
                voucher = PROMO_VOUCHER
            first = False
            order = self.add_order(cid, city, ts, device, address, gmv, voucher)
            if kind == "genuine":
                if self.rng.random() < 0.04:
                    reason = str(
                        self.rng.choice(
                            ["quality", "wrong_item", "item_missing", "not_delivered"],
                            p=[0.35, 0.25, 0.3, 0.1],
                        )
                    )
                    amount = round(gmv * float(self.rng.uniform(0.2, 1.0)))
                    decision, _ = self.add_refund(order, reason, amount, cid, history)
                    if decision == "denied":
                        churn *= 0.7  # a denied genuine customer orders less
            else:  # refund abuser
                if self.rng.random() < 0.45:
                    reason = str(
                        self.rng.choice(
                            ["item_missing", "not_delivered", "wrong_item"], p=[0.55, 0.35, 0.1]
                        )
                    )
                    amount = round(gmv * float(self.rng.uniform(0.7, 1.0)))
                    self.add_refund(order, reason, amount, cid, history)

    def _genuine_and_abusers(self) -> None:
        n_abusers = int(self.n_customers * 0.02)
        # a few households share one phone: realistic false positives for device rules
        shared_household_devices = [self.new_device() for _ in range(150)]
        for i in range(self.n_customers):
            kind = "refund_abuser" if i < n_abusers else "genuine"
            city = str(self.rng.choice(CITIES, p=CITY_WEIGHTS))
            signup = self.rand_time(datetime(2025, 6, 1), datetime(2026, 12, 14))
            if kind == "genuine" and i % 40 == 0:
                device = shared_household_devices[(i // 40) % 150]
            else:
                device = self.new_device()
            devices = [device, device if self.rng.random() < 0.7 else self.new_device()]
            home = self.new_address()
            addresses = [home, home if self.rng.random() < 0.6 else self.new_address()]
            cid = self.add_customer(city, signup, device, home, kind)
            self._label[cid] = kind
            rate = float(self.rng.gamma(1.3, 0.08)) if kind == "genuine" else 0.25
            self._order_stream(cid, city, devices, addresses, rate, signup, kind)

    def _voucher_rings(self, n_rings: int = 90) -> None:
        for r in range(1, n_rings + 1):
            ring_id = f"RING{r:03d}"
            city = str(self.rng.choice(CITIES, p=CITY_WEIGHTS))
            start = self.rand_time(START, datetime(2026, 12, 10))
            # after the Lahore rule, most rings stop bothering with Lahore
            if city == ROLLOUT_CITY and start >= ROLLOUT_DATE and self.rng.random() < 0.7:
                continue
            devices = [self.new_device() for _ in range(int(self.rng.integers(1, 3)))]
            address = self.new_address()
            size = int(self.rng.integers(4, 13))
            for _ in range(size):
                signup = start + timedelta(hours=float(self.rng.uniform(0, 24 * 7)))
                device = str(self.rng.choice(devices))
                cid = self.add_customer(city, signup, device, address, "voucher_ring", ring_id)
                self._label[cid] = "voucher_ring"
                ts = signup + timedelta(hours=float(self.rng.uniform(0.2, 6)))
                if ts >= END:
                    continue
                if not self.voucher_allowed(city, ts, device):
                    continue  # no voucher, no point ordering
                gmv = float(np.round(self.rng.uniform(900, 1100)))
                self.add_order(cid, city, ts, device, address, gmv, NEW_USER_VOUCHER)

    def _collusion(self, n_riders: int = 5) -> None:
        for k in range(n_riders):
            city = CITIES[k % 3]
            rider = str(self.rider_by_city[city][k])
            partners = list(self.rng.choice(self.rest_by_city[city], 2, replace=False))
            mules = []
            for _ in range(15):
                device = self.new_device()
                address = self.new_address()
                signup = self.rand_time(datetime(2026, 8, 1), START)
                cid = self.add_customer(city, signup, device, address, "collusion", rider)
                self._label[cid] = "collusion"
                mules.append((cid, device, address))
            for _ in range(int(self.rng.integers(90, 140))):
                cid, device, address = mules[int(self.rng.integers(0, len(mules)))]
                ts = self.rand_time(START, END)
                gmv = float(np.round(self.rng.lognormal(7.6, 0.3)))
                order = self.add_order(
                    cid,
                    city,
                    ts,
                    device,
                    address,
                    gmv,
                    restaurant=str(self.rng.choice(partners, p=[0.75, 0.25])),
                    rider=rider,
                    delivery_minutes=float(np.clip(self.rng.normal(9, 3), 3, 20)),
                )
                if self.rng.random() < 0.6:
                    self.add_refund(order, "not_delivered", gmv, cid, [])

    # ---------- output ----------
    def frames(self) -> dict[str, pd.DataFrame]:
        orders = pd.DataFrame(self.t.orders).sort_values("order_ts").reset_index(drop=True)
        return {
            "customers": pd.DataFrame(self.t.customers),
            "orders": orders,
            "refunds": pd.DataFrame(self.t.refunds),
            "restaurants": self.restaurants,
            "riders": self.riders,
            "experiment_assignments": pd.DataFrame(self.t.assignments),
            "labels": pd.DataFrame(self.t.labels),
        }


def generate(seed: int = 42, n_customers: int = 10_000) -> dict[str, pd.DataFrame]:
    return Generator(seed=seed, n_customers=n_customers).run()


def write_csv(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Generate synthetic food delivery fraud data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--customers", type=int, default=10_000)
    p.add_argument("--out", type=Path, default=Path("data/sample"))
    a = p.parse_args(argv)
    tables = generate(a.seed, a.customers)
    write_csv(tables, a.out)
    for name, df in tables.items():
        print(f"{name:24s} {len(df):>8,d} rows")
    print(f"generated on {date.today()} (seed={a.seed})")


if __name__ == "__main__":
    main()
