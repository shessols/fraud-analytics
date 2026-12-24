"""Synthetic e-commerce marketplace data with planted abuse patterns.

Everything here is made up. No real customer, seller, employee, order or company data
is used. The generator is seeded, so the same seed always gives the same tables.

Who is in the data:

* customers  - shoppers in six Pakistani cities (the "areas")
* sellers    - shops listing products, each with a home area, an owner device and a
               warehouse address
* employees  - customer service agents in three regional hubs who review refunds

Planted patterns (ground truth goes to the `labels` table):

* customer voucher_ring        - new accounts sharing a device and address, each using
                                 the new-user voucher once, then going quiet
* customer refund_abuser       - "item not received" / "empty box" claims on many orders
* seller self_buying           - sellers ordering from their own fake buyer accounts
                                 (on the seller's device or shipped to its warehouse),
                                 often with platform-funded campaign vouchers
* seller price_spam            - list price raised just before a sales campaign so the
                                 campaign "discount" is fake
* employee insider             - agents who approve full refunds for a few accomplice
                                 accounts, mostly at night
* area sales anomalies         - a burst of fake orders in Faisalabad (Dec 3-5) and an
                                 outage in Peshawar (Nov 25)

Two interventions are simulated so they can be measured:

* A/B test (exp_refund_cap, Nov 23 - Dec 20): treatment sends a refund to agent review
  when the customer already had 2+ refunds paid in 30 days or the amount is above
  Rs 1,500. Control reviews only refunds above Rs 15,000.
* Area rollout (Lahore, from Nov 16): one new-user voucher per device. Other areas keep
  the old rule, which makes a difference-in-differences design.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

START = datetime(2026, 10, 1)
END = datetime(2026, 12, 21)  # exclusive
AB_START = datetime(2026, 11, 23)
AB_END = datetime(2026, 12, 21)  # exclusive (4 weeks)
ROLLOUT_AREA = "Lahore"
ROLLOUT_DATE = datetime(2026, 11, 16)
BURST_AREA, BURST_DAYS = "Faisalabad", (datetime(2026, 12, 3), datetime(2026, 12, 6))
OUTAGE_AREA, OUTAGE_DAY = "Peshawar", datetime(2026, 11, 25)

# area, region, customer weight, customer service hub
AREAS = [
    ("Karachi", "Sindh", 0.30, "Karachi"),
    ("Hyderabad", "Sindh", 0.08, "Karachi"),
    ("Lahore", "Punjab", 0.25, "Lahore"),
    ("Faisalabad", "Punjab", 0.10, "Lahore"),
    ("Islamabad", "Islamabad Capital Territory", 0.15, "Islamabad"),
    ("Peshawar", "Khyber Pakhtunkhwa", 0.12, "Islamabad"),
]
AREA_NAMES = [a[0] for a in AREAS]
AREA_WEIGHTS = [a[2] for a in AREAS]
REGION = {a[0]: a[1] for a in AREAS}
HUB = {a[0]: a[3] for a in AREAS}

CAMPAIGNS = [
    ("11.11", datetime(2026, 11, 11), datetime(2026, 11, 14)),
    ("12.12", datetime(2026, 12, 12), datetime(2026, 12, 14)),
]
CATEGORY_PRICE = {  # median price in Rs, lognormal sigma
    "electronics": (7500, 0.6),
    "fashion": (2500, 0.5),
    "home": (3500, 0.5),
    "beauty": (1500, 0.4),
    "grocery": (1200, 0.4),
}
NEW_USER_VOUCHER = "WELCOME50"
CAMPAIGN_VOUCHER = "SALE10"
CONTROL_REVIEW_AMOUNT = 15000
TREATMENT_REVIEW_AMOUNT = 1500
REVIEW_PRIOR_REFUNDS = 2


def variant_for(customer_id: str) -> str:
    """Deterministic 50/50 split, like hashing a user id in an experiment service."""
    h = int(hashlib.sha256(f"exp_refund_cap:{customer_id}".encode()).hexdigest(), 16)
    return "treatment" if h % 2 else "control"


def campaign_at(ts: datetime):
    for name, s, e in CAMPAIGNS:
        if s <= ts < e:
            return name
    return None


class Generator:
    def __init__(self, seed: int = 42, n_customers: int = 10_000):
        self.rng = np.random.default_rng(seed)
        self.n_customers = n_customers
        self.seq: dict[str, int] = {}
        self.customers, self.orders, self.refunds, self.labels = [], [], [], []
        self.assignments, self.price_changes = [], []
        self.device_voucher_used: dict[str, int] = {}
        self.kind: dict[str, str] = {}
        self.insider_for: dict[str, str] = {}  # accomplice customer -> insider employee

    # ---------- ids and helpers ----------
    def new_id(self, prefix: str, width: int = 6) -> str:
        n = self.seq.get(prefix, 0) + 1
        self.seq[prefix] = n
        return f"{prefix}{n:0{width}d}"

    def rand_time(self, lo: datetime, hi: datetime) -> datetime:
        return lo + timedelta(seconds=float(self.rng.uniform(0, (hi - lo).total_seconds())))

    def label(self, entity_type: str, entity_id: str, label: str, group_id=None) -> None:
        self.labels.append(
            {
                "entity_type": entity_type,
                "entity_id": entity_id,
                "label": label,
                "group_id": group_id,
            }
        )

    # ---------- reference data ----------
    def build_sellers_and_products(self, n_sellers: int = 500) -> None:
        cats = list(CATEGORY_PRICE)
        rows, prods = [], []
        self.seller_kind: dict[str, str] = {}
        for i in range(n_sellers):
            sid = self.new_id("S", 4)
            if i < 20:
                kind = "self_buying"
                area = BURST_AREA if i < 3 else str(self.rng.choice(AREA_NAMES, p=AREA_WEIGHTS))
            elif i < 45:
                kind = "price_spam"
                area = str(self.rng.choice(AREA_NAMES, p=AREA_WEIGHTS))
            else:
                kind = "genuine"
                area = str(self.rng.choice(AREA_NAMES, p=AREA_WEIGHTS))
            cat = "electronics" if i < 3 else str(self.rng.choice(cats))
            rows.append(
                {
                    "seller_id": sid,
                    "area": area,
                    "category": cat,
                    "joined_ts": self.rand_time(datetime(2023, 1, 1), datetime(2026, 9, 1)),
                    "owner_device_id": self.new_id("D"),
                    "warehouse_address_id": self.new_id("W"),
                }
            )
            self.seller_kind[sid] = kind
            self.label("seller", sid, kind)
            med, sig = CATEGORY_PRICE[cat]
            for _ in range(6):
                pid = self.new_id("P")
                base = float(np.round(self.rng.lognormal(np.log(med), sig), -1))
                prods.append(
                    {"product_id": pid, "seller_id": sid, "category": cat, "base_price": base}
                )
        self.sellers = pd.DataFrame(rows)
        self.products = pd.DataFrame(prods)
        self.seller_area = dict(zip(self.sellers.seller_id, self.sellers.area, strict=True))
        self._build_prices()
        self.product_ids = self.products.product_id.to_numpy()
        prod_region = self.products.seller_id.map(self.seller_area).map(REGION)
        self.products_by_region = {
            r: self.products.loc[prod_region == r, "product_id"].to_numpy()
            for r in set(REGION.values())
        }
        self.products_by_seller = (
            self.products.groupby("seller_id")["product_id"].apply(list).to_dict()
        )

    def _build_prices(self) -> None:
        """Price history. Prices are (list, sale); the shopper pays the sale price."""
        self.schedule: dict[str, list[tuple[datetime, float, float]]] = {}
        for p in self.products.itertuples():
            base = p.base_price
            sched = [(START, base, base)]
            spam = self.seller_kind[p.seller_id] == "price_spam" and self.rng.random() < 0.8
            for _, s, e in CAMPAIGNS:
                if spam:
                    raised = round(base * float(self.rng.uniform(1.5, 2.0)), -1)
                    pre = s - timedelta(days=float(self.rng.uniform(3, 8)))
                    sched.append((pre, raised, raised))
                    # "45% off" the raised price, which is really about the usual price
                    sched.append((s, raised, round(base * float(self.rng.uniform(0.95, 1.05)), -1)))
                elif self.rng.random() < 0.6:
                    sched.append(
                        (s, base, round(base * (1 - float(self.rng.uniform(0.05, 0.3))), -1))
                    )
                else:
                    continue
                sched.append((e, base, base))
            self.schedule[p.product_id] = sched
            for ts, lst, sale in sched:
                self.price_changes.append(
                    {
                        "product_id": p.product_id,
                        "seller_id": p.seller_id,
                        "effective_ts": ts,
                        "list_price": lst,
                        "sale_price": sale,
                    }
                )

    def price(self, product_id: str, ts: datetime) -> float:
        current = None
        for eff, _, sale in self.schedule[product_id]:
            if eff <= ts:
                current = sale
            else:
                break
        return current

    def build_employees(self, per_hub: int = 20) -> None:
        rows = []
        self.agents_by_hub: dict[str, list[str]] = {}
        for hub in ["Karachi", "Lahore", "Islamabad"]:
            for _ in range(per_hub):
                eid = self.new_id("E", 4)
                rows.append(
                    {
                        "employee_id": eid,
                        "team": "customer_service",
                        "hub": hub,
                        "hired_ts": self.rand_time(datetime(2022, 1, 1), datetime(2026, 8, 1)),
                    }
                )
                self.agents_by_hub.setdefault(hub, []).append(eid)
        self.employees = pd.DataFrame(rows)
        self.insiders = [self.agents_by_hub[h][0] for h in ["Karachi", "Lahore", "Islamabad"]]
        for eid in self.employees.employee_id:
            self.label("employee", eid, "insider" if eid in self.insiders else "genuine")

    # ---------- customers and orders ----------
    def add_customer(self, area, signup, device, address, kind, group_id=None) -> str:
        cid = self.new_id("C")
        self.customers.append(
            {
                "customer_id": cid,
                "area": area,
                "region": REGION[area],
                "signup_ts": signup,
                "signup_device_id": device,
                "home_address_id": address,
            }
        )
        self.label("customer", cid, kind, group_id)
        self.assignments.append(
            {"customer_id": cid, "experiment_id": "exp_refund_cap", "variant": variant_for(cid)}
        )
        self.kind[cid] = kind
        return cid

    def voucher_allowed(self, area: str, ts: datetime, device: str) -> bool:
        """Lahore rule after rollout: one new-user voucher per device."""
        if area == ROLLOUT_AREA and ts >= ROLLOUT_DATE:
            return self.device_voucher_used.get(device, 0) == 0
        return True

    def add_order(self, cid, area, ts, device, address, product_id, voucher=None, payment=None):
        qty = 1 if self.rng.random() < 0.85 else 2
        gmv = self.price(product_id, ts) * qty
        discount = 0.0
        if voucher == NEW_USER_VOUCHER:
            discount = min(round(gmv * 0.5), 500)
            self.device_voucher_used[device] = self.device_voucher_used.get(device, 0) + 1
        elif voucher == CAMPAIGN_VOUCHER:
            discount = min(round(gmv * 0.1), 1000)
        status = "cancelled" if self.rng.random() < 0.05 else "delivered"
        order = {
            "order_id": self.new_id("O", 7),
            "customer_id": cid,
            "seller_id": self.product_seller[product_id],
            "product_id": product_id,
            "area": area,
            "order_ts": ts,
            "device_id": device,
            "delivery_address_id": address,
            "payment_method": payment
            or str(self.rng.choice(["cash_on_delivery", "card", "wallet"], p=[0.6, 0.25, 0.15])),
            "quantity": qty,
            "gmv": float(gmv),
            "voucher_code": voucher,
            "discount": float(discount),
            "status": status,
        }
        self.orders.append(order)
        return order

    def pick_product(self, area: str) -> str:
        if self.rng.random() < 0.5:
            pool = self.products_by_region[REGION[area]]
        else:
            pool = self.product_ids
        return str(pool[int(self.rng.integers(0, len(pool)))])

    def add_refund(self, order, reason, amount, history, night=False):
        """Refund request, decided by the policy of the customer's experiment arm."""
        cid = order["customer_id"]
        ts = order["order_ts"] + timedelta(days=float(self.rng.uniform(1, 8)))
        if night:
            ts = ts.replace(hour=int(self.rng.integers(0, 5)))
        else:
            ts = ts.replace(hour=int(self.rng.integers(9, 21)))
        if ts >= END:
            return None
        in_test = AB_START <= ts < AB_END
        recent_paid = sum(1 for t, paid in history if paid > 0 and ts - t <= timedelta(days=30))
        review = amount > CONTROL_REVIEW_AMOUNT
        if in_test and variant_for(cid) == "treatment":
            review = review or recent_paid >= REVIEW_PRIOR_REFUNDS
            review = review or amount > TREATMENT_REVIEW_AMOUNT
        agent, decision, paid = None, "auto_approved", amount
        decided = ts + timedelta(minutes=float(self.rng.uniform(1, 30)))
        if cid in self.insider_for:  # the insider picks up the accomplice's claim
            agent = self.insider_for[cid]
            decision = "approved_after_review"
            decided = ts + timedelta(minutes=float(self.rng.uniform(5, 90)))
        elif review:
            hub = HUB[order["area"]]
            normal_agents = [a for a in self.agents_by_hub[hub] if a not in self.insiders]
            agent = str(self.rng.choice(normal_agents))
            deny_p = 0.15 if self.kind[cid] == "genuine" else 0.7
            decided = (ts + timedelta(hours=float(self.rng.uniform(2, 30)))).replace(
                hour=int(self.rng.integers(9, 20))
            )
            if self.rng.random() < deny_p:
                decision, paid = "denied", 0.0
            else:
                decision = "approved_after_review"
        self.refunds.append(
            {
                "refund_id": self.new_id("F"),
                "order_id": order["order_id"],
                "customer_id": cid,
                "requested_ts": ts,
                "reason": reason,
                "requested_amount": float(amount),
                "decision": decision,
                "reviewed_by": agent,
                "decided_ts": decided,
                "paid_amount": float(paid),
            }
        )
        history.append((ts, paid))
        return decision

    def demand_multiplier(self, area: str, ts: datetime) -> float:
        m = 2.5 if campaign_at(ts) else 1.0
        if area == OUTAGE_AREA and ts.date() == OUTAGE_DAY.date():
            m *= 0.3  # checkout outage
        return m

    def order_stream(self, cid, area, devices, addresses, rate, signup, kind):
        history: list[tuple[datetime, float]] = []
        ts = max(signup, START)
        first = signup >= START
        churn = 1.0
        max_mult = 2.5
        while True:
            ts = ts + timedelta(days=float(self.rng.exponential(1.0 / (rate * churn * max_mult))))
            if ts >= END:
                break
            if self.rng.random() > self.demand_multiplier(area, ts) / max_mult:
                continue  # thinning: fewer orders outside campaigns
            ts = ts.replace(hour=int(self.rng.choice([10, 12, 14, 16, 19, 20, 21, 22, 23])))
            device = devices[0] if self.rng.random() < 0.85 else devices[-1]
            address = addresses[0] if self.rng.random() < 0.8 else addresses[-1]
            product = self.pick_product(area)
            voucher = None
            if first and self.rng.random() < 0.6 and self.voucher_allowed(area, ts, device):
                voucher = NEW_USER_VOUCHER
            elif campaign_at(ts) and self.rng.random() < 0.35:
                voucher = CAMPAIGN_VOUCHER
            first = False
            order = self.add_order(cid, area, ts, device, address, product, voucher)
            if order["status"] != "delivered":
                continue
            if kind == "genuine":
                if self.rng.random() < 0.04:
                    reason = str(
                        self.rng.choice(
                            ["damaged", "wrong_item", "item_not_received", "empty_box"],
                            p=[0.4, 0.3, 0.2, 0.1],
                        )
                    )
                    amount = round(order["gmv"] * float(self.rng.uniform(0.3, 1.0)))
                    if self.add_refund(order, reason, amount, history) == "denied":
                        churn *= 0.7  # a denied genuine customer shops less
            elif kind == "refund_abuser":
                if self.rng.random() < 0.45:
                    reason = str(
                        self.rng.choice(
                            ["item_not_received", "empty_box", "wrong_item"], p=[0.55, 0.35, 0.1]
                        )
                    )
                    self.add_refund(order, reason, round(order["gmv"]), history)
            elif kind == "insider_accomplice":
                if self.rng.random() < 0.5:
                    self.add_refund(order, "item_not_received", round(order["gmv"]), history, True)

    def genuine_and_abusers(self) -> None:
        n_abusers = int(self.n_customers * 0.02)
        shared_household_devices = [self.new_id("D") for _ in range(150)]
        for i in range(self.n_customers):
            kind = "refund_abuser" if i < n_abusers else "genuine"
            area = str(self.rng.choice(AREA_NAMES, p=AREA_WEIGHTS))
            signup = self.rand_time(datetime(2025, 6, 1), datetime(2026, 12, 14))
            if kind == "genuine" and i % 40 == 0:
                device = shared_household_devices[(i // 40) % 150]  # family shares one phone
            else:
                device = self.new_id("D")
            devices = [device, device if self.rng.random() < 0.7 else self.new_id("D")]
            home = self.new_id("A")
            addresses = [home, home if self.rng.random() < 0.6 else self.new_id("A")]
            cid = self.add_customer(area, signup, device, home, kind)
            rate = float(self.rng.gamma(1.3, 0.08)) if kind == "genuine" else 0.22
            self.order_stream(cid, area, devices, addresses, rate, signup, kind)

    def voucher_rings(self, n_rings: int = 300) -> None:
        for r in range(1, n_rings + 1):
            ring_id = f"RING{r:03d}"
            area = str(self.rng.choice(AREA_NAMES, p=AREA_WEIGHTS))
            start = self.rand_time(START, datetime(2026, 12, 10))
            # after the Lahore rule, most rings stop bothering with Lahore
            if area == ROLLOUT_AREA and start >= ROLLOUT_DATE and self.rng.random() < 0.7:
                continue
            devices = [self.new_id("D") for _ in range(int(self.rng.integers(1, 3)))]
            address = self.new_id("A")
            pool = self.products_by_region[REGION[area]]
            for _ in range(int(self.rng.integers(3, 8))):
                signup = start + timedelta(hours=float(self.rng.uniform(0, 24 * 7)))
                device = str(self.rng.choice(devices))
                cid = self.add_customer(area, signup, device, address, "voucher_ring", ring_id)
                ts = signup + timedelta(hours=float(self.rng.uniform(0.2, 6)))
                if ts >= END or not self.voucher_allowed(area, ts, device):
                    continue  # no voucher, no point ordering
                # cheap items so the 50% voucher covers most of the price
                for _ in range(20):
                    product = str(pool[int(self.rng.integers(0, len(pool)))])
                    if self.price(product, ts) < 1400:
                        break
                self.add_order(cid, area, ts, device, address, product, NEW_USER_VOUCHER)

    def insider_accomplices(self, per_insider: int = 8) -> None:
        hub_of = dict(zip(self.employees.employee_id, self.employees.hub, strict=True))
        for eid in self.insiders:
            areas = [a for a in AREA_NAMES if HUB[a] == hub_of[eid]]
            for _ in range(per_insider):
                area = str(self.rng.choice(areas))
                device, home = self.new_id("D"), self.new_id("A")
                signup = self.rand_time(datetime(2026, 6, 1), START)
                cid = self.add_customer(area, signup, device, home, "insider_accomplice", eid)
                self.insider_for[cid] = eid
                self.order_stream(cid, area, [device], [home], 0.12, signup, "insider_accomplice")

    def self_buying_sellers(self) -> None:
        for s in self.sellers.itertuples():
            if self.seller_kind[s.seller_id] != "self_buying":
                continue
            buyers = []
            for _ in range(12):
                device = s.owner_device_id if self.rng.random() < 0.5 else self.new_id("D")
                address = s.warehouse_address_id if self.rng.random() < 0.6 else self.new_id("A")
                signup = self.rand_time(datetime(2026, 9, 1), datetime(2026, 11, 1))
                cid = self.add_customer(
                    s.area, signup, device, address, "seller_fake_buyer", s.seller_id
                )
                buyers.append((cid, device, address, signup))
            own = self.products_by_seller[s.seller_id]
            times = []
            for _ in range(int(self.rng.integers(80, 150))):
                if self.rng.random() < 0.4:  # push rankings during campaigns
                    _, cs, ce = CAMPAIGNS[int(self.rng.integers(0, 2))]
                    times.append(self.rand_time(cs, ce))
                else:
                    times.append(self.rand_time(START, END))
            if s.area == BURST_AREA:
                times += [self.rand_time(*BURST_DAYS) for _ in range(75)]
            for ts in times:
                cid, device, address, signup = buyers[int(self.rng.integers(0, len(buyers)))]
                ts = max(ts, signup + timedelta(hours=1))
                if ts >= END:
                    continue
                voucher = CAMPAIGN_VOUCHER if campaign_at(ts) and self.rng.random() < 0.7 else None
                product = own[int(self.rng.integers(0, len(own)))]
                self.add_order(
                    cid, s.area, ts, device, address, product, voucher, "cash_on_delivery"
                )

    # ---------- run ----------
    def run(self) -> dict[str, pd.DataFrame]:
        self.build_sellers_and_products()
        self.product_seller = dict(
            zip(self.products.product_id, self.products.seller_id, strict=True)
        )
        self.build_employees()
        self.genuine_and_abusers()
        self.voucher_rings()
        self.insider_accomplices()
        self.self_buying_sellers()
        return self.frames()

    def frames(self) -> dict[str, pd.DataFrame]:
        orders = pd.DataFrame(self.orders).sort_values(["order_ts", "order_id"])
        areas = pd.DataFrame(AREAS, columns=["area", "region", "customer_weight", "service_hub"])
        campaigns = pd.DataFrame(CAMPAIGNS, columns=["campaign_id", "start_ts", "end_ts"])
        return {
            "areas": areas.drop(columns="customer_weight"),
            "campaigns": campaigns,
            "customers": pd.DataFrame(self.customers),
            "sellers": self.sellers,
            "products": self.products,
            "price_changes": pd.DataFrame(self.price_changes),
            "employees": self.employees,
            "orders": orders.reset_index(drop=True),
            "refunds": pd.DataFrame(self.refunds),
            "experiment_assignments": pd.DataFrame(self.assignments),
            "labels": pd.DataFrame(self.labels),
        }


def generate(seed: int = 42, n_customers: int = 10_000) -> dict[str, pd.DataFrame]:
    return Generator(seed=seed, n_customers=n_customers).run()


def write_csv(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Generate synthetic e-commerce marketplace data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--customers", type=int, default=10_000)
    p.add_argument("--out", type=Path, default=Path("data/sample"))
    a = p.parse_args(argv)
    tables = generate(a.seed, a.customers)
    write_csv(tables, a.out)
    for name, df in tables.items():
        print(f"{name:24s} {len(df):>8,d} rows")


if __name__ == "__main__":
    main()
