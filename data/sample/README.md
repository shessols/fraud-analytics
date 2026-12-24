# Sample data (synthetic)

Every row in this folder is **made up** by `src/fraud_analytics/generate.py`
(seeded, `--seed 42` by default). No real customers, orders, riders, restaurants
or company data are used.

Regenerate with:

```bash
PYTHONPATH=src python -m fraud_analytics.generate --out data/sample
```

Tables: `customers`, `orders`, `refunds`, `restaurants`, `riders`,
`experiment_assignments`, `labels`.

`labels` holds the planted ground truth (`genuine`, `voucher_ring`,
`refund_abuser`, `collusion`). It exists only because the data is synthetic; it is
used to score the detection rules and to split "good customers hurt" in the A/B
test. Real fraud teams only get labels later and partially (chargebacks, manual
review outcomes, confirmed cases).
