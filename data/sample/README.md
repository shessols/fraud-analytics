# Sample data (synthetic)

Every row in this folder is **made up** by `src/fraud_analytics/generate.py`
(seeded, `--seed 42` by default). No real customers, sellers, employees, orders or
company data are used. The CSVs are not committed; regenerate them with:

```bash
PYTHONPATH=src python -m fraud_analytics.generate --out data/sample
```

Tables: `areas`, `campaigns`, `customers`, `sellers`, `products`, `price_changes`,
`employees`, `orders`, `refunds`, `experiment_assignments`, `labels`.

`labels` holds the planted ground truth for customers (`genuine`, `voucher_ring`,
`refund_abuser`, `seller_fake_buyer`, `insider_accomplice`), sellers (`genuine`,
`self_buying`, `price_spam`) and employees (`genuine`, `insider`). It exists only
because the data is synthetic; it is used to score the detection rules and to split
"good customers hurt" in the A/B test.
