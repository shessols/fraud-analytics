import pandas as pd

from fraud_analytics.overlap import multi_rule_entities, overlap_matrix, rule_hits

RULES = [
    ("voucher", "customer", "customer_id"),
    ("refund", "customer", "customer_id"),
    ("self_buy", "seller", "seller_id"),
]


def results():
    return {
        "voucher": pd.DataFrame({"customer_id": ["C1", "C2", "C3", "C3"]}),  # C3 listed twice
        "refund": pd.DataFrame({"customer_id": ["C2", "C3", "C9"]}),
        # a seller id that equals a customer id must not count as the same entity
        "self_buy": pd.DataFrame({"seller_id": ["C2", "S1"]}),
    }


def test_rule_hits_drops_duplicate_ids_within_a_rule():
    hits = rule_hits(results(), RULES)
    assert len(hits) == 3 + 3 + 2
    assert set(hits.columns) == {"entity_type", "entity_id", "rule"}


def test_multi_rule_entities_keeps_entity_types_apart():
    multi = multi_rule_entities(rule_hits(results(), RULES))
    assert list(zip(multi.entity_type, multi.entity_id, multi.n_rules, strict=True)) == [
        ("customer", "C2", 2),
        ("customer", "C3", 2),
    ]
    assert multi.iloc[0]["rules"] == "refund, voucher"


def test_min_rules_threshold():
    hits = rule_hits(results(), RULES)
    assert len(multi_rule_entities(hits, min_rules=1)) == 6  # C1 C2 C3 C9 + sellers C2 S1
    assert multi_rule_entities(hits, min_rules=3).empty


def test_overlap_matrix_counts_shared_entities():
    m = overlap_matrix(rule_hits(results(), RULES))
    assert m.loc["voucher", "voucher"] == 3
    assert m.loc["voucher", "refund"] == m.loc["refund", "voucher"] == 2
    assert m.loc["voucher", "self_buy"] == 0  # same id string, different entity type


def test_overlap_on_the_real_rules(con, tables):
    from fraud_analytics.report import RULES as REPORT_RULES
    from fraud_analytics.sql_runner import run_file

    rules = [(name, entity, col) for name, entity, col, _ in REPORT_RULES]
    res = {name: run_file(con, f"{name}.sql") for name, _, _ in rules}
    hits = rule_hits(res, rules)
    m = overlap_matrix(hits)
    for name, _, col in rules:
        assert m.loc[name, name] == res[name][col].nunique()
    multi = multi_rule_entities(hits)
    assert (multi["n_rules"] >= 2).all()
