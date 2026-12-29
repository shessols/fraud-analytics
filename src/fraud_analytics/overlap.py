"""Which accounts do several detection rules flag at once?

Each SQL rule looks at one pattern. An account flagged by two or more rules is a
stronger case for review than one flagged once, and the overlap between rules
shows where they repeat each other and where each one adds something new.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

# (result name, entity type, id column) for each rule whose output lists flagged ids
Rule = tuple[str, str, str]


def rule_hits(results: dict[str, pd.DataFrame], rules: Iterable[Rule]) -> pd.DataFrame:
    """One row per (entity, rule) hit: entity_type, entity_id, rule."""
    frames = []
    for name, entity, col in rules:
        ids = results[name][col].dropna().drop_duplicates()
        frames.append(pd.DataFrame({"entity_type": entity, "entity_id": ids.values, "rule": name}))
    if not frames:
        return pd.DataFrame(columns=["entity_type", "entity_id", "rule"])
    return pd.concat(frames, ignore_index=True)


def multi_rule_entities(hits: pd.DataFrame, min_rules: int = 2) -> pd.DataFrame:
    """Entities flagged by at least `min_rules` different rules, most rules first."""
    grouped = (
        hits.groupby(["entity_type", "entity_id"])["rule"]
        .agg(n_rules="nunique", rules=lambda r: ", ".join(sorted(set(r))))
        .reset_index()
    )
    out = grouped[grouped["n_rules"] >= min_rules]
    return out.sort_values(["n_rules", "entity_type", "entity_id"], ascending=[False, True, True])


def overlap_matrix(hits: pd.DataFrame) -> pd.DataFrame:
    """Rule x rule count of entities both rules flag (diagonal = rule's own total)."""
    rules = sorted(hits["rule"].unique())
    sets = {
        r: set(
            zip(*hits.loc[hits["rule"] == r, ["entity_type", "entity_id"]].values.T, strict=True)
        )
        for r in rules
    }
    return pd.DataFrame(
        [[len(sets[a] & sets[b]) for b in rules] for a in rules], index=rules, columns=rules
    )
