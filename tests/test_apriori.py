"""Vérifie notre Apriori sur un exemple du cours puis contre mlxtend."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mining.apriori import apriori, association_rules  # noqa: E402
from mining.data import load_students  # noqa: E402
from mining.items import build_transactions  # noqa: E402

BASKETS = [
    {"pain", "lait"},
    {"pain", "couches", "bière", "oeufs"},
    {"lait", "couches", "bière", "cola"},
    {"pain", "lait", "couches", "bière"},
    {"pain", "lait", "couches", "cola"},
]


def test_small_example():
    freq = apriori(BASKETS, min_support=0.6)
    assert freq[frozenset({"pain"})] == pytest.approx(0.8)
    assert freq[frozenset({"couches", "bière"})] == pytest.approx(0.6)
    assert frozenset({"pain", "lait", "couches"}) not in freq  # support 0.4

    rules = association_rules(freq, min_confidence=0.9)
    pairs = {(tuple(r.antecedent), tuple(r.consequent)) for r in rules.itertuples()}
    assert (("bière",), ("couches",)) in pairs  # confiance 3/3


def test_same_itemsets_as_mlxtend():
    mlxtend = pytest.importorskip("mlxtend.frequent_patterns")
    from mlxtend.preprocessing import TransactionEncoder

    transactions = build_transactions(load_students())
    ours = apriori(transactions, min_support=0.08, max_len=3)

    te = TransactionEncoder()
    onehot = pd.DataFrame(te.fit_transform([sorted(t) for t in transactions]), columns=te.columns_)
    ref = mlxtend.apriori(onehot, min_support=0.08, use_colnames=True, max_len=3)
    ref = dict(zip(ref["itemsets"], ref["support"]))

    assert set(ours) == set(ref)
    for itemset, support in ref.items():
        assert ours[itemset] == pytest.approx(support)
