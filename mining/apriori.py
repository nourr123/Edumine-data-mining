"""Implémentation de l'algorithme Apriori et de la génération de règles.

Écrite à partir du cours (chapitre 5) : on parcourt le treillis des itemsets
niveau par niveau. À chaque niveau k :
  1. jointure des itemsets fréquents de taille k-1 qui partagent k-2 items ;
  2. élagage des candidats dont un sous-ensemble de taille k-1 n'est pas
     fréquent (propriété d'anti-monotonie du support) ;
  3. comptage du support des candidats restants.

Le comptage se fait sur une matrice booléenne (transactions x items) : le
support d'un itemset est la proportion de lignes où toutes ses colonnes
valent True. C'est beaucoup plus rapide qu'une boucle sur les transactions.
"""

from itertools import combinations

import numpy as np
import pandas as pd


def _encode(transactions):
    items = sorted({item for t in transactions for item in t})
    index = {item: i for i, item in enumerate(items)}
    matrix = np.zeros((len(transactions), len(items)), dtype=bool)
    for row, t in enumerate(transactions):
        for item in t:
            matrix[row, index[item]] = True
    return items, matrix


def _generate_candidates(prev_level, k):
    """Jointure + élagage à partir des itemsets fréquents de taille k-1."""
    prev = sorted(tuple(sorted(s)) for s in prev_level)
    prev_set = set(prev)
    candidates = []
    for i in range(len(prev)):
        for j in range(i + 1, len(prev)):
            a, b = prev[i], prev[j]
            # Les itemsets étant triés, on ne joint que ceux qui ont le même préfixe
            if a[:-1] != b[:-1]:
                break
            cand = a + (b[-1],)
            if all(sub in prev_set for sub in combinations(cand, k - 1)):
                candidates.append(cand)
    return candidates


def apriori(transactions, min_support=0.1, max_len=None):
    """Retourne un dict {frozenset(itemset): support} des itemsets fréquents.

    transactions : liste d'ensembles d'items (chaînes de caractères)
    min_support  : support minimal, entre 0 et 1
    max_len      : taille maximale des itemsets (None = pas de limite)
    """
    if not 0 < min_support <= 1:
        raise ValueError("min_support doit être dans ]0, 1]")

    items, matrix = _encode(transactions)
    n = len(transactions)
    col = {item: i for i, item in enumerate(items)}

    frequent = {}

    # Niveau 1
    supports = matrix.sum(axis=0) / n
    level = {}
    for item, s in zip(items, supports):
        if s >= min_support:
            level[(item,)] = s
    frequent.update({frozenset(k): v for k, v in level.items()})

    k = 2
    while level and (max_len is None or k <= max_len):
        candidates = _generate_candidates(level.keys(), k)
        level = {}
        for cand in candidates:
            cols = [col[i] for i in cand]
            s = matrix[:, cols].all(axis=1).sum() / n
            if s >= min_support:
                level[cand] = s
        frequent.update({frozenset(c): v for c, v in level.items()})
        k += 1

    return frequent


def association_rules(frequent, min_confidence=0.5, min_lift=0.0, consequents=None):
    """Génère les règles X -> Y à partir des itemsets fréquents.

    Pour chaque itemset fréquent Z et chaque partition (X, Y) de Z :
      confiance(X -> Y) = support(Z) / support(X)
      lift(X -> Y)      = confiance / support(Y)

    consequents : si fourni, on ne garde que les règles dont la conclusion
                  est exactement l'un de ces items (ex. le résultat scolaire).
    """
    rows = []
    for itemset, support in frequent.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for consequent in combinations(itemset, r):
                consequent = frozenset(consequent)
                if consequents is not None:
                    if len(consequent) != 1 or next(iter(consequent)) not in consequents:
                        continue
                antecedent = itemset - consequent
                conf = support / frequent[antecedent]
                if conf < min_confidence:
                    continue
                lift = conf / frequent[consequent]
                if lift < min_lift:
                    continue
                conviction = np.inf if conf == 1 else (1 - frequent[consequent]) / (1 - conf)
                rows.append({
                    "antecedent": antecedent,
                    "consequent": consequent,
                    "support": support,
                    "confidence": conf,
                    "lift": lift,
                    "conviction": conviction,
                })

    rules = pd.DataFrame(rows, columns=[
        "antecedent", "consequent", "support", "confidence", "lift", "conviction",
    ])
    if not rules.empty:
        rules = rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)
    return rules


def remove_redundant(rules):
    """Supprime une règle si une règle plus courte, avec la même conclusion,
    atteint déjà une confiance au moins égale (elle n'apporte rien de plus)."""
    if rules.empty:
        return rules
    keep = []
    for i, r in rules.iterrows():
        redundant = False
        for j, other in rules.iterrows():
            if i == j or other["consequent"] != r["consequent"]:
                continue
            if other["antecedent"] < r["antecedent"] and other["confidence"] >= r["confidence"]:
                redundant = True
                break
        keep.append(not redundant)
    return rules[keep].reset_index(drop=True)


def format_itemset(itemset):
    return " + ".join(sorted(itemset))
