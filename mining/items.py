"""Transformation de chaque élève en "panier" d'items pour Apriori.

Les variables numériques sont discrétisées en classes faciles à lire.
Le résultat final (Réussite / Échec) est ajouté comme un item : les règles
qui le prédisent sont celles qui nous intéressent le plus.
"""

import pandas as pd

RESULT_FAIL = "Résultat = Échec"
RESULT_PASS = "Résultat = Réussite"
RESULT_ITEMS = (RESULT_FAIL, RESULT_PASS)


def _bucket(value, bounds, labels):
    for bound, label in zip(bounds, labels):
        if value <= bound:
            return label
    return labels[-1]


def student_items(row) -> set:
    """Items décrivant un élève (sans son résultat)."""
    items = set()

    items.add("Étude = " + _bucket(row["studytime"], [1, 2], ["< 2h", "2 à 5h", "> 5h"]))
    items.add("Échecs passés = " + ("aucun" if row["failures"] == 0 else "au moins 1"))
    items.add("Absences = " + _bucket(row["absences"], [3, 10], ["rares", "modérées", "nombreuses"]))
    items.add("Sorties = " + _bucket(row["goout"], [2, 3], ["rares", "modérées", "fréquentes"]))
    items.add("Alcool week-end = " + _bucket(row["Walc"], [2, 3], ["faible", "modéré", "élevé"]))
    items.add("Temps libre = " + _bucket(row["freetime"], [2, 3], ["peu", "moyen", "beaucoup"]))
    items.add("Mère = " + _bucket(row["Medu"], [1, 3], ["primaire ou moins", "secondaire", "supérieur"]))

    items.add("Vise le supérieur = " + ("oui" if row["higher"] else "non"))
    items.add("Internet = " + ("oui" if row["internet"] else "non"))
    items.add("Soutien familial = " + ("oui" if row["famsup"] else "non"))
    if row["schoolsup"]:
        items.add("Soutien scolaire = oui")
    if row["paid"]:
        items.add("Cours particuliers = oui")
    if row["romantic"]:
        items.add("En couple = oui")
    if row["famrel"] <= 2:
        items.add("Relations familiales = tendues")
    if row["traveltime"] >= 3:
        items.add("Trajet = long")
    items.add("Lieu = " + ("ville" if row["address"] == "U" else "campagne"))

    return items


def build_transactions(df: pd.DataFrame, with_result: bool = True) -> list:
    transactions = []
    for _, row in df.iterrows():
        items = student_items(row)
        if with_result:
            items.add(RESULT_PASS if row["reussite"] else RESULT_FAIL)
        transactions.append(items)
    return transactions
