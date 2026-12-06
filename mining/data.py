"""Chargement et préparation du jeu de données "Student Performance" (UCI)."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FILES = {
    "Mathématiques": "student-mat.csv",
    "Portugais": "student-por.csv",
}

# Seuil de réussite du système portugais (notes sur 20)
PASS_MARK = 10

# Libellés lisibles des variables utilisées dans l'application
LABELS = {
    "age": "Âge",
    "Medu": "Niveau d'études de la mère",
    "Fedu": "Niveau d'études du père",
    "traveltime": "Temps de trajet",
    "studytime": "Temps d'étude hebdo",
    "failures": "Échecs passés",
    "famrel": "Relations familiales",
    "freetime": "Temps libre",
    "goout": "Sorties entre amis",
    "Dalc": "Alcool (semaine)",
    "Walc": "Alcool (week-end)",
    "health": "État de santé",
    "absences": "Absences",
    "G1": "Note 1er trimestre",
    "G2": "Note 2e trimestre",
    "G3": "Note finale",
    "higher": "Vise le supérieur",
    "internet": "Internet à la maison",
    "schoolsup": "Soutien scolaire",
    "famsup": "Soutien familial",
    "paid": "Cours particuliers",
    "romantic": "En couple",
    "activities": "Activités extra-scolaires",
    "address_U": "Habite en ville",
    "sex_M": "Garçon",
    "matiere_Math": "Matière = maths",
}

BINARY_COLS = [
    "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
]


def load_students(subject: str = "Tous") -> pd.DataFrame:
    """Retourne le jeu de données pour une matière, ou les deux réunies.

    Une colonne `matiere` est ajoutée ainsi que `reussite` (1 si G3 >= 10).
    """
    frames = []
    for name, filename in FILES.items():
        if subject not in ("Tous", name):
            continue
        df = pd.read_csv(DATA_DIR / filename, sep=";")
        df["matiere"] = name
        frames.append(df)

    if not frames:
        raise ValueError(f"Matière inconnue : {subject}")

    df = pd.concat(frames, ignore_index=True)

    # Certaines notes sont lues comme du texte ("5") dans le CSV d'origine
    for col in ("G1", "G2", "G3"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["G1", "G2", "G3"]).reset_index(drop=True)

    for col in BINARY_COLS:
        df[col] = (df[col] == "yes").astype(int)

    df["reussite"] = (df["G3"] >= PASS_MARK).astype(int)
    return df


def summary(df: pd.DataFrame) -> dict:
    """Quelques indicateurs globaux pour le tableau de bord."""
    return {
        "eleves": len(df),
        "taux_reussite": df["reussite"].mean(),
        "moyenne_g3": df["G3"].mean(),
        "abandons": int((df["G3"] == 0).sum()),
    }
