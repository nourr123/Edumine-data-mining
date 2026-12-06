"""Prédiction de la note finale G3 par régression linéaire multiple.

Deux scénarios sont comparés :
  - "rentrée"     : on ne connaît que le profil de l'élève (pas de notes) ;
  - "2e trimestre": on connaît en plus les notes G1 et G2.
La comparaison montre à quel moment une prédiction devient fiable.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

SEED = 42

PROFILE_FEATURES = [
    "studytime", "failures", "absences", "goout", "Dalc", "Walc",
    "freetime", "famrel", "health", "Medu", "Fedu", "higher",
    "internet", "schoolsup", "famsup", "paid", "romantic",
    "address_U", "sex_M", "age", "matiere_Math",
]

SCENARIOS = {
    "rentrée": PROFILE_FEATURES,
    "2e trimestre": PROFILE_FEATURES + ["G1", "G2"],
}


@dataclass
class RegressionResult:
    name: str
    features: list
    model: LinearRegression
    r2: float
    mae: float
    rmse: float
    cv_r2: float
    y_test: np.ndarray
    y_pred: np.ndarray
    coefficients: pd.Series   # coefficients standardisés (comparables entre eux)


def design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df.copy()
    X["address_U"] = (X["address"] == "U").astype(int)
    X["sex_M"] = (X["sex"] == "M").astype(int)
    X["matiere_Math"] = (X["matiere"] == "Mathématiques").astype(int)
    return X


def fit(df: pd.DataFrame, scenario: str) -> RegressionResult:
    features = SCENARIOS[scenario]
    X = design_matrix(df)[features].astype(float)
    y = df["G3"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )
    model = LinearRegression().fit(X_train, y_train)
    y_pred = np.clip(model.predict(X_test), 0, 20)

    cv = cross_val_score(
        LinearRegression(), X, y, cv=KFold(5, shuffle=True, random_state=SEED), scoring="r2"
    )

    # Coefficient standardisé = effet d'un écart-type de la variable sur G3
    std_coef = pd.Series(model.coef_ * X_train.std().values, index=features)

    return RegressionResult(
        name=scenario,
        features=features,
        model=model,
        r2=r2_score(y_test, y_pred),
        mae=mean_absolute_error(y_test, y_pred),
        rmse=float(np.sqrt(mean_squared_error(y_test, y_pred))),
        cv_r2=float(cv.mean()),
        y_test=y_test.values,
        y_pred=y_pred,
        coefficients=std_coef.sort_values(key=np.abs, ascending=False),
    )


def predict(result: RegressionResult, student: dict) -> float:
    X = design_matrix(pd.DataFrame([student]))[result.features].astype(float)
    return float(np.clip(result.model.predict(X)[0], 0, 20))
