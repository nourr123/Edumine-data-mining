"""Lance toute l'expérimentation et enregistre figures + résultats.

    python scripts/run_analysis.py

Sorties :
    reports/figures/*.png   graphiques utilisés dans le README et la présentation
    reports/results.json    chiffres clés
    reports/rules.csv       règles d'association retenues
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mining import clustering, regression  # noqa: E402
from mining.apriori import apriori, association_rules, format_itemset, remove_redundant  # noqa: E402
from mining.data import load_students, summary  # noqa: E402
from mining.items import RESULT_FAIL, RESULT_ITEMS, build_transactions  # noqa: E402

OUT = ROOT / "reports"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

INK = "#14213D"
GREY = "#8D99AE"
CLUSTER_COLORS = ["#2A9D8F", "#E9C46A", "#E76F51", "#3D5A80", "#9B5DE5", "#F4A261"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GREY,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "figure.dpi": 150,
})

MIN_SUPPORT = 0.04
MIN_CONFIDENCE = 0.4
MIN_LIFT = 1.2
K = 4


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", transparent=False, facecolor="white")
    plt.close(fig)


def main():
    df = load_students()
    stats = summary(df)
    results = {"dataset": {k: float(v) for k, v in stats.items()}}
    results["dataset"]["reussite_par_matiere"] = df.groupby("matiere")["reussite"].mean().round(3).to_dict()
    print(f"{stats['eleves']} élèves, taux de réussite {stats['taux_reussite']:.1%}")

    # --- Exploration -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 3.6))
    counts = df["G3"].value_counts().sort_index()
    colors = ["#E76F51" if g < 10 else "#2A9D8F" for g in counts.index]
    ax.bar(counts.index, counts.values, color=colors, width=0.8)
    ax.axvline(9.5, color=INK, ls="--", lw=1)
    ax.text(9.7, counts.max() * 0.95, "seuil de réussite", color=INK, fontsize=9)
    ax.annotate("abandons (G3 = 0)", xy=(0, counts.get(0, 0)), xytext=(1.5, counts.max() * 0.55),
                arrowprops=dict(arrowstyle="->", color=INK), fontsize=9, color=INK)
    ax.set_xlabel("Note finale G3 (/20)")
    ax.set_ylabel("Nombre d'élèves")
    ax.set_title("Distribution des notes finales")
    save(fig, "distribution_g3.png")

    # --- Clustering ------------------------------------------------------
    scan = clustering.scan_k(df)
    fig, ax1 = plt.subplots(figsize=(7, 3.6))
    ax1.plot(scan["k"], scan["inertie"], "o-", color=INK, label="Inertie")
    ax1.set_xlabel("Nombre de groupes k")
    ax1.set_ylabel("Inertie intra-classe")
    ax2 = ax1.twinx()
    ax2.plot(scan["k"], scan["silhouette"], "s--", color="#E76F51", label="Silhouette")
    ax2.set_ylabel("Silhouette", color="#E76F51")
    ax2.spines["right"].set_visible(True)
    ax1.axvline(K, color=GREY, ls=":", lw=1)
    ax1.set_title("Choix de k : méthode du coude et silhouette")
    save(fig, "choix_k.png")

    res = clustering.fit_profiles(df, K)
    prof = res.profiles
    print(f"K-means k={K} : silhouette {res.silhouette:.3f}, ARI avec CAH {res.ari_cah:.3f}")

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for g in range(K):
        mask = res.labels == g
        ax.scatter(res.coords[mask, 0], res.coords[mask, 1], s=14, alpha=0.65,
                   color=CLUSTER_COLORS[g], label=f"G{g + 1} · {res.names[g]}")
    centers = res.pca.transform(res.model.cluster_centers_)
    ax.scatter(centers[:, 0], centers[:, 1], marker="X", s=180, color=INK, edgecolor="white")
    var = res.pca.explained_variance_ratio_
    ax.set_xlabel(f"Axe 1 ({var[0]:.0%} de la variance)")
    ax.set_ylabel(f"Axe 2 ({var[1]:.0%})")
    ax.set_title("Profils d'élèves projetés sur les 2 premiers axes de l'ACP")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save(fig, "clusters_acp.png")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    order = prof["reussite"].sort_values().index
    bars = ax.barh([f"G{g + 1} · {res.names[g]}" for g in order], prof.loc[order, "reussite"] * 100,
                   color=[CLUSTER_COLORS[g] for g in order])
    ax.bar_label(bars, fmt="%.0f %%", padding=4, color=INK)
    ax.axvline(stats["taux_reussite"] * 100, color=INK, ls="--", lw=1)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Taux de réussite (%)")
    ax.set_title("Taux de réussite par profil")
    save(fig, "reussite_par_profil.png")

    z = (prof[clustering.FEATURES] - df[clustering.FEATURES].mean()) / df[clustering.FEATURES].std()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    im = ax.imshow(z.values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_yticks(range(K), [f"G{g + 1}" for g in range(K)])
    short = ["Étude", "Échecs", "Absences", "Sorties", "Alcool sem.", "Alcool WE",
             "Temps libre", "Famille", "Éduc. mère", "Éduc. père", "Vise sup.", "Internet"]
    ax.set_xticks(range(len(clustering.FEATURES)), short, rotation=40, ha="right")
    for i in range(K):
        for j in range(len(clustering.FEATURES)):
            ax.text(j, i, f"{prof.iloc[i, j]:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(z.values[i, j]) > 0.9 else INK)
    fig.colorbar(im, ax=ax, label="écart à la moyenne (σ)")
    ax.set_title("Profil moyen de chaque groupe")
    save(fig, "profils_heatmap.png")

    results["clustering"] = {
        "k": K,
        "silhouette": round(res.silhouette, 3),
        "ari_cah": round(res.ari_cah, 3),
        "scan": scan.round(3).to_dict(orient="list"),
        "groupes": [
            {
                "id": int(g) + 1,
                "nom": res.names[g],
                "effectif": int(prof.loc[g, "effectif"]),
                "reussite": round(float(prof.loc[g, "reussite"]), 3),
                "moyenne_g3": round(float(prof.loc[g, "G3"]), 2),
            }
            for g in range(K)
        ],
    }

    # --- Règles d'association -------------------------------------------
    transactions = build_transactions(df)
    freq = apriori(transactions, MIN_SUPPORT, max_len=4)
    rules = association_rules(freq, MIN_CONFIDENCE, MIN_LIFT, consequents=RESULT_ITEMS)
    rules = remove_redundant(rules)
    print(f"Apriori : {len(freq)} itemsets fréquents, {len(rules)} règles retenues")

    export = rules.copy()
    export["antecedent"] = export["antecedent"].apply(format_itemset)
    export["consequent"] = export["consequent"].apply(format_itemset)
    export.round(3).to_csv(OUT / "rules.csv", index=False, encoding="utf-8")

    fail = rules[rules["consequent"].apply(lambda c: RESULT_FAIL in c)].head(8)
    fig, ax = plt.subplots(figsize=(9, 0.85 * len(fail) + 1.2))
    labels = [format_itemset(a).replace(" + ", "\n+ ") if len(a) > 1 else format_itemset(a)
              for a in fail["antecedent"]]
    bars = ax.barh(range(len(fail))[::-1], fail["confidence"] * 100, color="#E76F51")
    ax.set_yticks(range(len(fail))[::-1], labels, fontsize=8)
    ax.bar_label(bars, labels=[f"{c:.0%} · lift {l:.1f}" for c, l in zip(fail["confidence"], fail["lift"])],
                 padding=4, fontsize=8, color=INK)
    ax.axvline((1 - stats["taux_reussite"]) * 100, color=INK, ls="--", lw=1)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probabilité d'échec si les conditions sont réunies (%)")
    ax.set_title("Règles menant à l'échec")
    save(fig, "regles_echec.png")

    all_rules = association_rules(freq, 0.0, 0.0, consequents=RESULT_ITEMS)
    fig, ax = plt.subplots(figsize=(7, 4))
    is_fail = all_rules["consequent"].apply(lambda c: RESULT_FAIL in c)
    for mask, color, name in ((~is_fail, "#2A9D8F", "→ Réussite"), (is_fail, "#E76F51", "→ Échec")):
        sub = all_rules[mask]
        ax.scatter(sub["support"], sub["confidence"], s=sub["lift"] * 12, alpha=0.45, color=color, label=name)
    ax.set_xlabel("Support")
    ax.set_ylabel("Confiance")
    ax.set_title(f"{len(all_rules)} règles candidates (taille = lift)")
    ax.legend(frameon=False)
    save(fig, "regles_nuage.png")

    results["apriori"] = {
        "min_support": MIN_SUPPORT,
        "min_confidence": MIN_CONFIDENCE,
        "min_lift": MIN_LIFT,
        "itemsets": len(freq),
        "regles": len(rules),
        "regles_candidates": len(all_rules),
        "top_echec": [
            {
                "si": sorted(r.antecedent),
                "support": round(r.support, 3),
                "confiance": round(r.confidence, 3),
                "lift": round(r.lift, 2),
            }
            for r in fail.itertuples()
        ],
    }

    # --- Régression ------------------------------------------------------
    results["regression"] = {}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, scenario in zip(axes, regression.SCENARIOS):
        m = regression.fit(df, scenario)
        print(f"Régression '{scenario}' : R² {m.r2:.3f}, MAE {m.mae:.2f}, CV R² {m.cv_r2:.3f}")
        jitter = np.random.default_rng(0).normal(0, 0.15, len(m.y_test))
        ax.scatter(m.y_test + jitter, m.y_pred, s=14, alpha=0.6, color="#3D5A80")
        ax.plot([0, 20], [0, 20], color="#E76F51", lw=1)
        ax.set_xlim(-1, 21)
        ax.set_ylim(-1, 21)
        ax.set_xlabel("Note réelle")
        ax.set_title(scenario.capitalize())
        results["regression"][scenario] = {
            "r2": round(m.r2, 3), "mae": round(m.mae, 2), "rmse": round(m.rmse, 2),
            "cv_r2": round(m.cv_r2, 3),
            "coefficients": m.coefficients.head(8).round(3).to_dict(),
        }
    axes[0].set_ylabel("Note prédite")
    save(fig, "regression_pred_reel.png")

    m = regression.fit(df, "rentrée")
    coef = m.coefficients.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(coef.index, coef.values, color=["#2A9D8F" if v > 0 else "#E76F51" for v in coef.values])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Effet sur la note finale (points pour +1 écart-type)")
    ax.set_title("Ce qui pèse sur la note, sans connaître les notes")
    save(fig, "regression_coefficients.png")

    with open(OUT / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Résultats écrits dans {OUT}")


if __name__ == "__main__":
    main()
