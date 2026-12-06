"""EduMine : application web de fouille de données sur la réussite scolaire.

    streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from mining import clustering, regression
from mining.apriori import apriori, association_rules, format_itemset, remove_redundant
from mining.data import LABELS, load_students, summary
from mining.items import RESULT_FAIL, RESULT_ITEMS, RESULT_PASS, build_transactions, student_items

st.set_page_config(page_title="EduMine", page_icon=":material/school:", layout="wide")

COLORS = ["#2A9D8F", "#E9C46A", "#E76F51", "#3D5A80", "#9B5DE5", "#F4A261"]
FAIL_COLOR, PASS_COLOR, INK = "#E76F51", "#2A9D8F", "#14213D"

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    div[data-testid="stMetric"] {background: #F4F6FA; border-radius: 12px; padding: 14px 18px;}
    .hero h1 {margin-bottom: 0; font-size: 2.4rem;}
    .hero p {color: #5C677D; margin-top: 4px; font-size: 1.05rem;}
    .verdict {border-radius: 14px; padding: 18px 22px; color: white;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Données et modèles (mis en cache)
# ---------------------------------------------------------------------------

@st.cache_data
def get_data(subject):
    return load_students(subject)


@st.cache_resource
def get_clusters(subject, k):
    return clustering.fit_profiles(get_data(subject), k)


@st.cache_data
def get_scan(subject):
    return clustering.scan_k(get_data(subject))


@st.cache_data
def get_rules(subject, min_support, min_conf, min_lift, max_len, target_only):
    tx = build_transactions(get_data(subject))
    freq = apriori(tx, min_support, max_len=max_len)
    rules = association_rules(
        freq, min_conf, min_lift, consequents=RESULT_ITEMS if target_only else None
    )
    if target_only:
        rules = remove_redundant(rules)
    return len(freq), rules


@st.cache_resource
def get_regression(subject, scenario):
    return regression.fit(get_data(subject), scenario)


# ---------------------------------------------------------------------------
# Barre latérale
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Paramètres")
    subject = st.radio("Matière", ["Tous", "Mathématiques", "Portugais"], horizontal=True)
    st.divider()
    st.subheader("K-means")
    k = st.slider("Nombre de profils (k)", 2, 6, 4)
    st.subheader("Apriori")
    min_support = st.slider("Support minimal", 0.02, 0.30, 0.04, 0.01)
    min_conf = st.slider("Confiance minimale", 0.10, 1.00, 0.40, 0.05)
    min_lift = st.slider("Lift minimal", 1.0, 3.0, 1.2, 0.1)
    max_len = st.slider("Taille max. des itemsets", 2, 5, 4)
    st.divider()
    st.caption("Données : UCI Student Performance (Cortez & Silva, 2008), 2 lycées portugais.")

df = get_data(subject)
stats = summary(df)

st.markdown(
    '<div class="hero"><h1>EduMine</h1>'
    "<p>Comprendre et anticiper la réussite des élèves avec trois algorithmes de fouille de données.</p></div>",
    unsafe_allow_html=True,
)

tab_overview, tab_profiles, tab_rules, tab_reg, tab_sim = st.tabs(
    ["Vue d'ensemble", "Profils (K-means)", "Règles (Apriori)", "Prédiction (Régression)", "Simulateur"]
)

# ---------------------------------------------------------------------------
# 1. Vue d'ensemble
# ---------------------------------------------------------------------------

with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Élèves", stats["eleves"])
    c2.metric("Taux de réussite", f"{stats['taux_reussite']:.0%}")
    c3.metric("Moyenne finale", f"{stats['moyenne_g3']:.1f} / 20")
    c4.metric("Abandons (G3 = 0)", stats["abandons"])

    left, right = st.columns([3, 2])
    with left:
        counts = df["G3"].value_counts().sort_index().reset_index()
        counts.columns = ["G3", "eleves"]
        counts["statut"] = np.where(counts["G3"] >= 10, "Réussite", "Échec")
        fig = px.bar(counts, x="G3", y="eleves", color="statut",
                     color_discrete_map={"Réussite": PASS_COLOR, "Échec": FAIL_COLOR},
                     labels={"G3": "Note finale (/20)", "eleves": "Élèves", "statut": ""},
                     title="Distribution des notes finales")
        fig.update_layout(bargap=0.15, legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")
    with right:
        var = st.selectbox(
            "Taux de réussite selon…",
            ["studytime", "failures", "goout", "Walc", "higher", "Medu", "internet", "romantic"],
            format_func=lambda v: LABELS.get(v, v),
        )
        rate = df.groupby(var)["reussite"].agg(["mean", "size"]).reset_index()
        fig = px.bar(rate, x=var, y="mean", text=rate["mean"].map("{:.0%}".format),
                     labels={var: LABELS.get(var, var), "mean": "Taux de réussite"},
                     color_discrete_sequence=[INK])
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        st.plotly_chart(fig, width="stretch")
        st.caption("Effectifs : " + ", ".join(f"{a} → {b}" for a, b in zip(rate[var], rate["size"])))

    with st.expander("Voir les données brutes"):
        st.dataframe(df, width="stretch", height=300)

# ---------------------------------------------------------------------------
# 2. Profils
# ---------------------------------------------------------------------------

with tab_profiles:
    res = get_clusters(subject, k)
    names = {g: f"G{g + 1} · {n}" for g, n in res.names.items()}

    c1, c2, c3 = st.columns(3)
    c1.metric("Profils", k)
    c2.metric("Silhouette", f"{res.silhouette:.3f}")
    c3.metric("Accord avec la CAH (ARI)", f"{res.ari_cah:.2f}")
    st.caption(
        "Les élèves sont regroupés sur leur mode de vie et leur contexte familial, "
        "sans utiliser leurs notes. On observe ensuite la réussite de chaque groupe."
    )

    left, right = st.columns([3, 2])
    with left:
        plot = pd.DataFrame(res.coords, columns=["Axe 1", "Axe 2"])
        plot["Profil"] = [names[g] for g in res.labels]
        plot["Note finale"] = df["G3"].values
        color_map = {names[g]: COLORS[g] for g in names}
        fig = px.scatter(plot, x="Axe 1", y="Axe 2", color="Profil", hover_data=["Note finale"],
                         color_discrete_map=color_map, category_orders={"Profil": list(names.values())},
                         opacity=0.7,
                         title="Projection ACP des profils")
        fig.update_traces(marker=dict(size=7))
        fig.update_layout(legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
    with right:
        prof = res.profiles.copy()
        prof["Profil"] = [names[g] for g in prof.index]
        fig = px.bar(prof.sort_values("reussite"), x="reussite", y="Profil", orientation="h",
                     text=prof.sort_values("reussite")["reussite"].map("{:.0%}".format),
                     color="Profil", color_discrete_map=color_map,
                     title="Taux de réussite par profil")
        fig.update_xaxes(tickformat=".0%", range=[0, 1], title="")
        fig.update_yaxes(title="")
        fig.add_vline(stats["taux_reussite"], line_dash="dash", line_color=INK)
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")

    z = (res.profiles[clustering.FEATURES] - df[clustering.FEATURES].mean()) / df[clustering.FEATURES].std()
    fig = go.Figure(go.Heatmap(
        z=z.values, x=[LABELS.get(f, f) for f in clustering.FEATURES], y=list(names.values()),
        text=res.profiles[clustering.FEATURES].round(1).values, texttemplate="%{text}",
        colorscale="RdBu_r", zmin=-1.5, zmax=1.5, colorbar=dict(title="σ"),
    ))
    fig.update_layout(title="Profil moyen (couleur = écart à la moyenne)", height=330)
    st.plotly_chart(fig, width="stretch")

    with st.expander("Choix du nombre de profils (coude et silhouette)"):
        scan = get_scan(subject)
        fig = go.Figure()
        fig.add_scatter(x=scan["k"], y=scan["inertie"], name="Inertie", mode="lines+markers",
                        line=dict(color=INK))
        fig.add_scatter(x=scan["k"], y=scan["silhouette"], name="Silhouette", yaxis="y2",
                        mode="lines+markers", line=dict(color=FAIL_COLOR, dash="dash"))
        fig.update_layout(yaxis=dict(title="Inertie"),
                          yaxis2=dict(title="Silhouette", overlaying="y", side="right"),
                          xaxis=dict(title="k"), legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, width="stretch")
        st.write(
            "La silhouette reste modeste (données comportementales, peu séparées), "
            "mais k = 4 donne des groupes lisibles et des taux de réussite nettement différents."
        )

# ---------------------------------------------------------------------------
# 3. Règles d'association
# ---------------------------------------------------------------------------

with tab_rules:
    target_only = st.toggle("Uniquement les règles qui concluent sur le résultat", value=True)
    n_freq, rules = get_rules(subject, min_support, min_conf, min_lift, max_len, target_only)

    c1, c2, c3 = st.columns(3)
    c1.metric("Itemsets fréquents", n_freq)
    c2.metric("Règles retenues", len(rules))
    c3.metric("Lift maximal", f"{rules['lift'].max():.2f}" if len(rules) else "-")

    if rules.empty:
        st.info("Aucune règle avec ces seuils. Baissez le support ou la confiance.")
    else:
        show = rules.copy()
        show["Si"] = show["antecedent"].apply(format_itemset)
        show["Alors"] = show["consequent"].apply(format_itemset)
        is_fail = show["Alors"] == RESULT_FAIL

        st.dataframe(
            show[["Si", "Alors", "support", "confidence", "lift"]],
            column_config={
                "Si": st.column_config.TextColumn("Si l'élève a…", width="large"),
                "Alors": st.column_config.TextColumn("Alors", width="medium"),
                "support": st.column_config.NumberColumn(format="%.3f", width="small"),
                "confidence": st.column_config.ProgressColumn("confiance", min_value=0, max_value=1,
                                                              format="%.2f", width="small"),
                "lift": st.column_config.NumberColumn(format="%.2f", width="small"),
            },
            width="stretch", hide_index=True, height=min(420, 38 + 35 * len(show)),
        )
        show["type"] = np.where(is_fail, "→ Échec", np.where(show["Alors"] == RESULT_PASS, "→ Réussite", "autre"))
        fig = px.scatter(show, x="support", y="confidence", size="lift", color="type",
                         hover_data={"Si": True, "Alors": True, "lift": ":.2f"},
                         color_discrete_map={"→ Échec": FAIL_COLOR, "→ Réussite": PASS_COLOR, "autre": INK},
                         title="Support / confiance (taille = lift)")
        fig.update_layout(height=360)
        st.plotly_chart(fig, width="stretch")
        st.download_button("Télécharger les règles (CSV)",
                           show[["Si", "Alors", "support", "confidence", "lift"]].to_csv(index=False).encode("utf-8"),
                           "regles.csv", "text/csv")

    st.caption(
        "Support = part des élèves concernés · Confiance = P(conclusion | conditions) · "
        "Lift > 1 = les conditions augmentent réellement la probabilité de la conclusion."
    )

# ---------------------------------------------------------------------------
# 4. Régression
# ---------------------------------------------------------------------------

with tab_reg:
    st.write("Deux moments de l'année sont comparés : à la rentrée (profil seul) et au 2e trimestre (avec G1 et G2).")
    cols = st.columns(2)
    for col, scenario in zip(cols, regression.SCENARIOS):
        m = get_regression(subject, scenario)
        with col:
            st.subheader(scenario.capitalize())
            a, b, c = st.columns(3)
            a.metric("R² (test)", f"{m.r2:.2f}")
            b.metric("MAE", f"{m.mae:.2f} pt")
            c.metric("R² (CV 5 plis)", f"{m.cv_r2:.2f}")
            fig = px.scatter(x=m.y_test, y=m.y_pred, opacity=0.6,
                             labels={"x": "Note réelle", "y": "Note prédite"},
                             color_discrete_sequence=["#3D5A80"])
            fig.add_shape(type="line", x0=0, y0=0, x1=20, y1=20, line=dict(color=FAIL_COLOR))
            fig.update_layout(height=340, margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")
            coef = m.coefficients.head(8)[::-1]
            fig = px.bar(x=coef.values, y=[LABELS.get(i, i) for i in coef.index], orientation="h",
                         labels={"x": "Effet (points / écart-type)", "y": ""},
                         color=coef.values > 0, color_discrete_map={True: PASS_COLOR, False: FAIL_COLOR})
            fig.update_layout(showlegend=False, height=320, margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# 5. Simulateur
# ---------------------------------------------------------------------------

with tab_sim:
    st.write("Renseignez le profil d'un élève : l'application le place dans un profil, "
             "estime sa note finale et liste les règles qui le concernent.")

    with st.form("simulateur"):
        c1, c2, c3 = st.columns(3)
        with c1:
            sim_subject = st.selectbox("Matière", ["Mathématiques", "Portugais"])
            sex = st.radio("Sexe", ["F", "M"], horizontal=True)
            age = st.slider("Âge", 15, 22, 17)
            address = st.radio("Habite", ["U", "R"], format_func=lambda v: "En ville" if v == "U" else "À la campagne",
                               horizontal=True)
            Medu = st.select_slider("Études de la mère", [0, 1, 2, 3, 4], 2,
                                    format_func=lambda v: ["aucune", "primaire", "collège", "lycée", "supérieur"][v])
            Fedu = st.select_slider("Études du père", [0, 1, 2, 3, 4], 2,
                                    format_func=lambda v: ["aucune", "primaire", "collège", "lycée", "supérieur"][v])
            traveltime = st.select_slider("Trajet", [1, 2, 3, 4], 1,
                                          format_func=lambda v: ["< 15 min", "15-30 min", "30-60 min", "> 1 h"][v - 1])
        with c2:
            studytime = st.select_slider("Étude par semaine", [1, 2, 3, 4], 2,
                                         format_func=lambda v: ["< 2 h", "2-5 h", "5-10 h", "> 10 h"][v - 1])
            failures = st.slider("Échecs passés", 0, 3, 0)
            absences = st.slider("Absences", 0, 40, 4)
            goout = st.slider("Sorties entre amis (1-5)", 1, 5, 3)
            freetime = st.slider("Temps libre (1-5)", 1, 5, 3)
            Dalc = st.slider("Alcool en semaine (1-5)", 1, 5, 1)
            Walc = st.slider("Alcool le week-end (1-5)", 1, 5, 2)
        with c3:
            famrel = st.slider("Relations familiales (1-5)", 1, 5, 4)
            health = st.slider("Santé (1-5)", 1, 5, 4)
            higher = st.checkbox("Veut faire des études supérieures", True)
            internet = st.checkbox("Internet à la maison", True)
            famsup = st.checkbox("Soutien familial", True)
            schoolsup = st.checkbox("Soutien scolaire")
            paid = st.checkbox("Cours particuliers")
            romantic = st.checkbox("En couple")
            know_grades = st.checkbox("Je connais les notes G1 et G2")
            G1 = st.slider("G1", 0, 20, 11)
            G2 = st.slider("G2", 0, 20, 11)
        submitted = st.form_submit_button("Analyser ce profil", type="primary", width="stretch")

    if submitted:
        student = dict(
            matiere=sim_subject, sex=sex, age=age, address=address, Medu=Medu, Fedu=Fedu,
            traveltime=traveltime, studytime=studytime, failures=failures, absences=absences,
            goout=goout, freetime=freetime, Dalc=Dalc, Walc=Walc, famrel=famrel, health=health,
            higher=int(higher), internet=int(internet), famsup=int(famsup), schoolsup=int(schoolsup),
            paid=int(paid), romantic=int(romantic), G1=G1, G2=G2,
        )

        scenario = "2e trimestre" if know_grades else "rentrée"
        model = get_regression("Tous", scenario)
        grade = regression.predict(model, student)

        res = get_clusters("Tous", k)
        group = clustering.assign(res, student)
        group_rate = res.profiles.loc[group, "reussite"]

        _, all_rules = get_rules("Tous", min_support, min_conf, min_lift, max_len, True)
        items = student_items(pd.Series(student))
        matching = all_rules[all_rules["antecedent"].apply(lambda a: a <= items)]
        fail_rules = matching[matching["consequent"].apply(lambda c: RESULT_FAIL in c)]

        risk = grade < 10 or (not fail_rules.empty and fail_rules["confidence"].max() >= 0.5)
        color = FAIL_COLOR if risk else PASS_COLOR
        verdict = "Élève à surveiller" if risk else "Trajectoire favorable"

        c1, c2, c3 = st.columns([2, 2, 3])
        with c1:
            st.markdown(
                f'<div class="verdict" style="background:{color}"><small>Verdict</small>'
                f"<h3 style='color:white;margin:0'>{verdict}</h3></div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.metric(f"Note finale estimée ({scenario})", f"{grade:.1f} / 20")
            st.caption(f"Erreur moyenne du modèle : ± {model.mae:.1f} pt")
        with c3:
            st.metric("Profil le plus proche", f"G{group + 1}")
            st.caption(f"{res.names[group]} · {group_rate:.0%} de réussite dans ce groupe")

        st.subheader("Règles qui s'appliquent à cet élève")
        if matching.empty:
            st.write("Aucune règle forte ne correspond à ce profil avec les seuils actuels.")
        else:
            for r in matching.head(6).itertuples():
                tone = FAIL_COLOR if RESULT_FAIL in r.consequent else PASS_COLOR
                st.markdown(
                    f"<span style='color:{tone};font-weight:600'>{format_itemset(r.consequent)}</span> "
                    f"&nbsp;si&nbsp; {format_itemset(r.antecedent)} "
                    f"<span style='color:#8D99AE'>(confiance {r.confidence:.0%}, lift {r.lift:.1f})</span>",
                    unsafe_allow_html=True,
                )
