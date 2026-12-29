# -*- coding: utf-8 -*-
"""
Credit Risk Prediction — application Streamlit
Lancer avec : py -m streamlit run app.py
Placez base_finance_supervisee.csv dans le même dossier que ce fichier.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")

# -------------------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Risk Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

RANDOM_STATE = 42
DATA_PATH = Path(__file__).parent / "base_finance_supervisee.csv"

# -------------------------------------------------------------------
# STYLE
# -------------------------------------------------------------------
st.markdown("""
<style>
    .main {background-color: #f6f8fc;}
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
    [data-testid="stSidebar"] {background: #101b35;}
    [data-testid="stSidebar"] * {color: #f3f6ff;}
    .hero {
        padding: 1.35rem 1.6rem; border-radius: 16px;
        background: linear-gradient(115deg, #101b35 0%, #203e70 100%);
        color: white; margin-bottom: 1rem;
    }
    .hero h1 {color: white; margin: 0 0 .25rem 0;}
    .hero p {color: #d9e5ff; margin: 0;}
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e7ebf3;
        padding: 14px 16px; border-radius: 12px;
    }
    .small-note {color: #667085; font-size: .88rem;}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------------
# DATA + MODELS
# -------------------------------------------------------------------
@st.cache_data
def load_data(path_string, modified_time):
    data = pd.read_csv(path_string)
    if "id" in data.columns:
        data = data.drop(columns=["id"])
    return data

@st.cache_resource
def train_models(data):
    if "defaut" not in data.columns:
        raise ValueError("La colonne cible 'defaut' est absente du dataset.")
    X = data.drop(columns="defaut")
    y = data["defaut"].astype(int)

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "Régression logistique": Pipeline([
            ("prep", preprocessor),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
        "KNN": Pipeline([
            ("prep", preprocessor),
            ("model", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "Decision Tree": Pipeline([
            ("prep", preprocessor),
            ("model", DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("prep", preprocessor),
            ("model", RandomForestClassifier(
                n_estimators=100,
                max_depth=5,
                min_samples_split=20,
                min_samples_leaf=10,
                max_features="sqrt",
                bootstrap=True,
                oob_score=True,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
    }

    train_metrics, test_metrics = {}, {}
    predictions_test = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred_train = model.predict(X_train)
        pred_test = model.predict(X_test)
        train_metrics[name] = {
            "Accuracy": accuracy_score(y_train, pred_train),
            "Precision": precision_score(y_train, pred_train, zero_division=0),
            "Recall": recall_score(y_train, pred_train, zero_division=0),
            "F1-score": f1_score(y_train, pred_train, zero_division=0),
        }
        test_metrics[name] = {
            "Accuracy": accuracy_score(y_test, pred_test),
            "Precision": precision_score(y_test, pred_test, zero_division=0),
            "Recall": recall_score(y_test, pred_test, zero_division=0),
            "F1-score": f1_score(y_test, pred_test, zero_division=0),
        }
        predictions_test[name] = pred_test

    train_df = pd.DataFrame(train_metrics).T
    test_df = pd.DataFrame(test_metrics).T

    rf_model = models["Random Forest"]
    rf = rf_model.named_steps["model"]
    feature_names = rf_model.named_steps["prep"].get_feature_names_out()
    importance = pd.DataFrame({
        "Variable": feature_names,
        "Importance": rf.feature_importances_,
    }).sort_values("Importance", ascending=False)

    clients = X_test.copy().reset_index(drop=True)
    clients.insert(0, "Client_ID", np.arange(1, len(clients) + 1))
    clients["Actual_Default"] = y_test.reset_index(drop=True)
    clients["Predicted_Default"] = predictions_test["Random Forest"]
    clients["Probability_Default"] = rf_model.predict_proba(X_test)[:, 1]
    clients["Risk_Level"] = pd.cut(
        clients["Probability_Default"],
        bins=[-np.inf, 0.30, 0.70, np.inf],
        labels=["Low Risk", "Medium Risk", "High Risk"],
        right=False,
    )

    return {
        "X": X, "y": y, "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test, "models": models,
        "train_metrics": train_df, "test_metrics": test_df,
        "predictions_test": predictions_test, "importance": importance,
        "clients": clients, "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
    }

# -------------------------------------------------------------------
# LOAD
# -------------------------------------------------------------------
st.sidebar.markdown("## 🏦 CREDIT RISK")
st.sidebar.caption("Banking analytics & machine learning")
st.sidebar.divider()

if not DATA_PATH.exists():
    st.error(
        f"Dataset introuvable : {DATA_PATH.name}. "
        "Placez base_finance_supervisee.csv dans le même dossier que app.py."
    )
    st.stop()

try:
    df = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
    results = train_models(df)
except Exception as exc:
    st.exception(exc)
    st.stop()

pages = [
    "Overview",
    "Data Analysis",
    "Model Comparison",
    "Random Forest Evaluation",
    "Risk Segmentation",
    "New Client Prediction",
]
page = st.sidebar.radio("NAVIGATION", pages)
st.sidebar.divider()
st.sidebar.caption("Projet universitaire — Prédiction du risque de crédit")
st.sidebar.caption(f"Dataset : {len(df):,} observations".replace(",", " "))

# -------------------------------------------------------------------
# HELPERS
# -------------------------------------------------------------------
def pct(value):
    return f"{value * 100:.2f}%"

def page_header(title, subtitle):
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )

def risk_label(prob):
    if prob < 0.30:
        return "Low Risk"
    if prob < 0.70:
        return "Medium Risk"
    return "High Risk"

# -------------------------------------------------------------------
# PAGE 1 — OVERVIEW
# -------------------------------------------------------------------
if page == "Overview":
    page_header("Credit Risk Analytics", "Prédiction du défaut de paiement par Machine Learning")
    n = len(df)
    default_rate = results["y"].mean()
    rf_acc = results["test_metrics"].loc["Random Forest", "Accuracy"]
    rf_recall = results["test_metrics"].loc["Random Forest", "Recall"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clients analysés", f"{n:,}".replace(",", " "))
    c2.metric("Taux de défaut", pct(default_rate))
    c3.metric("Modèles entraînés", "4")
    c4.metric("RF Accuracy (test)", pct(rf_acc))

    st.subheader("Vue générale du portefeuille")
    left, right = st.columns(2)
    with left:
        st.markdown("**Répartition de la variable cible**")
        target_counts = results["y"].value_counts().sort_index()
        target_df = pd.DataFrame({
            "Statut": ["Pas de défaut", "Défaut"],
            "Nombre de clients": [int(target_counts.get(0, 0)), int(target_counts.get(1, 0))],
        }).set_index("Statut")
        st.bar_chart(target_df)
    with right:
        st.markdown("**Indicateurs Random Forest**")
        st.metric("Recall défaut (test)", pct(rf_recall))
        st.metric("Score OOB", pct(results["models"]["Random Forest"].named_steps["model"].oob_score_))
        st.caption("Le score OOB est une estimation interne fondée sur les observations non utilisées par chaque arbre.")

    st.info(
        "Objectif : aider à identifier les profils présentant un risque de défaut. "
        "Le modèle constitue une aide à l'analyse et ne remplace pas la décision humaine."
    )

# -------------------------------------------------------------------
# PAGE 2 — DATA ANALYSIS
# -------------------------------------------------------------------
elif page == "Data Analysis":
    page_header("Data Analysis", "Exploration du dataset et préparation des données")
    c1, c2, c3 = st.columns(3)
    c1.metric("Lignes", f"{df.shape[0]:,}".replace(",", " "))
    c2.metric("Colonnes", df.shape[1])
    c3.metric("Valeurs manquantes", int(df.isna().sum().sum()))

    st.subheader("Aperçu des données")
    st.dataframe(df.head(20), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.markdown("**Types des variables**")
        types_df = pd.DataFrame({
            "Variable": df.columns,
            "Type": [str(t) for t in df.dtypes],
            "Valeurs manquantes": df.isna().sum().values,
        })
        st.dataframe(types_df, hide_index=True, use_container_width=True)
    with right:
        st.markdown("**Valeurs manquantes par variable**")
        missing = df.isna().sum().sort_values(ascending=False)
        st.bar_chart(missing[missing > 0])

    st.subheader("Statistiques descriptives")
    st.dataframe(df.describe(include="all").T, use_container_width=True)

    st.subheader("Prétraitement appliqué")
    st.markdown("""
    - **Variables numériques :** remplacement des valeurs manquantes par la moyenne, puis standardisation avec `StandardScaler`.
    - **Variables catégorielles :** remplacement par la modalité la plus fréquente, puis encodage avec `OneHotEncoder`.
    - **Organisation :** `ColumnTransformer` et `Pipeline` appliquent les transformations au sein de chaque modèle.
    - **Séparation :** 75 % entraînement et 25 % test, avec stratification de la cible.
    """)

# -------------------------------------------------------------------
# PAGE 3 — MODEL COMPARISON
# -------------------------------------------------------------------
elif page == "Model Comparison":
    page_header("Model Comparison", "Comparaison des quatre algorithmes sur le jeu de test")
    test_df = results["test_metrics"].copy()
    st.subheader("Résultats sur le jeu de test")
    display_df = test_df.applymap(lambda x: f"{x:.2%}")
    st.dataframe(display_df, use_container_width=True)

    st.markdown("**Comparaison graphique des métriques**")
    st.bar_chart(test_df)
    best_recall = test_df["Recall"].idxmax()
    best_f1 = test_df["F1-score"].idxmax()
    best_precision = test_df["Precision"].idxmax()
    a, b, c = st.columns(3)
    a.metric("Meilleur Recall", best_recall, pct(test_df.loc[best_recall, "Recall"]))
    b.metric("Meilleur F1-score", best_f1, pct(test_df.loc[best_f1, "F1-score"]))
    c.metric("Meilleure Precision", best_precision, pct(test_df.loc[best_precision, "Precision"]))
    st.caption("Le Recall de la classe défaut est particulièrement important : un faux négatif correspond à un client défaillant non détecté.")

# -------------------------------------------------------------------
# PAGE 4 — RANDOM FOREST EVALUATION
# -------------------------------------------------------------------
elif page == "Random Forest Evaluation":
    page_header("Random Forest Evaluation", "Généralisation, matrice de confusion et importance des variables")
    train_df = results["train_metrics"].loc["Random Forest"]
    test_df = results["test_metrics"].loc["Random Forest"]
    rf = results["models"]["Random Forest"].named_steps["model"]

    st.subheader("Train vs Test")
    comparison = pd.DataFrame({"Train": train_df, "Test": test_df})
    st.dataframe(comparison.applymap(lambda x: f"{x:.2%}"), use_container_width=True)
    x1, x2, x3 = st.columns(3)
    x1.metric("Bootstrap", "Activé" if rf.bootstrap else "Désactivé")
    x2.metric("Nombre d'arbres", len(rf.estimators_))
    x3.metric("Score OOB", pct(rf.oob_score_))

    st.subheader("Matrice de confusion — Test")
    y_true = results["y_test"]
    y_pred = results["predictions_test"]["Random Forest"]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Pas de défaut", "Défaut"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("Random Forest — jeu de test")
    st.pyplot(fig, clear_figure=True)
    tn, fp, fn, tp = cm.ravel()
    a, b, c, d = st.columns(4)
    a.metric("Vrais négatifs", int(tn))
    b.metric("Faux positifs", int(fp))
    c.metric("Faux négatifs", int(fn))
    d.metric("Vrais positifs", int(tp))
    st.warning(f"Le modèle n'a pas détecté {fn} clients qui ont réellement fait défaut (faux négatifs).")

    st.subheader("Importance des variables")
    imp = results["importance"].head(10).sort_values("Importance")
    st.bar_chart(imp.set_index("Variable"))
    st.caption("L'importance mesure la contribution des variables aux divisions des arbres ; elle ne démontre pas une relation de causalité.")

# -------------------------------------------------------------------
# PAGE 5 — RISK SEGMENTATION
# -------------------------------------------------------------------
elif page == "Risk Segmentation":
    page_header("Risk Segmentation", "Répartition des clients du jeu de test selon la probabilité de défaut")
    clients = results["clients"].copy()
    order = ["Low Risk", "Medium Risk", "High Risk"]
    summary = clients.groupby("Risk_Level", observed=False).agg(
        Clients=("Client_ID", "count"),
        Probabilite_moyenne=("Probability_Default", "mean"),
        Taux_defaut_reel=("Actual_Default", "mean"),
    ).reindex(order)
    summary["Part_clients"] = summary["Clients"] / len(clients)
    st.subheader("Synthèse des niveaux de risque")
    view = summary.copy()
    for col in ["Probabilite_moyenne", "Taux_defaut_reel", "Part_clients"]:
        view[col] = view[col].map(lambda x: f"{x:.2%}")
    st.dataframe(view, use_container_width=True)

    st.bar_chart(summary[["Clients"]])
    st.subheader("Interprétation")
    st.markdown("""
    - **Low Risk (< 30 %) :** traitement standard.
    - **Medium Risk (30 % à moins de 70 %) :** analyse complémentaire.
    - **High Risk (70 % ou plus) :** examen plus approfondi du dossier.

    Ces catégories sont des seuils de segmentation utilisés dans le projet, et non des décisions automatiques d'acceptation ou de refus.
    """)
    st.subheader("Explorer les clients")
    selected = st.multiselect("Niveaux à afficher", order, default=order)
    filtered = clients[clients["Risk_Level"].isin(selected)]
    st.dataframe(filtered, use_container_width=True)
    st.download_button(
        "Télécharger les clients filtrés (CSV)",
        filtered.to_csv(index=False).encode("utf-8"),
        "clients_risque_filtrees.csv",
        "text/csv",
    )

# -------------------------------------------------------------------
# PAGE 6 — NEW CLIENT PREDICTION
# -------------------------------------------------------------------
elif page == "New Client Prediction":
    page_header("New Client Prediction", "Estimer la probabilité de défaut d'un nouveau dossier")
    st.info("Saisissez les caractéristiques du client. Les valeurs manquantes éventuelles peuvent être laissées à leur valeur par défaut ; le pipeline applique l'imputation définie dans le projet.")

    X = results["X"]
    numeric_cols = results["numeric_cols"]
    categorical_cols = results["categorical_cols"]

    with st.form("client_form"):
        st.subheader("Informations du client")
        values = {}
        numeric_columns = st.columns(2)
        for i, col in enumerate(numeric_cols):
            series = pd.to_numeric(X[col], errors="coerce")
            median = float(series.median()) if series.notna().any() else 0.0
            minimum = float(series.min()) if series.notna().any() else 0.0
            maximum = float(series.max()) if series.notna().any() else max(median, 1.0)
            step = 1.0 if col in ["age", "duree_credit", "score_credit"] else 0.01
            with numeric_columns[i % 2]:
                values[col] = st.number_input(
                    col.replace("_", " ").title(),
                    min_value=float(minimum),
                    max_value=float(maximum),
                    value=float(min(max(median, minimum), maximum)),
                    step=float(step),
                )
        for col in categorical_cols:
            categories = sorted(X[col].dropna().astype(str).unique().tolist())
            if not categories:
                categories = ["Non renseigné"]
            values[col] = st.selectbox(col.replace("_", " ").title(), categories)
        submitted = st.form_submit_button("Prédire le risque", type="primary", use_container_width=True)

    if submitted:
        new_client = pd.DataFrame([values], columns=X.columns)
        rf_model = results["models"]["Random Forest"]
        probability = float(rf_model.predict_proba(new_client)[0, 1])
        prediction = int(rf_model.predict(new_client)[0])
        level = risk_label(probability)

        st.divider()
        st.subheader("Résultat de la prédiction")
        c1, c2, c3 = st.columns(3)
        c1.metric("Probabilité de défaut", pct(probability))
        c2.metric("Classe prédite", "Défaut" if prediction == 1 else "Pas de défaut")
        c3.metric("Niveau de risque", level)
        st.progress(min(max(probability, 0.0), 1.0))
        if level == "Low Risk":
            st.success("Risque faible selon le seuil du projet : traitement standard à envisager.")
        elif level == "Medium Risk":
            st.warning("Risque moyen : une analyse complémentaire est recommandée.")
        else:
            st.error("Risque élevé selon le seuil du projet : examen approfondi recommandé.")
        st.caption("Cette prédiction est une aide à l'analyse. Elle ne doit pas être utilisée seule pour prendre une décision de crédit.")
