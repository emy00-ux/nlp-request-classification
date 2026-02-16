# app.py
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import pickle
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoConfig,
    pipeline,
)

# -----------------------------------
# CONSTANTES / CHEMINS
# -----------------------------------
LINEAR_PATH = Path("linear_model.pkl")
TRANSFORMER_DIR = Path("models/transformer_cmra")  # garde ce chemin si ton dossier s'appelle ainsi
DATA_CSV = Path("data/requests.csv")
ALT_DATA = Path("data/requests_synth.csv")
SEED = 42

st.set_page_config(page_title="Classification CNRA/RCAR", layout="wide")

# -----------------------------------
# HELPERS
# -----------------------------------
def human_label(lbl: str, id2label: dict | None) -> str:
    """
    Convertit 'LABEL_2' -> 'Attestation' si id2label est fourni.
    Sinon renvoie le label tel quel.
    """
    if not id2label:
        return lbl
    if lbl in id2label.values():
        return lbl
    if isinstance(lbl, str) and lbl.startswith("LABEL_"):
        try:
            idx = int(lbl.split("_")[-1])
            return id2label.get(idx, lbl)
        except Exception:
            return lbl
    try:
        idx = int(lbl)
        return id2label.get(idx, lbl)
    except Exception:
        return lbl


def norm_all_scores(raw):
    """
    Normalise la sortie de la pipeline HF en liste de {label, score}.
    Gère ces formes:
      - [{'label':'A','score':0.9}, ...]
      - [[{'label':'A','score':0.9}, ...]]  (batch top_k)
    """
    if isinstance(raw, list):
        if len(raw) == 0:
            return []
        # 1) déjà une liste de dicts
        if isinstance(raw[0], dict) and "label" in raw[0]:
            return [{"label": r["label"], "score": float(r["score"])} for r in raw]
        # 2) [ [ { ...}, {...} ] ]
        if isinstance(raw[0], list) and len(raw[0]) > 0 and isinstance(raw[0][0], dict):
            return [{"label": r["label"], "score": float(r["score"])} for r in raw[0]]
    # fallback
    return []


@st.cache_resource
def load_linear():
    """Charge le modèle Linear (joblib), avec fallback pickle + message clair."""
    if not LINEAR_PATH.exists():
        return None, "linear_model.pkl introuvable"
    try:
        model = joblib.load(LINEAR_PATH)
        return model, None
    except Exception as e1:
        # fallback pickle si jamais
        try:
            with open(LINEAR_PATH, "rb") as f:
                model = pickle.load(f)
            return model, None
        except Exception as e2:
            return None, f"joblib: {e1} | pickle: {e2}"


@st.cache_resource
def load_transformer():
    """Charge la pipeline HF + id2label depuis la config du dossier local."""
    if not TRANSFORMER_DIR.exists():
        return None, None, "Dossier modèle Transformer introuvable"
    try:
        cfg = AutoConfig.from_pretrained(str(TRANSFORMER_DIR))
        id2label = getattr(cfg, "id2label", None)
        tok = AutoTokenizer.from_pretrained(str(TRANSFORMER_DIR))
        mdl = AutoModelForSequenceClassification.from_pretrained(str(TRANSFORMER_DIR))
        pipe = pipeline("text-classification", model=mdl, tokenizer=tok, device=-1)  # CPU
        return pipe, id2label, None
    except Exception as e:
        return None, None, str(e)


@st.cache_data
def load_df():
    if DATA_CSV.exists():
        df = pd.read_csv(DATA_CSV, encoding="utf-8")
    elif ALT_DATA.exists():
        df = pd.read_csv(ALT_DATA, encoding="utf-8")
    else:
        df = pd.DataFrame(columns=["text", "label"])
    return df


def predict_linear(text: str):
    model, err = load_linear()
    if err or model is None:
        return None, None, [], err
    # proba + classes
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba([text])[0]
        classes = list(model.classes_)
        rows = [{"classe": classes[i], "score": float(probas[i])} for i in np.argsort(-probas)]
        top = rows[0]
        return top["classe"], top["score"], rows, None
    else:
        y = model.predict([text])[0]
        return y, None, [], None


def predict_transformer(text: str):
    pipe, id2label, err = load_transformer()
    if err or pipe is None:
        return None, None, [], err
    # On récupère toutes les classes, puis on trie
    raw_all = pipe(text, top_k=None, truncation=True)
    rows = norm_all_scores(raw_all)
    rows.sort(key=lambda d: d["score"], reverse=True)
    rows = [{"classe": human_label(r["label"], id2label), "score": float(r["score"])} for r in rows]
    if not rows:
        return None, None, [], "Pas de sortie du modèle"
    top = rows[0]
    return top["classe"], top["score"], rows, None


def compare_models(df: pd.DataFrame, random_state=SEED, test_size=0.2, max_iter=200):
    """
    Compare Linear vs Transformeur sur un split train/test.
    ⚠️ Linear est TOUJOURS ré-entraîné sur le train split pour éviter toute fuite de données.
    """
    # split: on essaie stratifié si chaque classe a >=2 exemples
    y_counts = df["label"].value_counts()
    strat = df["label"] if (len(y_counts) > 0 and y_counts.min() >= 2) else None

    Xtr, Xte, ytr, yte = train_test_split(
        df["text"], df["label"], test_size=test_size, random_state=random_state, stratify=strat
    )

    # --- Linear (ré-entrainé ici)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    t0 = time.time()
    linear = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=max_iter, solver="liblinear", random_state=SEED)),
    ]).fit(Xtr, ytr)

    ypred_lin = linear.predict(Xte)
    acc_lin = accuracy_score(yte, ypred_lin)
    f1_lin  = f1_score(yte, ypred_lin, average="macro")
    lin_train_time = time.time() - t0

    # --- Transformer (inférence)
    tr_pipe, id2label, err = load_transformer()
    tr_preds, tr_inf_ms = [], np.nan
    if tr_pipe is not None and err is None:
        t0 = time.time()
        raw_batch = tr_pipe(list(Xte), top_k=None, truncation=True, padding=True)
        for out in raw_batch:
            # out peut être un dict ou une liste de dicts
            if isinstance(out, dict):
                best = out
            elif isinstance(out, list) and len(out) > 0 and isinstance(out[0], dict):
                best = max(out, key=lambda d: d["score"])
            else:
                best = {"label": "UNKNOWN", "score": 0.0}
            tr_preds.append(human_label(best["label"], id2label))
        tr_inf_ms = (time.time() - t0) * 1000.0 / max(len(Xte), 1)

    acc_tr = accuracy_score(yte, tr_preds) if tr_preds else 0.0
    f1_tr  = f1_score(yte, tr_preds, average="macro") if tr_preds else 0.0

    # Matrices de confusion
    labels_sorted = sorted(df["label"].unique().tolist())
    cm_lin = confusion_matrix(yte, ypred_lin, labels=labels_sorted)
    cm_tr  = confusion_matrix(yte, tr_preds, labels=labels_sorted) if tr_preds else \
             np.zeros((len(labels_sorted), len(labels_sorted)), dtype=int)

    metrics_lin = pd.DataFrame({
        "metric": ["Accuracy", "F1-macro", "Train time (s)", "Inference (ms/sample)"],
        "value":  [acc_lin,    f1_lin,     lin_train_time,   np.nan]
    })
    metrics_tr = pd.DataFrame({
        "metric": ["Accuracy", "F1-macro", "Train time (s)", "Inference (ms/sample)"],
        "value":  [acc_tr,     f1_tr,      np.nan,            tr_inf_ms]
    })

    return metrics_lin, metrics_tr, labels_sorted, cm_lin, cm_tr, (strat is None)


def retrain_linear_in_app(df: pd.DataFrame):
    """Bouton de ré-entrainement du Linear sur TOUT le dataset courant (pour l’onglet Dataset)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=200, solver="liblinear", random_state=SEED))
    ]).fit(df["text"], df["label"])
    joblib.dump(model, LINEAR_PATH)
    return model


# -----------------------------------
# UI
# -----------------------------------
# Alerte chargement Linear
lin_model, lin_err = load_linear()
if lin_err:
    st.warning(
        f"Impossible de charger 'linear_model.pkl'.\n\n• {lin_err}\n\n"
        "➡️ Utilise l’onglet Dataset pour ré-entraîner rapidement un modèle Linear."
    )

# --- Titre mis à jour (sans 'Démo' et avec CNRA) ---
st.title("Classification des requêtes CNRA/RCAR")

tab_test, tab_cmp, tab_ds = st.tabs(["🧪 Tester", "📊 Comparatif (Linear vs Transformer)", "📁 Dataset"])

with tab_test:
    txt = st.text_area(
        "Collez / tapez une requête ici",
        height=220,
        value="je veux une attestation pour la banque",
    )
    choice = st.radio("Choisissez le modèle", ["Linear (baseline)", "Transformer (fine-tuned)"], index=0)
    if st.button("Classer"):
        if choice.startswith("Linear"):
            lab, sc, rows, err = predict_linear(txt)
            if err:
                st.error(err)
            else:
                st.success(f"Classe prédite (Linear) : **{lab}** — score: {sc:.3f}")
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        else:
            lab, sc, rows, err = predict_transformer(txt)
            if err:
                st.error(err)
            else:
                st.success(f"Classe prédite (Transformer) : **{lab}** — score: {sc:.3f}")
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

with tab_cmp:
    df = load_df()
    if df.empty:
        st.info("Charge un CSV dans l’onglet **Dataset** (colonnes `text` et `label`).")
    else:
        colA, colB, colC = st.columns([1, 1, 1])
        test_size = colA.slider("Taille test (%)", 10, 50, 20, step=5)
        rnd = colB.number_input("Random state", value=42, step=1)
        max_iter = colC.number_input("max_iter (LogReg)", value=200, step=50)

        if st.button("Lancer la comparaison"):
            m_lin, m_tr, labels_sorted, cm_lin, cm_tr, non_strat = compare_models(
                df, random_state=int(rnd), test_size=test_size / 100, max_iter=int(max_iter)
            )
            if non_strat:
                st.warning(
                    "Dataset trop petit pour un split **stratifié** "
                    "(au moins une classe n’a qu’un seul exemple). "
                    "Split **non stratifié** effectué."
                )

            st.success("Comparaison terminée ✅")
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Métriques — Linear")
                st.dataframe(m_lin, hide_index=True, use_container_width=True)
            with c2:
                st.subheader("Métriques — Transformer")
                st.dataframe(m_tr, hide_index=True, use_container_width=True)

            st.subheader("Matrice de confusion — Linear")
            df_lin = pd.DataFrame(
                cm_lin,
                index=[f"true:{l}" for l in labels_sorted],
                columns=[f"pred:{l}" for l in labels_sorted],
            )
            st.dataframe(df_lin, use_container_width=True)

            st.subheader("Matrice de confusion — Transformer")
            df_tr = pd.DataFrame(
                cm_tr,
                index=[f"true:{l}" for l in labels_sorted],
                columns=[f"pred:{l}" for l in labels_sorted],
            )
            st.dataframe(df_tr, use_container_width=True)

with tab_ds:
    st.write("Le fichier doit contenir exactement deux colonnes : `text` et `label`.")
    up = st.file_uploader("Déposez un fichier CSV", type=["csv"])
    if up is not None:
        df_new = pd.read_csv(up, encoding="utf-8")
        assert {"text", "label"}.issubset(df_new.columns), "Colonnes attendues : text,label"
        DATA_CSV.parent.mkdir(parents=True, exist_ok=True)
        df_new.to_csv(DATA_CSV, index=False, encoding="utf-8")
        st.success(f"CSV chargé : **{len(df_new)} lignes**. Fichier enregistré dans `{DATA_CSV.as_posix()}`.")
        st.dataframe(df_new.head(15), use_container_width=True)
        st.cache_data.clear()  # rafraîchir load_df

    st.divider()
    st.subheader("Réentraîner le modèle Linear sur le dataset courant")
    if st.button("🔄 Réentraîner le modèle Linear"):
        df_now = load_df()
        if df_now.empty:
            st.error("Aucun dataset. Charge un CSV d'abord.")
        else:
            t0 = time.time()
            retrain_linear_in_app(df_now)
            st.success(f"Modèle Linear réentraîné et sauvegardé ✅ (temps: {time.time()-t0:.2f}s)")
            st.cache_resource.clear()  # recharger le modèle linéaire la prochaine fois
