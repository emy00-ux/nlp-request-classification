# train_linear.py
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib
import sys

DATA_PATH = Path("data/requests.csv")
ALT_DATA = Path("data/requests_synth.csv")
OUT_PATH = Path("linear_model.pkl")

def load_df() -> pd.DataFrame:
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH, encoding="utf-8")
    elif ALT_DATA.exists():
        df = pd.read_csv(ALT_DATA, encoding="utf-8")
        print(f"⚠️ data/requests.csv introuvable. Utilisation de {ALT_DATA}.")
    else:
        print("❌ Aucun CSV trouvé. Place un fichier dans data/requests.csv (colonnes text,label).")
        sys.exit(1)
    assert {"text", "label"}.issubset(df.columns), "Le CSV doit avoir les colonnes text et label"
    return df

def main():
    df = load_df()
    X, y = df["text"], df["label"]

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=1)),
        ("clf", LogisticRegression(max_iter=200, solver="liblinear", random_state=42))
    ])
    pipeline.fit(X, y)

    joblib.dump(pipeline, OUT_PATH)
    print(f"✅ Modèle Linear entraîné et sauvegardé : {OUT_PATH}")

if __name__ == "__main__":
    main()
