# train_transformer.py
import os
import random
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    set_seed,
)

# ----------------------------
# Réglages principaux
# ----------------------------
DATA_PATH = Path("data/requests.csv")            # CSV avec colonnes: text, label
MODEL_DIR = Path("models/transformer_cmra")      # Dossier de sortie
BASE_MODEL = "xlm-roberta-base"                  # Meilleur FR/AR que DistilBERT
MAX_LEN = 160
EPOCHS = 8
LR = 2e-5
BATCH = 8
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
SEED = 42

def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)

def read_data(path: Path):
    df = pd.read_csv(path, encoding="utf-8")
    assert {"text", "label"} <= set(df.columns), "Le CSV doit contenir 'text' et 'label'"
    # enleve lignes vides
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    return df

def build_label_maps(labels):
    unique = sorted(labels.unique())
    label2id = {l: i for i, l in enumerate(unique)}
    id2label = {i: l for l, i in label2id.items()}
    return label2id, id2label

def tokenize_function(ex, tokenizer):
    tok = tokenizer(
        ex["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
    )
    tok["labels"] = ex["label_id"]
    return tok

def compute_metrics(eval_pred):
    logits, y_true = eval_pred
    y_pred = np.argmax(logits, axis=-1)
    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average="macro")
    return {"accuracy": acc, "f1-macro": f1m}

def main():
    print("Device:", "cuda" if torch.cuda.is_available() else "cpu")
    set_all_seeds(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Données
    df = read_data(DATA_PATH)
    label2id, id2label = build_label_maps(df["label"])
    df["label_id"] = df["label"].map(label2id)

    # split stratifié
    X_train, X_test = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=df["label_id"]
    )

    # Hugging Face Datasets
    ds_train = Dataset.from_pandas(X_train[["text", "label_id"]])
    ds_test  = Dataset.from_pandas(X_test[["text", "label_id"]])

    # 2) Tokenizer & config
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    config = AutoConfig.from_pretrained(
        BASE_MODEL,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )

    # 3) Modèle
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        config=config
    )

    # 4) Tokenisation des datasets
    ds_train = ds_train.map(lambda ex: tokenize_function(ex, tokenizer))
    ds_test  = ds_test.map(lambda ex: tokenize_function(ex, tokenizer))

    cols = ["input_ids", "attention_mask", "labels"]
    ds_train.set_format(type="torch", columns=cols)
    ds_test.set_format(type="torch", columns=cols)

    # 5) Arguments d’entraînement
    # NB: pour compatibilité avec les anciennes versions, on n'utilise PAS evaluation_strategy.
    args = TrainingArguments(
        output_dir=str(MODEL_DIR),
        overwrite_output_dir=True,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        learning_rate=LR,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        logging_steps=20,
        save_total_limit=1,
        fp16=torch.cuda.is_available(),   # activé que si GPU
    )

    # 6) Trainer
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_train,
        eval_dataset=ds_test,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    # 7) Entraîner
    trainer.train()

    # 8) Évaluer une fois à la fin (compatibilité large)
    print(trainer.evaluate())

    # 9) Sauvegarder
    trainer.save_model(str(MODEL_DIR))         # poids + config (avec id2label/label2id)
    tokenizer.save_pretrained(str(MODEL_DIR))  # tokenizer
    print(f"✅ Modèle Transformer sauvegardé dans : {MODEL_DIR}")

if __name__ == "__main__":
    main()
