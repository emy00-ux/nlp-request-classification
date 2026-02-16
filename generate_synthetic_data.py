# generate_synthetic_data.py
# -*- coding: utf-8 -*-
from pathlib import Path
import random
import pandas as pd

DATA_CSV = Path("data/requests.csv")
DATA_CSV.parent.mkdir(parents=True, exist_ok=True)

labels = [
    "Attestation",
    "Changement adresse",
    "Demande simulation",
    "Modification dossier",
    "Renseignement",
    "Réclamation paiement",
]

prompts = {
    "Attestation": [
        "Je veux une attestation pour la banque",
        "Attestation de salaire svp",
        "Pouvez-vous me délivrer une attestation ?",
    ],
    "Changement adresse": [
        "Je déménage, comment changer mon adresse ?",
        "Nouvelle adresse à mettre à jour",
    ],
    "Demande simulation": [
        "Je souhaite une simulation de pension",
        "Peut-on estimer ma retraite ?",
    ],
    "Modification dossier": [
        "Corriger une erreur dans mon dossier",
        "Rectification des informations de mon dossier",
    ],
    "Renseignement": [
        "Informations sur les cotisations",
        "Quels documents pour la retraite ?",
    ],
    "Réclamation paiement": [
        "Erreur dans le montant versé",
        "Je n'ai pas reçu ma pension",
    ],
}

rows = []
for _ in range(150):
    lab = random.choice(labels)
    txt = random.choice(prompts[lab])
    rows.append({"text": txt, "label": lab})

pd.DataFrame(rows).to_csv(DATA_CSV, index=False, encoding="utf-8")
print(f"✅ Fichier créé : {DATA_CSV}  (lignes: {len(rows)} )")
