import pandas as pd
import os

# Crée le dossier data s'il n'existe pas
os.makedirs("data", exist_ok=True)

# Exemple de requêtes des bénéficiaires avec leurs catégories
rows = [
    {"text": "Je souhaite obtenir une attestation de salaire", "label": "Attestation"},
    {"text": "Comment changer mon adresse ?", "label": "Changement adresse"},
    {"text": "Je n'ai pas reçu ma pension ce mois-ci", "label": "Réclamation paiement"},
    {"text": "Demande d'information sur les cotisations", "label": "Renseignement"},
    {"text": "Je veux savoir les documents pour la retraite", "label": "Renseignement"},
    {"text": "Erreur dans le montant versé", "label": "Réclamation paiement"},
    {"text": "Je veux faire une simulation de retraite", "label": "Demande simulation"},
    {"text": "Changer le titulaire du dossier", "label": "Modification dossier"},
    {"text": "Comment accéder à mon espace en ligne ?", "label": "Renseignement"},
    {"text": "Demande d'attestation pour dossier bancaire", "label": "Attestation"},
]

# Sauvegarder dans un fichier CSV
df = pd.DataFrame(rows)
df.to_csv("data/requests.csv", index=False, encoding="utf-8")

print("✅ Fichier créé : data/requests.csv")
