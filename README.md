# NLP Request Classification

Projet de classification automatique de demandes textuelles (NLP) à l’aide de modèles Machine Learning et Transformers.

## 🎯 Objectif
Classifier des requêtes utilisateurs (français / arabe / mixte) en catégories métier :
- Demande de simulation
- Réclamation paiement
- Modification dossier
- Attestation
- Renseignement
- etc.

## 📂 Dataset
Le projet utilise :
- données réelles : `data/requests.csv`
- données synthétiques : `data/requests_synth.csv`
- génération automatique via script

## 🧠 Modèles utilisés

### 1️⃣ Modèle classique
- TF-IDF
- Linear classifier
- entraînement : `train_linear.py`

### 2️⃣ Modèle Transformer
- HuggingFace Transformers
- fine-tuning
- entraînement : `train_transformer.py`

## ⚙️ Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
