# check_transformers.py
from transformers import AutoTokenizer, AutoModel
import torch

model_name = "distilbert-base-multilingual-cased"  # couvre FR + AR

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

text = "Bonjour, je veux une attestation pour ma banque."
inputs = tokenizer(text, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)

print("✅ Transformers OK")
print("Last hidden state shape:", tuple(outputs.last_hidden_state.shape))
