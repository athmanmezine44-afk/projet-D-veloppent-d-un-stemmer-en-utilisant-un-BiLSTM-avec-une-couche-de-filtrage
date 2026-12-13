import torch

from models.embedding import CharacterEmbedding
from models.feature_gate import FeatureGate

# ==================================
# 1. TEST EMBEDDING
# ==================================

vocab_size = 38
embedding_dim = 64

x = torch.tensor([
    [8, 31, 11, 8, 35, 8, 33, 10, 0],
    [35, 31, 32, 11, 8, 0, 0, 0, 0]
])

embedding = CharacterEmbedding(vocab_size, embedding_dim)
embedded = embedding(x)

print("========== EMBEDDING ==========")
print("Entrée :", x.shape)
print("Sortie :", embedded.shape)

# ==================================
# 2. SIMULATION DE LA SORTIE BiLSTM
# ==================================

hidden_dim = 128

# Simulation de la sortie du BiLSTM
h = torch.randn(2, 9, 2 * hidden_dim)

print("\n========== BiLSTM ==========")
print("Sortie BiLSTM :", h.shape)

# ==================================
# 3. TEST FEATURE GATE
# ==================================

feature_gate = FeatureGate(input_dim=2 * hidden_dim)

filtered = feature_gate(h)

print("\n========== FEATURE GATE ==========")
print("Entrée :", h.shape)
print("Sortie :", filtered.shape)

# ==================================
# 4. VERIFICATIONS
# ==================================

assert embedded.shape == (2, 9, 64)
assert filtered.shape == (2, 9, 256)

assert torch.isfinite(filtered).all()

print("\nTous les tests sont réussis !")
