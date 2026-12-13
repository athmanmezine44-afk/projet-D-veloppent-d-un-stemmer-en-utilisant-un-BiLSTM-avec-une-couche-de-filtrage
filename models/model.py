"""Architecture complète : Embedding -> BiLSTM -> Feature Gate -> Dense + Sigmoid.

  Embedding    (Taoufik) : (B, L) ids -> (B, L, E)
  BiLSTM       (Athmane) : -> (B, L, 2H), contexte gauche->droite et droite->gauche
  Feature Gate (Taoufik) : G = sigmoid(H Wg + bg) ; H_filtered = H ⊙ G
  Dense + Sigmoid (Athmane) : -> (B, L) logits ; sigmoid(logits) = P(caractère ∈ stem)
"""
from models.bilstm import BiLSTMEncoder, StemHead, Stemmer
from models.embedding import CharacterEmbedding
from models.feature_gate import FeatureGate


def build_model(vocab_size, emb_dim=64, hidden_dim=128, dropout=0.3):
    return Stemmer(CharacterEmbedding(vocab_size, emb_dim), BiLSTMEncoder(emb_dim, hidden_dim),
                   FeatureGate(2 * hidden_dim), StemHead(hidden_dim, dropout))
