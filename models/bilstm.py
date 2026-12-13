"""Tâches 6 et 8 (Athmane) : encodeur BiLSTM caractère par caractère et sortie sigmoïde.

Chaîne prévue : Embedding (5) -> BiLSTMEncoder (6) -> Feature Gate (7) -> StemHead (8)
  (B, L) ids -> (B, L, E) -> (B, L, 2H) -> (B, L, 2H) -> (B, L) logits ; sigmoid -> P(caractère ∈ stem)
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiLSTMEncoder(nn.Module):
    """Tâche 6 : (B, L, E) + longueurs réelles -> (B, L, 2H), sorties nulles sur le padding."""

    def __init__(self, emb_dim, hidden_dim, num_layers=1, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(emb_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0.0)

    def forward(self, x, lengths=None):
        if lengths is None:  # toutes les séquences sont pleines (ex. test avec torch.randn)
            return self.lstm(x)[0]
        # pack : le LSTM arrière démarre au vrai dernier caractère, pas sur le padding
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=x.size(1))
        return out


class StemHead(nn.Module):
    """Tâche 8 : (B, L, 2H) -> logits (B, L).

    Renvoie des logits : à l'entraînement, BCEWithLogitsLoss applique la sigmoïde de façon numériquement stable.
    À la prédiction : predict() = sigmoïde puis seuil.
    """

    def __init__(self, hidden_dim, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)  # actif seulement en model.train()
        self.linear = nn.Linear(2 * hidden_dim, 1)

    def forward(self, h):
        return self.linear(self.dropout(h)).squeeze(-1)

    @torch.no_grad()
    def predict(self, h, mask=None, threshold=0.5):
        """1 = caractère du stem, 0 = affixe ; 0 aussi sur le padding si mask est donné."""
        pred = (torch.sigmoid(self(h)) >= threshold).long()
        return pred * mask if mask is not None else pred


class Stemmer(nn.Module):
    """Modèle complet. embedding (5) et gate (7) viennent de Taoufik, selon le contrat :
    embedding : (B, L) ids -> (B, L, E) ; gate : (B, L, 2H) -> (B, L, 2H)."""

    def __init__(self, embedding, encoder, gate, head):
        super().__init__()
        self.embedding, self.encoder, self.gate, self.head = embedding, encoder, gate, head

    def forward(self, X, lengths):
        return self.head(self.gate(self.encoder(self.embedding(X), lengths)))
