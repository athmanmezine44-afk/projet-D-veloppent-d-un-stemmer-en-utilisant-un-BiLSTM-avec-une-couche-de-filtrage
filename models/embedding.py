import torch
from torch import nn

class CharacterEmbedding(nn.Module):

    def __init__(self, vocab_size, embedding_dim=64):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

    def forward(self, x):
        return self.embedding(x)
