"""Tests des tâches 6 et 8 sans données réelles. Lancer : python -m pytest tests/test_bilstm.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.bilstm import BiLSTMEncoder, StemHead  # noqa: E402

B, MAX_LEN, E, H = 32, 18, 64, 128  # MAX_LEN du dataset ; E et H à valider dans le contrat


def test_shapes_with_random_input():
    out = BiLSTMEncoder(E, H)(torch.randn(B, MAX_LEN, E))
    assert out.shape == (B, MAX_LEN, 2 * H)
    assert StemHead(H)(out).shape == (B, MAX_LEN)


def test_padding_is_ignored():
    torch.manual_seed(0)
    enc = BiLSTMEncoder(E, H).eval()
    lengths = torch.randint(1, MAX_LEN + 1, (B,))
    mask = torch.arange(MAX_LEN)[None, :] < lengths[:, None]
    x = torch.randn(B, MAX_LEN, E)
    x_other_pad = torch.where(mask[..., None], x, torch.randn_like(x))  # même mot, padding différent
    a, b = enc(x, lengths), enc(x_other_pad, lengths)
    assert torch.allclose(a[mask], b[mask], atol=1e-6)  # les vrais caractères ne voient pas le padding
    assert (a[~mask] == 0).all()


def test_head_probabilities_and_gradients():
    torch.manual_seed(0)
    enc, head = BiLSTMEncoder(E, H), StemHead(H)
    lengths = torch.randint(1, MAX_LEN + 1, (B,))
    mask = torch.arange(MAX_LEN)[None, :] < lengths[:, None]
    h = enc(torch.randn(B, MAX_LEN, E), lengths)
    y = torch.randint(0, 2, (B, MAX_LEN)).float()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(head(h)[mask], y[mask])
    loss.backward()
    assert all(p.grad is not None for p in [*enc.parameters(), *head.parameters()])
    pred = head.predict(h, mask)
    assert set(pred.unique().tolist()) <= {0, 1} and (pred[~mask] == 0).all()
