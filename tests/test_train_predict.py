"""Tests des tâches 4, 10a et 12. L'Embedding et le Gate de Taoufik sont remplacés par
nn.Embedding et nn.Identity en attendant sa livraison. Lancer : python -m pytest tests/"""
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.bilstm import BiLSTMEncoder, StemHead, Stemmer  # noqa: E402
from models.predict import load_vocab, predict_stems  # noqa: E402
from models.train import fit, pad_batch  # noqa: E402

VOCAB_SIZE, E, H = 38, 16, 32  # petites tailles pour des tests rapides


def make_model():
    return Stemmer(nn.Embedding(VOCAB_SIZE, E, padding_idx=0), BiLSTMEncoder(E, H), nn.Identity(), StemHead(H))


def test_full_model_with_taoufik_modules():
    from models.model import build_model
    X, _, _, lengths = pad_batch([([5, 6, 7], [0, 1, 1]), ([8], [1])])
    assert build_model(VOCAB_SIZE, E, H)(X, lengths).shape == (2, 3)
    no_gate = build_model(VOCAB_SIZE, E, H, gate=False)
    assert no_gate(X, lengths).shape == (2, 3)
    assert not any(k.startswith("gate.") for k in no_gate.state_dict())  # le gate est vraiment retiré


def test_pad_batch_hand_written():
    X, y, mask, lengths = pad_batch([([5, 6, 7], [0, 1, 1]), ([8], [1])])
    assert X.tolist() == [[5, 6, 7], [8, 0, 0]]
    assert y.tolist() == [[0, 1, 1], [1, 0, 0]]
    assert mask.tolist() == [[True, True, True], [True, False, False]]
    assert lengths.tolist() == [3, 1]


def test_fit_learns_and_saves_best(tmp_path):
    g = torch.Generator().manual_seed(0)
    def sample():  # règle simple à apprendre : un caractère d'id >= 20 appartient au stem
        ids = torch.randint(2, VOCAB_SIZE, (int(torch.randint(2, 10, (1,), generator=g)),), generator=g).tolist()
        return ids, [int(i >= 20) for i in ids]
    train = DataLoader([sample() for _ in range(512)], batch_size=32, shuffle=True, collate_fn=pad_batch)
    val = DataLoader([sample() for _ in range(128)], batch_size=64, collate_fn=pad_batch)
    model, ckpt = make_model(), tmp_path / "best.pt"
    history = fit(model, train, val, epochs=8, lr=1e-2, checkpoint=ckpt)
    assert history[-1]["val_loss"] < history[0]["val_loss"] * 0.5
    assert max(h["val_acc"] for h in history) > 0.95
    best = min(history, key=lambda h: h["val_loss"])
    reloaded = make_model()
    reloaded.load_state_dict(torch.load(ckpt))
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), reloaded.state_dict().values()))
    assert best["val_loss"] == min(h["val_loss"] for h in history)


def test_predict_stems_contiguous_and_normalized():
    char2id = load_vocab(ROOT / "dataset" / "processed" / "vocab.csv")
    affixes = torch.tensor([char2id["و"], char2id["ل"]])

    class Stub(nn.Module):  # faux modèle : tout est stem sauf و et ل
        def forward(self, X, lengths):
            return torch.where(torch.isin(X, affixes), -10.0, 10.0)

    stems = predict_stems(["وكتاب", "كِتَـاب", "كوتاب", "ول"], Stub(), char2id)
    assert stems == ["كتاب", "كتاب", "كوتاب", "ول"]  # diacritiques retirés ; stem d'un seul bloc ; repli
