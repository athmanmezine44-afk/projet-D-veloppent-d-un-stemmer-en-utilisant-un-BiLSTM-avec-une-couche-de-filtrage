"""Tâches 4 (padding par lot) et 10a (boucle d'entraînement) — Athmane."""
import copy

import torch
from torch import nn

PAD_IDX = 0


def pad_batch(batch):
    """Tâche 4 : liste de (ids, labels) -> X (B, L), y (B, L), mask (B, L), lengths (B,).

    L = longueur du mot le plus long du lot (pas MAX_LEN) : moins de padding, entraînement plus rapide.
    À passer comme collate_fn à un DataLoader.
    """
    lengths = torch.tensor([len(ids) for ids, _ in batch])
    L = int(lengths.max())
    X = torch.full((len(batch), L), PAD_IDX, dtype=torch.long)
    y = torch.zeros((len(batch), L))
    for i, (ids, labels) in enumerate(batch):
        assert len(ids) == len(labels), "un label par caractère"
        X[i, :len(ids)] = torch.as_tensor(ids)
        y[i, :len(ids)] = torch.as_tensor(labels, dtype=torch.float)
    mask = torch.arange(L)[None, :] < lengths[:, None]
    return X, y, mask, lengths


def masked_bce(logits, y, mask, pos_weight=None):
    """BCE moyenne sur les vrais caractères uniquement (le padding ne compte pas)."""
    return nn.functional.binary_cross_entropy_with_logits(logits[mask], y[mask], pos_weight=pos_weight)


def run_epoch(model, loader, optimizer=None, pos_weight=None):
    """Une passe sur loader ; entraîne si optimizer est donné.

    Renvoie loss, acc (par caractère), precision/recall/f1 (label 1 = stem) et exact_stem_acc
    (mots dont tous les caractères sont bien classés, donc stem prédit = stem attendu).
    """
    model.train(optimizer is not None)
    s = dict.fromkeys(["loss", "chars", "correct", "tp", "fp", "fn", "exact", "words"], 0)
    with torch.set_grad_enabled(optimizer is not None):
        for X, y, mask, lengths in loader:
            logits = model(X, lengths)
            loss = masked_bce(logits, y, mask, pos_weight)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # évite l'explosion des gradients du LSTM
                optimizer.step()
            pred, truth = logits >= 0, y.bool()
            ok = (pred == truth) | ~mask
            n = int(mask.sum())
            s["loss"] += loss.item() * n
            s["chars"] += n
            s["correct"] += int(ok.sum()) - int((~mask).sum())
            s["tp"] += int((pred & truth & mask).sum())
            s["fp"] += int((pred & ~truth & mask).sum())
            s["fn"] += int((~pred & truth & mask).sum())
            s["exact"] += int(ok.all(1).sum())
            s["words"] += len(X)
    precision = s["tp"] / max(s["tp"] + s["fp"], 1)
    recall = s["tp"] / max(s["tp"] + s["fn"], 1)
    return {"loss": s["loss"] / s["chars"], "acc": s["correct"] / s["chars"], "precision": precision,
            "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-12),
            "exact_stem_acc": s["exact"] / s["words"]}


def fit(model, train_loader, val_loader, epochs=10, lr=1e-3, pos_weight=None, checkpoint=None, seed=42,
        patience=None):
    """Tâche 10a : entraîne avec Adam, garde les poids de la meilleure loss de validation.

    patience : arrêt anticipé après ce nombre d'epochs sans amélioration de la loss de validation.

    pos_weight : torch.tensor([...]) si on veut compenser le déséquilibre des labels.
    checkpoint : chemin où sauvegarder le meilleur state_dict.
    Renvoie l'historique [{epoch, train_loss, ..., val_f1, val_exact_stem_acc}, ...].
    """
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss, best_state, best_epoch, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, pos_weight)
        va = run_epoch(model, val_loader, pos_weight=pos_weight)
        history.append({"epoch": epoch, **{f"train_{k}": v for k, v in tr.items()},
                        **{f"val_{k}": v for k, v in va.items()}})
        print(f"epoch {epoch:2d} | train loss {tr['loss']:.4f} f1 {tr['f1']:.4f} "
              f"| val loss {va['loss']:.4f} f1 {va['f1']:.4f} exact {va['exact_stem_acc']:.4f}", flush=True)
        if va["loss"] < best_loss:
            best_loss, best_state, best_epoch = va["loss"], copy.deepcopy(model.state_dict()), epoch
            if checkpoint:
                torch.save(best_state, checkpoint)
        elif patience and epoch - best_epoch >= patience:
            print(f"arrêt anticipé : pas d'amélioration depuis l'epoch {best_epoch}")
            break
    model.load_state_dict(best_state)
    return history
