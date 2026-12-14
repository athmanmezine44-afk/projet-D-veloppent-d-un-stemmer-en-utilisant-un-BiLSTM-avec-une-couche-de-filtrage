"""Interface Streamlit pour tester le stemmer.

Usage : streamlit run app.py
"""
import json
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from models.model import build_model
from models.predict import load_vocab, normalize, segment
from train_model import EMB_DIM, HIDDEN_DIM

ROOT = Path(__file__).resolve().parent
MAX_WORDS = 200
EXAMPLES = ["والكتاب", "فسيكتبونها", "للمدينة", "المعلمات", "وسيلعبون"]


def test_metrics(ckpt):
    """best{tag}.pt -> métriques test de training_history{tag}.json, sinon de evaluation_report{tag}.json."""
    tag = ckpt.stem.removeprefix("best")
    for name, key in ((f"training_history{tag}.json", "test"), (f"evaluation_report{tag}.json", "par_caractere")):
        path = ROOT / "results" / name
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8")).get(key, {})
    return {}


@st.cache_resource
def load(ckpt_name):
    ckpt = ROOT / "checkpoints" / ckpt_name
    char2id = load_vocab(ROOT / "dataset" / "processed" / "vocab.csv")
    state = torch.load(ckpt, map_location="cpu")
    gate = any(k.startswith("gate.") for k in state)  # un modèle entraîné --sans-gate n'a pas de poids gate.*
    model = build_model(len(char2id), EMB_DIM, HIDDEN_DIM, gate=gate)
    model.load_state_dict(state)
    return model.eval(), char2id, test_metrics(ckpt), gate


def analyse(text, model, char2id):
    # un mot fait seulement de diacritiques devient vide, et le LSTM refuse la longueur 0
    words = [w for w in map(normalize, text.split()) if w][:MAX_WORDS]
    return [{"mot": w, "prefixe": w[:a], "stem": w[a:b], "suffixe": w[b:], "probs": p,
             "inconnus": sorted({c for c in w if c not in char2id})}
            for w, a, b, p in (segment(words, model, char2id) if words else [])]


def colored(r):
    span = '<span style="background:{};color:{};padding:2px 6px;border-radius:6px;{}">{}</span>'
    parts = [span.format("#fff4dc", "#8a5a00", "", escape(r["prefixe"])) if r["prefixe"] else "",
             span.format("#e6efff", "#1f6feb", "font-weight:700;", escape(r["stem"])),
             span.format("#fff4dc", "#8a5a00", "", escape(r["suffixe"])) if r["suffixe"] else ""]
    return f'<div dir="rtl" style="font-size:28px;line-height:1.8">{"".join(parts)}</div>'


st.set_page_config(page_title="Stemmer arabe BiLSTM", page_icon="🔤", layout="wide")
ckpts = sorted(p.name for p in (ROOT / "checkpoints").glob("*.pt"))
if not ckpts:
    st.error("Aucun modèle dans checkpoints/. Lancez d'abord : python train_model.py")
    st.stop()
with st.sidebar:
    st.header("Modèle")
    choice = st.selectbox("Checkpoint", ckpts, index=ckpts.index("best.pt") if "best.pt" in ckpts else 0)
model, char2id, metrics, gate = load(choice)
with st.sidebar:
    st.write("Feature Gate :", "✅ oui" if gate else "❌ non (identité)")
    st.caption(f"checkpoints/{choice}")
    if choice == "best_v1.pt":
        st.caption("v1 a été évalué sur l'ancien jeu de test (avant harmonisation) : comparaison indicative.")

st.title("Stemmer arabe · BiLSTM + couche de filtrage")
st.caption(f"Embedding de caractères → BiLSTM → {'Feature Gate → ' if gate else ''}Sigmoïde  ·  "
           "Mansouri Taoufik & Mezine Athman")

cols = st.columns(4)
for col, (key, name) in zip(cols, [("exact_stem_acc", "Exact stem"), ("f1", "F1 (stem)"),
                                   ("precision", "Precision"), ("acc", "Précision par caractère")]):
    if key in metrics:
        col.metric(name + " · test", f"{100 * metrics[key]:.1f} %")

if "texte" not in st.session_state:
    st.session_state.texte = "والكتاب فسيكتبونها المعلمات بالمدرسة"
st.write("Exemples :")
for col, ex in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    if col.button(ex, width="stretch"):
        st.session_state.texte = ex
texte = st.text_area("Mots arabes à analyser (séparés par des espaces)", key="texte", height=100)

results = analyse(texte, model, char2id)
if not results:
    st.info("Entrez au moins un mot arabe.")
    st.stop()
if len(texte.split()) > MAX_WORDS:
    st.warning(f"Seuls les {MAX_WORDS} premiers mots sont analysés.")

st.subheader("Résultats")
st.dataframe(pd.DataFrame([{"Mot": r["mot"], "Préfixe": r["prefixe"] or "—", "Stem": r["stem"],
                            "Suffixe": r["suffixe"] or "—",
                            "Confiance moyenne": f"{100 * sum(abs(p - 0.5) * 2 for p in r['probs']) / len(r['probs']):.0f} %"}
                           for r in results]), hide_index=True, width="stretch")

st.subheader("Détail par mot")
st.caption("Affixe en orange, stem en bleu. Le graphe montre la probabilité « stem » de chaque caractère (seuil 0,5).")
for r in results:
    with st.expander(f"{r['mot']}  →  {r['stem']}", expanded=len(results) <= 3):
        st.markdown(colored(r), unsafe_allow_html=True)  # texte échappé dans colored()
        if r["inconnus"]:
            st.warning("Caractères hors vocabulaire : " + " ".join(r["inconnus"]))
        # préfixe numéroté : sinon deux lettres identiques fusionnent dans le graphe
        st.bar_chart(pd.DataFrame({"caractère": [f"{i + 1}. {c}" for i, c in enumerate(r["mot"])],
                                   "P(stem)": r["probs"]}), x="caractère", y="P(stem)", height=220)
