"""
Fenêtre « LLM fait main » — LLM construit de A à Z, sans clé API ni Internet.

Ajoutée À CÔTÉ de l'application existante, sans la modifier : Streamlit
détecte le dossier pages/ et ajoute cette fenêtre dans le menu de gauche.
Tout le code du modèle est dans le dossier llm_maison/.
"""
import html
import json
import os
import time

import pandas as pd
import streamlit as st

from llm_maison.train import (is_trained, model_path, DEFAULTS, CACHE_DIR,
                              start_training_job, get_job)
from llm_maison.generate import answer
from llm_maison.corpus import load_documents

st.set_page_config(page_title="LLM fait main (sans clé API)", layout="wide")

st.markdown("""
<style>
.card { background:#16202B; border-left:4px solid #1FA98D; border-radius:6px;
        padding:1rem 1.3rem; margin-bottom:.6rem; color:#E8EDF1; }
.card.local { border-left-color:#D9A62E; }
.card .lbl { font-weight:600; margin-bottom:.4rem; }
.card .meta { color:#90A0AC; font-size:.8rem; margin-top:.5rem; }
.src { background:#16202B; border:1px solid #26333F; border-radius:6px; padding:.7rem 1rem;
       margin-bottom:.5rem; color:#E8EDF1; }
.src .meta { color:#90A0AC; font-size:.8rem; }
</style>
""", unsafe_allow_html=True)

SKIP_DIRS = {".venv", "venv", "env", ".git", "__pycache__", "node_modules", "site-packages", CACHE_DIR}
UPLOAD_DIR = os.path.join(CACHE_DIR, "uploads")


@st.cache_data(ttl=30)
def find_pdfs():
    """Tous les PDF du projet (hors environnement Python), + ceux chargés ici."""
    found = []
    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        found += [os.path.join(root, f) for f in files if f.lower().endswith(".pdf")]
        if len(found) > 300:
            break
    if os.path.isdir(UPLOAD_DIR):
        found += [os.path.join(UPLOAD_DIR, f) for f in os.listdir(UPLOAD_DIR) if f.lower().endswith(".pdf")]
    uniq = {}
    for p in found:   # un même fichier peut être en cache à plusieurs endroits : on garde le 1er
        uniq.setdefault((os.path.basename(p), os.path.getsize(p)), os.path.normpath(p))
    return sorted(uniq.values(), key=lambda p: os.path.basename(p).lower())


def card(title, text, meta, cls=""):
    st.markdown(f'<div class="card {cls}"><div class="lbl">{html.escape(title)}</div>'
                f'{html.escape(text)}<div class="meta">{html.escape(meta)}</div></div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Choix des documents
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### LLM fait main")
    st.caption("Modèle de langage codé et entraîné de A à Z sur vos documents. "
               "Aucune clé API, aucune connexion Internet, aucun modèle téléchargé.")
    up = st.file_uploader("Ajouter un PDF", type=["pdf"])
    if up is not None:
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        dest = os.path.join(UPLOAD_DIR, os.path.basename(up.name))
        if not os.path.exists(dest):
            with open(dest, "wb") as f:
                f.write(up.getbuffer())
            find_pdfs.clear()

st.caption("Fenêtre 2 — LLM fait main, sans clé API")
st.title("Posez une question au LLM fait main")

pdfs = find_pdfs()
if not pdfs:
    st.info("Aucun PDF trouvé dans le projet. Ajoutez-en un avec le bouton de la barre latérale.")
    st.stop()

labels = {p: os.path.basename(p) for p in pdfs}
chosen = st.multiselect("Documents à interroger", pdfs, default=pdfs[:1], format_func=labels.get)
if not chosen:
    st.stop()


@st.cache_data(show_spinner=False)
def count_passages(paths):
    try:
        return len(load_documents(list(paths)))
    except Exception:
        return 0


def show_job_progress():
    """Affiche la progression d'un entraînement en cours (il tourne en arrière-plan :
    recharger la page ou cliquer ailleurs ne le redémarre pas)."""
    job = get_job(chosen)
    if job is None:
        return False
    if job["running"]:
        st.info("Entraînement en cours en arrière-plan. Ne relancez rien : cette page se met à jour "
                "toute seule.")
        st.progress(min(1.0, job["frac"]), text=job["msg"])
        time.sleep(2)
        st.rerun()
    if job["error"]:
        st.error(f"Erreur pendant l'entraînement : {job['error']}")
    return False


def training_controls(label, key):
    steps = st.slider("Étapes d'entraînement maximum (le modèle s'arrête seul quand il a appris)",
                      200, 3000, DEFAULTS["steps"], step=100, key=f"steps_{key}")
    if st.button(label, type="primary", key=f"train_{key}"):
        start_training_job(chosen, {"steps": steps})
        st.rerun()


show_job_progress()

if not is_trained(chosen):
    n = count_passages(tuple(chosen))
    if n < 30:
        st.error(f"Attention : ces documents ne contiennent que {n} passage(s) de texte "
                 "(certificat, PDF scanné ou image ?). Un LLM a besoin de beaucoup de texte pour "
                 "apprendre : choisissez plutôt un document long (cours, rapport, guide...).")
    st.warning("Le LLM fait main n'est pas encore entraîné sur ces documents. L'entraînement se fait "
               "une seule fois (quelques minutes sur CPU), puis le modèle est enregistré.")
    training_controls("Entraîner le LLM fait main", "first")
    st.stop()

log_file = os.path.join(model_path(chosen), "train_log.json")
log = json.load(open(log_file, encoding="utf-8")) if os.path.exists(log_file) else None
with st.expander("Fiche du modèle (architecture et entraînement)"):
    if log is not None:
        hp = log["hyperparams"]
        c = st.columns(4)
        c[0].metric("Paramètres", f"{log['n_params'] / 1e6:.2f} M")
        c[1].metric("Vocabulaire BPE", int(log["vocab_size"]))
        c[2].metric("Loss finale", log["final_loss"])
        c[3].metric("Entraînement", f"{log['train_seconds']:.0f} s")
        st.markdown(
            f"- **Architecture** : Transformer décodeur style LLaMA codé à la main — {hp['n_layer']} couches, "
            f"{hp['n_head']} têtes d'attention, dimension {hp['d_model']}, RMSNorm, RoPE, SwiGLU\n"
            f"- **Tokenizer** : BPE appris sur les documents ({int(log['vocab_size'])} tokens)\n"
            f"- **Données** : {int(log['n_sentences'])} passages, {int(log['corpus_tokens'])} tokens — "
            f"texte des PDF + questions/réponses fabriquées automatiquement\n"
            f"- **Optimisation** : AdamW, lr {hp['lr']} (warmup + cosinus), batch {hp['batch_size']}, "
            f"{hp.get('steps_done', hp['steps'])} étapes\n"
            f"- **Génération** : libre, token par token (glouton), avec un bonus pour les mots des passages"
        )
        st.line_chart(pd.DataFrame(log["losses"]).set_index("step")["loss"], height=300)
    training_controls("Ré-entraîner", "again")

# ---------------------------------------------------------------------------
# Question / réponse
# ---------------------------------------------------------------------------
c1, c2 = st.columns([5, 1])
query = c1.text_input("Question", placeholder="Ex : quel est le montant total de la facture ?",
                      label_visibility="collapsed", key="maison_q")
go = c2.button("Rechercher", type="primary", use_container_width=True, key="maison_go")

if "maison_history" not in st.session_state:
    st.session_state.maison_history = []

if go and query.strip():
    with st.spinner("Le LLM fait main rédige la réponse..."):
        loc = answer(query, chosen)
    card("Réponse — LLM fait main", loc["answer"],
         f"{loc['seconds']:.2f} s · {loc['n_tokens']} tokens générés · sans clé API, sans Internet", "local")
    st.session_state.maison_history.append({
        "question": query, "réponse LLM fait main": loc["answer"], "temps (s)": loc["seconds"]})

    with st.expander(f"Passages donnés au modèle ({len(loc['passages'])})"):
        for p in loc["passages"]:
            st.markdown(f'<div class="src"><div class="meta">{html.escape(p["doc"])} · page {p["page"]} · '
                        f'BM25 {p["score"]}</div>{html.escape(p["text"])}</div>', unsafe_allow_html=True)

if st.session_state.maison_history:
    st.divider()
    st.markdown("**Historique des questions (pour le rapport)**")
    df = pd.DataFrame(st.session_state.maison_history)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Télécharger en CSV", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="questions_llm_fait_main.csv", mime="text/csv")
