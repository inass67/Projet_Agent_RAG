"""
Entraînement du LLM fait main sur les PDF choisis.

    python -m llm_maison.train chemin/vers/doc1.pdf chemin/vers/doc2.pdf --steps 1500

(ou bouton « Entraîner » dans la fenêtre Streamlit)

Données d'entraînement fabriquées automatiquement à partir des documents :
1) Modèle de langue : prédire le mot (token) suivant dans le texte des PDF.
2) Questions / réponses synthétiques : on prend une phrase du document, on en tire
   une question à partir de ses mots rares (IDF élevé), on la cache parmi d'autres
   phrases dans le contexte, et le modèle doit écrire la phrase qui répond.
   8 % des exemples n'ont pas la réponse dans le contexte -> « Je ne sais pas. »

Format (identique à l'entraînement et à l'utilisation) :
    <s><ctx> passage <sep> passage <sep> passage <question> question <reponse> réponse </s>
"""
import argparse
import hashlib
import json
import math
import os
import random
import time

import torch

from llm_maison.corpus import load_documents, norm_words, BM25, WORD_RE
from llm_maison.tokenizer import BPE
from llm_maison.model import Config, MiniLlama

CACHE_DIR = "llm_maison_cache"
IDK = "Je ne sais pas."
N_CTX = 3
TEMPLATES = [
    "Que dit le document sur {k} ?", "Quel est {k} ?", "Quelle est {k} ?", "Quels sont {k} ?",
    "Donne-moi les informations sur {k}.", "Parle-moi de {k}.", "{k} ?", "Qu'est-ce que {k} ?",
    "Peux-tu m'expliquer {k} ?", "Que sais-tu de {k} ?", "Résume ce qui concerne {k}.",
    "What does the document say about {k}?",
]
DEFAULTS = {
    "vocab_size": 1200, "block_size": 320, "n_layer": 4, "n_head": 4, "d_model": 192,
    "dropout": 0.1, "steps": 600, "batch_size": 16, "lr": 1.5e-3, "min_lr": 1e-4,
    "warmup": 100, "weight_decay": 0.05, "qa_ratio": 0.75, "seed": 7,
    "target_loss": 0.03,   # arrêt anticipé : le modèle a fini d'apprendre le document
    "min_steps": 200,
}


def corpus_id(pdf_paths):
    h = hashlib.md5()
    for p in sorted(pdf_paths):
        h.update(os.path.basename(p).encode())
        h.update(str(os.path.getsize(p)).encode())
    return h.hexdigest()[:12]


def model_path(pdf_paths):
    return os.path.join(CACHE_DIR, corpus_id(pdf_paths))


def is_trained(pdf_paths):
    d = model_path(pdf_paths)
    return all(os.path.exists(os.path.join(d, f)) for f in ("model.pt", "tokenizer.json", "sentences.json"))


def encode_example(tok, passages, question, answer=None, block_size=256, max_answer=120):
    """-> (ids, début_de_la_réponse). Le contexte est raccourci si besoin."""
    v = tok.vocab
    q = tok.encode(question)[:40]
    a = (tok.encode(answer)[:max_answer] + [v["</s>"]]) if answer is not None else []
    budget = block_size - len(q) - len(a) - 4
    ctx = []
    for i, p in enumerate(passages):
        piece = ([v["<sep>"]] if i else []) + tok.encode(p)
        ctx += piece[:max(0, budget - len(ctx))]
    prompt = [v["<s>"], v["<ctx>"]] + ctx + [v["<question>"]] + q + [v["<reponse>"]]
    return prompt + a, len(prompt)


class QAFactory:
    """Fabrique des exemples question/réponse à partir des phrases du document."""

    def __init__(self, sentences, seed):
        self.rng = random.Random(seed)
        self.sents = [s["text"] for s in sentences]
        self.toks = [norm_words(s) for s in self.sents]
        self.bm25 = BM25(self.toks)
        n = len(self.sents)
        df = {}
        for t in self.toks:
            for w in set(t):
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(n / f) for w, f in df.items()}

    def question_for(self, i):
        raw = [w for w in WORD_RE.findall(self.sents[i])]
        cand, seen = [], set()
        for w in raw:
            n = norm_words(w)
            if n and n[0] in self.idf and n[0] not in seen:
                seen.add(n[0])
                cand.append((self.idf[n[0]] + self.rng.random(), w))
        if not cand:
            return None
        cand.sort(reverse=True)
        kws = [w for _, w in cand[:self.rng.choice([1, 2, 2, 3])]]
        pos = {w: j for j, w in enumerate(raw)}
        kws.sort(key=lambda w: pos.get(w, 0))
        k = " ".join(kws)
        if self.rng.random() < 0.3:
            k = k.lower()
        return self.rng.choice(TEMPLATES).format(k=k)

    def distractors(self, i, k):
        """Phrases voisines + phrases qui partagent des mots (exemples difficiles)."""
        scores = self.bm25.scores(self.toks[i])
        close = sorted(range(len(scores)), key=lambda j: -scores[j])[1:8]
        pool = close + [self.rng.randrange(len(self.sents)) for _ in range(4)]
        out = [j for j in dict.fromkeys(pool) if j != i]
        self.rng.shuffle(out)
        return out[:k]

    def sample(self):
        i = self.rng.randrange(len(self.sents))
        q = self.question_for(i)
        if q is None:
            return None
        others = self.distractors(i, N_CTX)
        if self.rng.random() < 0.08:                       # réponse absente du contexte
            ctx = [self.sents[j] for j in others]
            return (ctx, q, IDK) if ctx else None
        ctx = [self.sents[j] for j in others[:N_CTX - 1]]
        # À l'utilisation, la recherche BM25 met le passage le plus pertinent en premier :
        # on reproduit cette habitude dans 50 % des exemples, sinon position au hasard.
        pos = 0 if self.rng.random() < 0.5 else self.rng.randrange(len(ctx) + 1)
        ctx.insert(pos, self.sents[i])
        return ctx, q, self.sents[i]


# ---------------------------------------------------------------------------
# Entraînement en arrière-plan : Streamlit relance la page à chaque clic ;
# un thread séparé permet à l'entraînement de continuer sans redémarrer.
# ---------------------------------------------------------------------------
import threading

JOBS = {}            # corpus_id -> {"running", "frac", "msg", "error", "log"}
_JOBS_LOCK = threading.Lock()


def start_training_job(pdf_paths, overrides=None):
    """Lance l'entraînement dans un thread (une seule fois par corpus). Retourne l'état du job."""
    cid = corpus_id(pdf_paths)
    with _JOBS_LOCK:
        job = JOBS.get(cid)
        if job and job["running"]:
            return job
        job = {"running": True, "frac": 0.0, "msg": "Démarrage...", "error": None, "log": None}
        JOBS[cid] = job

    def progress(frac, msg):
        job["frac"], job["msg"] = frac, msg

    def run():
        try:
            job["log"] = train(list(pdf_paths), overrides, progress=progress)
        except Exception as e:     # affiché dans la page
            job["error"] = str(e)
        finally:
            job["running"] = False

    threading.Thread(target=run, daemon=True).start()
    return job


def get_job(pdf_paths):
    return JOBS.get(corpus_id(pdf_paths))


def lr_at(step, p):
    if step < p["warmup"]:
        return p["lr"] * (step + 1) / p["warmup"]
    r = min(1.0, (step - p["warmup"]) / max(1, p["steps"] - p["warmup"]))
    return p["min_lr"] + 0.5 * (p["lr"] - p["min_lr"]) * (1 + math.cos(math.pi * r))


def train(pdf_paths, overrides=None, progress=None, log_every=50):
    p = {**DEFAULTS, **(overrides or {})}
    rng = random.Random(p["seed"])
    torch.manual_seed(p["seed"])
    t0 = time.time()

    def say(frac, msg):
        print(f"[llm_maison] {msg}")
        if progress:
            progress(min(1.0, frac), msg)

    say(0.01, "Lecture des PDF...")
    sentences = load_documents(pdf_paths)
    if len(sentences) < 5:
        raise ValueError("Pas assez de texte dans les PDF (PDF scanné ?) pour entraîner le modèle.")

    say(0.03, f"{len(sentences)} phrases. Apprentissage du tokenizer BPE...")
    texts = [s["text"] for s in sentences]
    tok = BPE().train(texts + [t.replace("{k}", "") for t in TEMPLATES] + [IDK] * 5,
                      vocab_size=p["vocab_size"])
    stream = []
    for t in texts:
        stream += tok.encode(t)
    stream = [tok.vocab["<s>"]] + stream + [tok.vocab["</s>"]]
    say(0.08, f"Tokenizer : {len(tok)} tokens ; corpus : {len(stream)} tokens")

    cfg = Config(vocab_size=len(tok), block_size=p["block_size"], n_layer=p["n_layer"],
                 n_head=p["n_head"], d_model=p["d_model"], dropout=p["dropout"])
    model = MiniLlama(cfg)
    say(0.1, f"Mini-LLaMA créé : {model.n_params() / 1e6:.2f} M paramètres")

    qa = QAFactory(sentences, p["seed"])
    decay = [w for w in model.parameters() if w.dim() >= 2]
    other = [w for w in model.parameters() if w.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": p["weight_decay"]},
                             {"params": other, "weight_decay": 0.0}], lr=p["lr"], betas=(0.9, 0.95))
    T, pad = p["block_size"], tok.vocab["<pad>"]
    losses, smooth = [], None
    model.train()
    for step in range(p["steps"]):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, p)
        xs, ys = [], []
        for _ in range(p["batch_size"]):
            ex = None
            if rng.random() < p["qa_ratio"]:
                while ex is None:
                    ex = qa.sample()
                ids, a0 = encode_example(tok, *ex, block_size=T + 1)
                x, y = ids[:-1], [-100] * (a0 - 1) + ids[a0:]     # perte seulement sur la réponse
            else:
                s = rng.randrange(max(1, len(stream) - T - 1))
                chunk = stream[s:s + T + 1]
                x, y = chunk[:-1], chunk[1:]
            x, y = x[:T], y[:T]
            xs.append(x + [pad] * (T - len(x)))
            ys.append(y + [-100] * (T - len(y)))
        _, loss = model(torch.tensor(xs), torch.tensor(ys))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        smooth = loss.item() if smooth is None else 0.95 * smooth + 0.05 * loss.item()
        if step % log_every == 0 or step == p["steps"] - 1:
            losses.append({"step": step + 1, "loss": round(smooth, 4)})
            say(0.1 + 0.88 * (step + 1) / p["steps"],
                f"Étape {step + 1}/{p['steps']} — loss {smooth:.3f} — {time.time() - t0:.0f} s")
        if step + 1 >= p["min_steps"] and smooth < p["target_loss"]:
            losses.append({"step": step + 1, "loss": round(smooth, 4)})
            say(0.98, f"Arrêt anticipé à l'étape {step + 1} : loss {smooth:.3f} < {p['target_loss']} "
                      "(le modèle a appris le document)")
            p["steps_done"] = step + 1
            break

    p.setdefault("steps_done", p["steps"])
    out = model_path(pdf_paths)
    os.makedirs(out, exist_ok=True)
    tok.save(os.path.join(out, "tokenizer.json"))
    torch.save({"config": cfg.to_dict(), "state": model.state_dict()}, os.path.join(out, "model.pt"))
    with open(os.path.join(out, "sentences.json"), "w", encoding="utf-8") as f:
        json.dump(sentences, f, ensure_ascii=False)
    log = {"documents": [os.path.basename(x) for x in pdf_paths], "hyperparams": p,
           "n_params": model.n_params(), "vocab_size": len(tok), "n_sentences": len(sentences),
           "corpus_tokens": len(stream), "final_loss": losses[-1]["loss"],
           "train_seconds": round(time.time() - t0, 1), "losses": losses}
    with open(os.path.join(out, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    say(1.0, f"Terminé en {log['train_seconds']} s, loss finale {log['final_loss']}")
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Entraîne le LLM fait main sur des PDF")
    ap.add_argument("pdfs", nargs="+")
    ap.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    a = ap.parse_args()
    train(a.pdfs, {"steps": a.steps})
