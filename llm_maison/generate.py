"""
Réponse à une question avec le LLM fait main (RAG 100 % local).

1. Recherche : BM25 (codé à la main) sur les phrases des documents -> 3 passages.
2. Garde-fou : si les mots importants de la question n'apparaissent pas dans
   les passages -> « Je ne sais pas. » (même règle que le prompt du LLM à clé).
3. Le Mini-LLaMA lit « contexte + question » et écrit la réponse token par token
   (génération libre, avec un léger bonus pour les mots des passages).
4. On ajoute les pages sources.
"""
import json
import os
import time

import torch

from llm_maison.corpus import BM25, norm_words
from llm_maison.model import Config, MiniLlama
from llm_maison.tokenizer import BPE
from llm_maison.train import model_path, encode_example, IDK, N_CTX

_CACHE = {}
GEN = {"max_new": 120, "copy_bonus": 1.5, "repeat_penalty": 1.2, "temperature": 0.0, "min_coverage": 0.5}


def load(pdf_paths):
    d = model_path(pdf_paths)
    key = (d, os.path.getmtime(os.path.join(d, "model.pt")))
    if key not in _CACHE:
        tok = BPE.load(os.path.join(d, "tokenizer.json"))
        ck = torch.load(os.path.join(d, "model.pt"), map_location="cpu", weights_only=True)
        model = MiniLlama(Config(**ck["config"]))
        model.load_state_dict(ck["state"])
        model.eval()
        with open(os.path.join(d, "sentences.json"), encoding="utf-8") as f:
            sents = json.load(f)
        bm25 = BM25([norm_words(s["text"]) for s in sents])
        _CACHE.clear()
        _CACHE[key] = (tok, model, sents, bm25)
    return _CACHE[key]


def retrieve(query, sents, bm25, k=N_CTX):
    q = norm_words(query)
    sc = bm25.scores(q)
    top = sorted(range(len(sc)), key=lambda i: -sc[i])[:k]
    top = [i for i in top if sc[i] > 0]
    # couverture : part (pondérée IDF) des mots de la question présents dans les passages
    found = set()
    for i in top:
        found.update(norm_words(sents[i]["text"]))
    # Si peu de passages contiennent les mots de la question (document court,
    # question vague), on complète avec les passages voisins du meilleur, de la
    # même page : le modèle a ainsi plus de contexte pour choisir sa réponse.
    if top and len(top) < k:
        best = top[0]
        for d in (-1, 1, -2, 2, -3, 3):
            j = best + d
            if len(top) >= k:
                break
            if 0 <= j < len(sents) and j not in top and sents[j]["doc"] == sents[best]["doc"] \
                    and sents[j]["page"] == sents[best]["page"]:
                top.append(j)
    passages = [{**sents[i], "score": round(sc[i], 2)} for i in top]
    # un mot absent de tout le document (faute de frappe, mot familier...) compte peu ;
    # ce sont les mots connus du document qui décident
    unknown = 0.5
    tot = sum(bm25.idf.get(w, unknown) for w in set(q)) or 1.0
    cov = sum(bm25.idf.get(w, unknown) for w in set(q) if w in found) / tot
    return passages, cov


def answer(query, pdf_paths, params=None):
    g = {**GEN, **(params or {})}
    t0 = time.time()
    tok, model, sents, bm25 = load(pdf_paths)
    passages, cov = retrieve(query, sents, bm25)
    res = {"passages": passages, "coverage": round(cov, 2), "n_tokens": 0, "pages": []}
    if not passages or cov < g["min_coverage"]:
        return {**res, "answer": IDK, "seconds": round(time.time() - t0, 2)}

    texts = [p["text"] for p in passages]
    prompt, _ = encode_example(tok, texts, query, None, block_size=model.cfg.block_size - g["max_new"])
    v = tok.vocab
    banned = [v[t] for t in ("<pad>", "<unk>", "<s>", "<ctx>", "<sep>", "<question>", "<reponse>")]
    copy_ids = [i for t in texts for i in tok.encode(t)]
    out = model.generate(prompt, max_new=g["max_new"], eos_id=v["</s>"], banned=banned,
                         copy_ids=copy_ids, copy_bonus=g["copy_bonus"],
                         repeat_penalty=g["repeat_penalty"], temperature=g["temperature"])
    text = tok.decode(out).strip() or IDK
    pages = []
    if "je ne sais pas" not in text.lower():
        # page(s) des passages qui partagent le plus de mots avec la réponse générée
        aw = set(norm_words(text))
        best = max(passages, key=lambda p: len(aw & set(norm_words(p["text"]))) / (1 + len(aw)))
        pages = [(best["doc"], best["page"])]
        text = f"{text} (page {best['page']})"
    return {**res, "answer": text, "n_tokens": len(out), "pages": pages,
            "seconds": round(time.time() - t0, 2)}
