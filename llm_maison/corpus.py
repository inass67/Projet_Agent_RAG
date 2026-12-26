"""
Corpus : lecture des PDF, nettoyage, phrases, passages et BM25 (codé à la main).
Aucune bibliothèque NLP : seulement des expressions régulières.
"""
import math
import os
import re
import unicodedata
from collections import Counter

STOPWORDS_RAW = """
a à au aux avec ce ces cet cette dans de des du elle elles en et est été être il ils je la le les
leur leurs lui ma mais me même mes moi mon ne ni nos notre nous on ou où par pas pour qu que quel
quelle quelles quels qui sa sans se ses si son sont sur ta te tes toi ton tu un une vos votre vous
y d l s n c j m t quoi comment combien pourquoi quand donne donner montre montrer dit dire
document documents information informations concernant concerne parle propos sujet peux peut
faire fait sais dis explique the of and to in is are what who which how does do on for with about
show give me tell avez ai as cela ça celui celle ceux plus moins très bien aussi
cest quest questce jai cetait sagit veut signifie definition definir explique expliquer stp svp
"""


def strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


STOPWORDS = {strip_accents(w) for w in STOPWORDS_RAW.split()}
WORD_RE = re.compile(r"\w+", re.UNICODE)
ELISION_RE = re.compile(r"\b(?:[ldjmnstc]|qu|jusqu|lorsqu|puisqu)['’]", re.IGNORECASE)


def norm_words(text):
    """Mots normalisés (minuscules, sans accents, sans mots-outils)."""
    text = ELISION_RE.sub(" ", text)
    out = []
    for w in WORD_RE.findall(text):
        n = strip_accents(w.lower())
        if n not in STOPWORDS and (len(n) > 1 or n.isdigit()):
            out.append(n)
    return out


def clean_text(text):
    text = text.replace("\u00ad", "").replace("\u2019", "'")
    text = re.sub(r"-\n(\w)", r"\1", text)          # mots coupés en fin de ligne
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def split_sentences(text, max_words=45, min_words=15):
    """Passages courts : phrases regroupées jusqu'à ~min_words mots (une fiche « Nom : … Âge : … »
    reste ensemble) ; une phrase trop longue est coupée en morceaux de max_words mots."""
    # Les retours à la ligne du PDF coupent les phrases : on recolle les lignes,
    # sauf après une ligne qui se termine par une ponctuation forte ou un titre court.
    lines, cur = [], ""
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        cur = (cur + " " + line).strip()
        if re.search(r"[.!?:;]$", line) or len(line.split()) <= 4:
            lines.append(cur)
            cur = ""
    if cur:
        lines.append(cur)
    pieces = []
    for line in lines:
        for s in re.split(r"(?<=[.!?;])\s+", line):
            toks = s.split()
            for i in range(0, len(toks), max_words):
                part = " ".join(toks[i:i + max_words])
                if part:
                    pieces.append(part)
    # regroupe les phrases courtes (titres, champs de formulaire) avec les suivantes
    merged, buf = [], ""
    for p in pieces:
        if buf and len(buf.split()) + len(p.split()) > max_words:
            merged.append(buf)
            buf = ""
        buf = (buf + " " + p).strip() if buf else p
        if len(buf.split()) >= min_words:
            merged.append(buf)
            buf = ""
    if buf:
        if merged and len(merged[-1].split()) + len(buf.split()) <= max_words:
            merged[-1] += " " + buf
        else:
            merged.append(buf)
    return merged


def read_pdf_pages(path):
    """Texte de chaque page d'un PDF. Essaie pdfplumber, puis pypdf, puis pypdfium2."""
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return [(i + 1, p.extract_text() or "") for i, p in enumerate(pdf.pages)]
    except ImportError:
        pass
    try:
        from pypdf import PdfReader
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(PdfReader(path).pages)]
    except ImportError:
        pass
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(path)
    return [(i + 1, pdf[i].get_textpage().get_text_range()) for i in range(len(pdf))]


def load_documents(pdf_paths):
    """Retourne la liste des phrases : {"text", "doc", "page"}."""
    sents = []
    for path in pdf_paths:
        name = os.path.basename(path)
        for page, txt in read_pdf_pages(path):
            for s in split_sentences(clean_text(txt)):
                if len(s.split()) >= 3:
                    sents.append({"text": s, "doc": name, "page": page})
    return sents


class BM25:
    """BM25 Okapi codé à la main."""

    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(t) for t in docs_tokens]
        self.len = [len(t) for t in docs_tokens]
        self.avgdl = (sum(self.len) / len(self.len)) if self.len else 1.0
        df = Counter()
        for t in docs_tokens:
            df.update(set(t))
        n = len(docs_tokens)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, q_tokens):
        q = set(q_tokens)
        out = []
        for tf, dl in zip(self.tf, self.len):
            s = 0.0
            for w in q:
                f = tf.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out
