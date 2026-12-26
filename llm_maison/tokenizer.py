"""
Tokenizer BPE (Byte-Pair Encoding) codé à la main.

1. Chaque mot est découpé en caractères ; « Ġ » marque le début d'un mot.
2. On compte les paires de symboles voisins dans tout le corpus.
3. On fusionne la paire la plus fréquente -> nouveau token. On recommence.
Le vocabulaire est appris uniquement sur les documents de l'utilisateur.
"""
import json
import re
from collections import Counter, defaultdict

SPECIALS = ["<pad>", "<unk>", "<s>", "</s>", "<ctx>", "<sep>", "<question>", "<reponse>"]
SPACE = "Ġ"
PIECE_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
ALWAYS = ("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
          "àâäéèêëîïôöùûüçÀÂÉÈÊÎÔÙÛÇ'\"-.,;:!?()/%€@&+=_")


def pre_tokenize(text):
    out = []
    for m in re.finditer(r"\S+", text):
        for j, p in enumerate(PIECE_RE.findall(m.group())):
            out.append(SPACE + p if j == 0 else p)
    return out


def _initial_split(word):
    if word.startswith(SPACE) and len(word) > 1:
        return [SPACE + word[1]] + list(word[2:])
    return list(word)


class BPE:
    def __init__(self):
        self.merges, self.vocab, self.inv = [], {}, {}
        self.ranks, self.cache = {}, {}

    def train(self, texts, vocab_size=1200, min_freq=2):
        freq = Counter()
        for t in texts:
            freq.update(pre_tokenize(t))
        words = {w: _initial_split(w) for w in freq}
        symbols = set()
        for s in words.values():
            symbols.update(s)
        for c in ALWAYS:
            symbols.update([c, SPACE + c])
        base = SPECIALS + sorted(symbols)

        # comptage incrémental des paires (beaucoup plus rapide qu'un recomptage complet)
        pairs = Counter()
        where = defaultdict(set)
        for w, s in words.items():
            for a, b in zip(s, s[1:]):
                pairs[(a, b)] += freq[w]
                where[(a, b)].add(w)

        while len(base) + len(self.merges) < vocab_size and pairs:
            best, f = max(pairs.items(), key=lambda kv: kv[1])
            if f < min_freq:
                break
            self.merges.append(best)
            new_sym = best[0] + best[1]
            for w in list(where.pop(best, ())):
                s = words[w]
                for a, b in zip(s, s[1:]):          # retire les anciennes paires du mot
                    pairs[(a, b)] -= freq[w]
                    if pairs[(a, b)] <= 0:
                        del pairs[(a, b)]
                i, ns = 0, []
                while i < len(s):
                    if i + 1 < len(s) and (s[i], s[i + 1]) == best:
                        ns.append(new_sym)
                        i += 2
                    else:
                        ns.append(s[i])
                        i += 1
                words[w] = ns
                for a, b in zip(ns, ns[1:]):        # ajoute les nouvelles paires
                    pairs[(a, b)] += freq[w]
                    where[(a, b)].add(w)
        tokens = list(dict.fromkeys(base + [a + b for a, b in self.merges]))
        self._set_vocab(tokens)
        return self

    def _set_vocab(self, tokens):
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.inv = {i: t for t, i in self.vocab.items()}
        self.ranks = {tuple(p): i for i, p in enumerate(self.merges)}
        self.cache = {}

    def _encode_word(self, w):
        if w in self.cache:
            return self.cache[w]
        s = _initial_split(w)
        while len(s) > 1:
            cands = [(self.ranks.get((a, b), 10 ** 9), i) for i, (a, b) in enumerate(zip(s, s[1:]))]
            r, i = min(cands)
            if r == 10 ** 9:
                break
            s = s[:i] + [s[i] + s[i + 1]] + s[i + 2:]
        unk = self.vocab["<unk>"]
        ids = []
        for sym in s:
            if sym in self.vocab:
                ids.append(self.vocab[sym])
            else:  # symbole inconnu : on retombe sur les caractères
                ids.extend(self.vocab.get(c, unk) for c in sym)
        self.cache[w] = ids
        return ids

    def encode(self, text):
        ids = []
        for w in pre_tokenize(text):
            ids += self._encode_word(w)
        return ids

    def decode(self, ids):
        toks = [self.inv.get(int(i), "") for i in ids]
        text = "".join(t for t in toks if t not in SPECIALS).replace(SPACE, " ").strip()
        text = re.sub(r"\s+([,.;:!?)\]%])", r"\1", text)
        text = re.sub(r"([(\[])\s+", r"\1", text)
        text = re.sub(r"\s*'\s*", "'", text)
        return text

    def __len__(self):
        return len(self.vocab)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": self.merges, "tokens": [self.inv[i] for i in range(len(self.inv))]},
                      f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        t = cls()
        t.merges = [tuple(m) for m in d["merges"]]
        t._set_vocab(d["tokens"])
        return t
