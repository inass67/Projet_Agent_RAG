"""
Transformer décodeur style LLaMA, codé à la main.

Différences avec un GPT-2 classique (choix modernes, comme LLaMA / Mistral) :
- RMSNorm au lieu de LayerNorm
- RoPE (Rotary Position Embedding) : la position est injectée en faisant
  « tourner » les vecteurs Q et K, au lieu d'un embedding de position appris
- MLP SwiGLU : (SiLU(x W1) * x W3) W2

Chaque brique est écrite explicitement avec des tenseurs PyTorch :
aucune couche toute faite (nn.Transformer, nn.MultiheadAttention, LayerNorm…).
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 1200
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 192
    dropout: float = 0.1

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    """x / sqrt(moyenne(x²) + eps) * gamma"""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.gamma


def rope_tables(head_dim, max_len, base=10000.0):
    """Angles de rotation : position * fréquence (une fréquence par paire de dimensions)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_len).float(), inv_freq)       # (T, head_dim/2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    """Fait tourner chaque paire (x1, x2) d'un angle dépendant de la position."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    T = x.size(-2)
    c, s = cos[:T], sin[:T]
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)


class Attention(nn.Module):
    """Attention causale multi-têtes : softmax(Q Kᵀ / √d + masque) V"""

    def __init__(self, cfg):
        super().__init__()
        self.h = cfg.n_head
        self.hd = cfg.d_model // cfg.n_head
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        causal = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("causal", causal, persistent=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.h, self.hd).transpose(1, 2)   # (B, h, T, hd)
        k = self.wk(x).view(B, T, self.h, self.hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.h, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)       # (B, h, T, T)
        scores = scores.masked_fill(~self.causal[:T, :T], float("-inf"))
        weights = self.drop(torch.softmax(scores, dim=-1))
        out = (weights @ v).transpose(1, 2).reshape(B, T, C)           # concatène les têtes
        return self.drop(self.wo(out))


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = int(8 * cfg.d_model / 3)
        self.w1 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w3 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1, self.attn = RMSNorm(cfg.d_model), Attention(cfg)
        self.n2, self.ffn = RMSNorm(cfg.d_model), SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        return x + self.ffn(self.n2(x))


class MiniLlama(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = RMSNorm(cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.out.weight = self.emb.weight          # poids partagés entrée / sortie
        cos, sin = rope_tables(cfg.d_model // cfg.n_head, cfg.block_size)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        for name, p in self.named_parameters():
            if p.dim() >= 2:
                std = 0.02 / math.sqrt(2 * cfg.n_layer) if name.endswith(("wo.weight", "w2.weight")) else 0.02
                nn.init.normal_(p, 0.0, std)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, self.cos, self.sin)
        logits = self.out(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, prompt_ids, max_new=60, eos_id=None, banned=(), copy_ids=None,
                 copy_bonus=0.0, repeat_penalty=1.3, no_repeat_ngram=4, temperature=0.0, top_k=20):
        """Génération libre, token par token (le modèle n'est PAS obligé de recopier).
        - copy_bonus : petit bonus pour les tokens présents dans les passages (ancrage)
        - repeat_penalty / no_repeat_ngram : évitent les boucles « le le le … »
        - temperature 0 = glouton (déterministe), sinon échantillonnage top-k
        """
        self.eval()
        ids = list(prompt_ids)
        start = len(ids)
        copy_mask = None
        if copy_ids:
            copy_mask = torch.zeros(self.cfg.vocab_size)
            copy_mask[sorted(set(copy_ids))] = 1.0
        for _ in range(max_new):
            ctx = torch.tensor([ids[-self.cfg.block_size:]])
            logits = self(ctx)[0][0, -1].clone()
            if copy_mask is not None:
                logits += copy_bonus * copy_mask
            gen = ids[start:]
            for t in set(gen):
                logits[t] = logits[t] / repeat_penalty if logits[t] > 0 else logits[t] * repeat_penalty
            if no_repeat_ngram and len(gen) >= no_repeat_ngram - 1:
                prefix = tuple(gen[-(no_repeat_ngram - 1):])
                for i in range(len(gen) - no_repeat_ngram + 1):
                    if tuple(gen[i:i + no_repeat_ngram - 1]) == prefix:
                        logits[gen[i + no_repeat_ngram - 1]] = float("-inf")
            for t in banned:
                logits[t] = float("-inf")
            if temperature and temperature > 0:
                logits = logits / temperature
                v, _ = torch.topk(logits, min(top_k, logits.numel()))
                logits[logits < v[-1]] = float("-inf")
                nxt = int(torch.multinomial(torch.softmax(logits, -1), 1))
            else:
                nxt = int(torch.argmax(logits))
            if nxt == eos_id:
                break
            ids.append(nxt)
        return ids[start:]
