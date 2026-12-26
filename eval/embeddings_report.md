# Comparaison des modèles d'embedding (2026-12-12T10:54:28)

- Passages : 4 — Questions : 4

| Modèle | Recall@1 | Recall@3 | Recall@5 | Precision@5 | MRR | Dimension | ms / passage |
|---|---|---|---|---|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 | 100.00% | 100.00% | 100.00% | 80.00% | 1.000 | 384 | 1099.34 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | 100.00% | 100.00% | 100.00% | 80.00% | 1.000 | 384 | 3833.08 |
| intfloat/multilingual-e5-small | 100.00% | 100.00% | 100.00% | 80.00% | 1.000 | 384 | 697.15 |

**Modèle recommandé : `intfloat/multilingual-e5-small`**
