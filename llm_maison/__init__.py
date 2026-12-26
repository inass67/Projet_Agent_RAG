"""
LLM « FAIT MAIN » — construit de A à Z, sans clé API, sans Internet,
sans aucun modèle pré-entraîné téléchargé.

    corpus.py     lecture des PDF, nettoyage, découpage en phrases, BM25 codé à la main
    tokenizer.py  tokenizer BPE codé à la main, appris sur les documents
    model.py      Transformer décodeur style LLaMA codé à la main
                  (RMSNorm, RoPE, attention causale multi-têtes, SwiGLU)
    train.py      fabrication des données (texte + questions/réponses synthétiques)
                  et boucle d'entraînement (AdamW, warmup + cosinus)
    generate.py   RAG local : recherche des passages + génération libre token par token
    api_llm.py    appel du LLM à clé (Gemini / OpenAI) pour la comparaison côte à côte

Seule dépendance de calcul : PyTorch (tenseurs + autograd). Aucune couche
« toute faite » de type nn.Transformer ou nn.MultiheadAttention n'est utilisée.
"""
