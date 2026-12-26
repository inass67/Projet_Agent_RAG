# Fenêtre « LLM fait main » (sans clé API)

Demande de l'encadrant : une **deuxième fenêtre**, comparable à la fenêtre existante (LLM
accessible par clé API), mais avec un **LLM construit entièrement à la main, de A à Z** :
pas de clé, pas d'Internet, pas de modèle pré-entraîné téléchargé.

Rien n'est modifié dans le projet existant : on **ajoute** seulement ces fichiers.

```
pages/9_LLM_fait_main.py      la nouvelle fenêtre (Streamlit l'ajoute au menu de gauche)
llm_maison/
    corpus.py                 lecture des PDF, découpage en passages, BM25 codé à la main
    tokenizer.py              tokenizer BPE codé à la main
    model.py                  Transformer style LLaMA codé à la main (RMSNorm, RoPE, SwiGLU)
    train.py                  données d'entraînement + boucle d'entraînement
    generate.py               recherche des passages + génération libre token par token
    api_llm.py                appel du LLM à clé, uniquement pour la comparaison
README_LLM_FAIT_MAIN.md       ce fichier
```

## Installation (2 minutes)

1. Copier le dossier `llm_maison` et le fichier `pages/9_LLM_fait_main.py` **à la racine du
   projet** (le dossier qui contient `app.py`). Si le dossier `pages` n'existe pas, le créer.
2. Dans le terminal, avec le `.venv` activé :
   ```
   pip install torch pdfplumber
   ```
   (souvent déjà installés avec sentence-transformers ; la commande ne fait rien dans ce cas)
3. Lancer comme d'habitude : `python -m streamlit run app.py`
4. Dans le menu de gauche, cliquer sur **LLM fait main**.

## Utilisation

1. Choisir le(s) PDF à interroger (la fenêtre trouve les PDF du projet ; on peut aussi en
   ajouter un depuis la barre latérale).
2. Première fois seulement : **Entraîner le LLM fait main** (environ 5 à 10 minutes sur CPU
   au maximum ; il s'arrête tout seul quand la loss passe sous 0,03). Le modèle est enregistré dans `llm_maison_cache/`.
3. Poser une question. Avec **Comparer avec le LLM à clé API**, les deux réponses s'affichent
   côte à côte (mêmes passages), avec le temps de réponse et un pourcentage de ressemblance.
   Le tableau des comparaisons se télécharge en CSV pour le rapport.

Le LLM à clé lit `config.yaml` (section `llm` : `provider`, `model`, `api_key_env`) ; sinon il
utilise Gemini avec la variable `GOOGLE_API_KEY`.

## Comment marche le LLM fait main

1. **Lecture** : texte des PDF, recollage des lignes, découpage en passages de 15 à 45 mots.
2. **Tokenizer BPE** : on part des caractères et on fusionne les paires les plus fréquentes
   jusqu'à ~1200 tokens. Vocabulaire appris uniquement sur les documents.
3. **Modèle** : Transformer décodeur style LLaMA, ≈ 2 M de paramètres :
   embedding → 4 blocs [RMSNorm → attention causale multi-têtes avec RoPE → résiduel →
   RMSNorm → MLP SwiGLU → résiduel] → RMSNorm → projection vers le vocabulaire.
   L'attention est écrite explicitement : `softmax(Q·Kᵀ/√d + masque causal)·V`.
4. **Données** : aucune donnée annotée, on les fabrique :
   - modèle de langue (prédire le token suivant dans le texte des PDF) ;
   - questions/réponses synthétiques : une question construite avec les mots rares d'un
     passage, ce passage caché parmi d'autres dans le contexte, et le modèle doit l'écrire ;
     8 % des exemples n'ont pas la réponse → « Je ne sais pas. ».
   Format : `<s><ctx> passage <sep> passage <sep> passage <question> … <reponse> … </s>`
5. **Entraînement** : AdamW, warmup puis décroissance cosinus, gradient clipping, perte
   d'entropie croisée. Courbe de loss affichée dans la fenêtre.
6. **Réponse** : BM25 (codé à la main) choisit 3 passages ; si les mots importants de la
   question n'y sont pas → « Je ne sais pas. » ; sinon le modèle **génère librement** la
   réponse token par token (glouton, léger bonus pour les mots des passages, anti-répétition).

## Comparaison avec la fenêtre à clé

| | LLM à clé API | LLM fait main |
|---|---|---|
| Clé / Internet | obligatoires | aucun |
| Paramètres | milliards | ≈ 2 millions |
| Entraînement | fait par le fournisseur, sur Internet | fait par nous, sur nos PDF, en quelques minutes |
| Tokenizer | celui du fournisseur | BPE appris sur les PDF |
| Réponses | reformule et synthétise | reprend surtout les phrases du document ; peut parfois se tromper de passage ou écrire un mot bizarre |

Il est normal que les réponses soient moins bonnes que celles du LLM à clé : modèle environ
1000 fois plus petit, entraîné quelques minutes sur quelques documents. L'intérêt est de
montrer qu'on maîtrise chaque brique d'un LLM.

Pistes d'amélioration : plus d'étapes, modèle plus grand (`n_layer`, `d_model` dans
`llm_maison/train.py`), GPU, vraies paires question/réponse annotées.
