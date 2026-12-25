# 🎬 CineRAG — Assistant de recommandation culturelle (Projet 4)

Chatbot de recommandation de films **explicable**, basé sur un pipeline **RAG**
(FAISS + embeddings) et un **LLM** (Groq, gpt-oss-120b).
Projet NLP (projet 4) — Master DSSD, ESEN · **Amir Benzarti & Zahia Benkhouja** · encadrant : Dr Riadh Bouslimi

📄 **Rapport complet : [docs/Rapport_CineRAG.pdf](docs/Rapport_CineRAG.pdf)**

- Recommandations personnalisées selon les préférences exprimées et l'historique de likes / dislikes
- Filtres en langage naturel (genre, années, pays, « comme *Inception* », « pas d'horreur »), en français ou en anglais
- Explications **ancrées dans le corpus** : le LLM ne peut citer que les films retrouvés (`[#id]`), et chaque citation est vérifiée
- Profil utilisateur dynamique, mis à jour à chaque 👍 / 👎
- Carte 2D des films (PCA des embeddings), évaluation hors ligne sur de vrais historiques MovieLens

## Architecture

```mermaid
flowchart LR
    U[Message utilisateur] --> P[Analyse de la requête<br/>règles FR/EN + LLM JSON]
    P --> Q[Vecteur requête<br/>texte + films de référence]
    PR[Profil utilisateur<br/>likes − λ·dislikes] --> S
    Q --> F[FAISS top-200]
    F --> FI[Filtres métadonnées<br/>genre · année · pays · déjà vus]
    FI --> S[Score hybride<br/>0.45·sim requête + 0.35·sim profil<br/>+ 0.20·qualité + bonus genre]
    S --> K[Top-5 + raisons]
    K --> C[Contexte RAG]
    C --> L[LLM Groq<br/>réponse citée #id]
    L --> G[Vérification des citations]
    G --> UI[Streamlit / CLI]
    UI -- 👍/👎 --> PR
```

| Module | Rôle |
|---|---|
| `src/cinerag/data.py` | Fusion TMDB 5000 + MovieLens (liens, tags, notes), nettoyage, texte `doc` par film |
| `src/cinerag/embeddings.py` | `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers, FR + EN) ou TF-IDF + SVD (baseline) |
| `src/cinerag/index.py` | Index FAISS `IndexFlatIP` (cosinus sur vecteurs normalisés) |
| `src/cinerag/query_parser.py` | Extraction des filtres (règles FR/EN) fusionnée avec l'extraction JSON du LLM |
| `src/cinerag/profile.py` | Profil dynamique, historique simulé depuis MovieLens |
| `src/cinerag/recommender.py` | Retrieval, filtrage, score hybride, raisons, contexte RAG, journalisation |
| `src/cinerag/llm.py` | Client Groq, prompts, mode hors ligne, contrôle d'ancrage des citations |
| `app.py` / `cli.py` | Interface Streamlit / ligne de commande |
| `scripts/evaluate.py` | Évaluation du classement et du chatbot |

## Prérequis

- Python 3.10+
- Une clé API Groq gratuite : <https://console.groq.com/keys>
- Un compte Kaggle pour télécharger TMDB 5000

## Installation

```bash
git clone <url-du-depot> && cd cinerag
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # puis mettez votre clé dans .env
```

Données :
1. Téléchargez `tmdb_5000_movies.csv` depuis <https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata> et placez-le dans `data/raw/`.
2. MovieLens (`ml-latest-small`) est téléchargé automatiquement à l'étape suivante.

## Exécution

```bash
python scripts/download_data.py    # télécharge MovieLens, vérifie TMDB
python scripts/build_corpus.py     # -> data/processed/movies.pkl
python scripts/build_index.py      # embeddings MiniLM + index FAISS
streamlit run app.py               # interface web
python cli.py --ml-user 42         # ou chat en ligne de commande
```

Évaluation :

```bash
python scripts/evaluate.py ranking --k 10     # HitRate, Precision, Recall, NDCG vs random / popular
python scripts/evaluate.py chatbot            # respect des filtres, hors périmètre, ancrage
python scripts/build_index.py --embedder tfidf && python scripts/evaluate.py ranking   # comparaison d'embeddings
pytest -q                                     # 26 tests unitaires (sans internet ni clé)
```

Les résultats sont écrits dans `docs/results/`, les sessions de chat dans `data/processed/sessions.jsonl`.

## Configuration (`.env`)

| Variable | Défaut | Description |
|---|---|---|
| `GROQ_API_KEY` | — | Clé Groq. Sans clé, l'application fonctionne en mode hors ligne (réponses générées par gabarit) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Modèle Groq ; si le modèle est retiré, l'application en choisit un autre automatiquement |
| `EMBEDDER` | `minilm` | `minilm` ou `tfidf` |
| `EMBED_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | Modèle sentence-transformers |

Les poids du score sont dans `src/cinerag/config.py`.

## Exemples de requêtes

- *A mind-bending science fiction film like Inception*
- *Une comédie romantique française des années 2000*
- *Un film d'animation japonais, pas d'horreur*
- *Recommend me something for tonight* (utilise uniquement le profil)
- *Quelle est la capitale de l'Italie ?* → réponse hors périmètre

## Résultats

| Évaluation | Résultat |
|---|---|
| Chatbot, 12 requêtes de test | 12/12 bien traitées · 100 % des films conformes aux filtres · 100 % des citations ancrées |
| Classement hors ligne, 296 utilisateurs MovieLens | HitRate@10 = 0,24 (hasard 0,017 ; plus populaires 0,34) · couverture 5,2 % (plus populaires 0,75 %) |

Détails dans `docs/results/` et dans le rapport.

## Limites

- Corpus limité aux ~4 800 films de TMDB 5000 (aucun film après 2017)
- Synopsis en anglais : le modèle multilingue rapproche les requêtes françaises, mais moins bien que des textes dans la même langue
- L'historique est simulé à partir de MovieLens ; il n'y a pas de comptes utilisateurs persistants
