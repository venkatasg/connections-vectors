# NYT Connections — Embedding Similarity Analysis

Do harder [NYT Connections](https://www.nytimes.com/games/connections) categories have lower semantic similarity among their words? This project investigates that question by computing pairwise cosine similarity between words in each puzzle category across all difficulty levels, using three different word embedding models.

## Approach

Each puzzle category contains 4 words. For every category, all 6 pairwise cosine similarities are computed and grouped by difficulty level (0 = Yellow/easiest, 3 = Purple/hardest).

Three embedding models are compared:

| Script | Model |
|---|---|
| `connections_fasttext.py` | [FastText](https://fasttext.cc/) (`cc.en.300.bin`) |
| `connections_gemma.py` | [Google Embedding Gemma](https://huggingface.co/google/embeddinggemma-300m) (300M) |
| `connections_potion.py` | [Potion](https://huggingface.co/minishlab/potion-base-32M) (`potion-base-32M` via model2vec) |

FastText and Gemma scripts also vary word casing (lowercase, title case, uppercase) to test sensitivity to casing.

## Data

`connections.json` contains all NYT Connections puzzles with their categories and members, sourced from the [nyt-connections-answers](https://github.com/Eyefyre/nyt-connections-answers) dataset.

## Results

Box plots of cosine similarity by difficulty level are saved as PNG files (e.g. `connections_fasttext_lower.png`).

![Potion similarity](connections_potion.png)

## Setup

Dependencies are managed with [uv](https://github.com/astral-sh/uv):

```bash
uv sync
uv run connections_potion.py      # fastest, no GPU needed
uv run connections_fasttext.py    # requires downloading cc.en.300.bin (~4 GB)
uv run connections_gemma.py       # requires GPU or MPS
```
