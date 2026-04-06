import itertools
import json
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from scipy.spatial.distance import cosine
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

# Step 1: Tell Python to treat RuntimeWarnings as Errors
warnings.filterwarnings("error", category=RuntimeWarning)

sns.set(
    style="darkgrid",
    context="notebook",
    rc={"figure.figsize": (15, 20)},
    font_scale=2.5,
    font="Concourse 3",
)

plt.rcParams["font.family"] = "Concourse 3"

# minishlab/potion-base-32M
model_id = "google/embeddinggemma-300m"

print(f"Loading {model_id} model...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
# Load model in half precision if GPU is available
device = "cuda" if torch.cuda.is_available() else "mps"
model = AutoModel.from_pretrained(
    model_id, dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)
model.eval()


def get_embedding(text):
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    # Mean pooling of the last hidden state
    embeddings = outputs.last_hidden_state.mean(dim=1)
    return embeddings.squeeze().cpu().numpy()


def get_embeddings_batch(texts, batch_size=64):
    all_embeddings = {}
    texts = list(set(texts))  # deduplicate

    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        # Use attention mask for proper mean pooling (ignores padding tokens)
        attention_mask = inputs["attention_mask"].unsqueeze(-1)
        hidden_states = outputs.last_hidden_state
        summed = (hidden_states * attention_mask).sum(dim=1)
        counts = attention_mask.sum(dim=1).clamp(min=1e-9)
        embeddings = (summed / counts).cpu().numpy()

        for text, emb in zip(batch_texts, embeddings):
            all_embeddings[text] = emb

    return all_embeddings


# Load connections data
print("Reading connections.json...")
with open("connections.json", "r") as f:
    data = json.load(f)

for word_type in ["lower", "title", "upper"]:
    results = []
    embedding_cache = {}

    # Collect all unique words upfront
    all_words = set()
    for pid, puzzle in enumerate(data):
        if "answers" not in puzzle:
            continue
        for category in puzzle["answers"]:
            if word_type == "lower":
                words = [w.lower() for w in category["members"]]
            elif word_type == "title":
                words = [w.title() for w in category["members"]]
            else:
                words = category["members"]
            all_words.update(w for w in words)
    # Single batched embedding pass
    print("Computing embeddings...")
    embedding_cache = get_embeddings_batch(list(all_words), batch_size=64)

    print("Calculating similarities...")
    # Processing a subset if the data is very large to save time,
    # but here we iterate through all by default.
    for i, puzzle in enumerate(data):
        if "answers" not in puzzle:
            continue
        for j, category in enumerate(puzzle["answers"]):
            level = category["level"]
            if word_type == "lower":
                words = [w.lower() for w in category["members"]]
            elif word_type == "title":
                words = [w.title() for w in category["members"]]
            else:
                words = category["members"]
            word_embeddings = [embedding_cache[w] for w in words]

            for i, j in itertools.combinations(range(len(words)), 2):
                sim = 1 - cosine(word_embeddings[i], word_embeddings[j])
                results.append({"level": level, "similarity": sim})

    df = pd.DataFrame(results)

    # Connections palette
    connections_palette = {
        0: "#f9df6d",  # Yellow
        1: "#a0c35a",  # Green
        2: "#b0c4ef",  # Blue
        3: "#ba81c5",  # Purple
    }

    # Plotting
    ax = sns.boxplot(
        y="level",
        x="similarity",
        hue="level",
        order=[3, 2, 1, 0],
        data=df,
        palette=connections_palette,
        legend=False,
        orient="h",
        showcaps=False,
        linewidth=2.5,
        flierprops={
            "marker": "o",
            "markersize": 5,
            "alpha": 0.5,
            "markeredgewidth": 0,
            "markerfacecolor": "#404040",
        },
        medianprops={"color": "#404040"},
        boxprops={"edgecolor": "#404040"},
    )
    labels = {3: "Purple", 2: "Blue", 1: "Green", 0: "Yellow"}
    for i, level in enumerate([3, 2, 1, 0]):
        ax.text(-0.32, i, labels[level], va="center", ha="left")
    sns.despine(ax=ax, left=True, bottom=False)
    plt.title("Cosine Similarity among words within Connections Categories")
    plt.ylabel(None)
    ax.set_xlim(0.0, 1.0)
    ax.set_yticklabels([])
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.savefig(f"connections_gemma_{word_type}.png")
    ax.clear()
