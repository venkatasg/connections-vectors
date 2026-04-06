import itertools
import json
import warnings

import emoji
import fasttext
import fasttext.util
import ipdb
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import cosine
from tqdm import tqdm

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

# Download and load fasttext model (this may take time and disk space)
print("Loading FastText model...")
fasttext.util.download_model("en", if_exists="ignore")
ft = fasttext.load_model("cc.en.300.bin")

# Load connections data
print("Reading connections.json...")
with open("connections.json", "r") as f:
    data = json.load(f)

for word_type in ["lower", "title", "upper"]:
    results = []

    print("Calculating similarities...")
    for puzzle in tqdm(data):
        if "answers" not in puzzle:
            continue
        for category in puzzle["answers"]:
            level = category["level"]
            words = category["members"]

            # Convert emoji to their equivalent unicode English
            words = [emoji.demojize(w)[1:-1] if emoji.is_emoji(w) else w for w in words]

            if word_type == "lower":
                words = [w.lower() for w in words]
            elif word_type == "title":
                words = [w.title() for w in words]
            else:
                pass

            # Skip if data missing or empty
            if all(w.strip() == "" for w in words):
                continue

            # Get embeddings for each word (using lowercase for better matching)
            embeddings = [ft.get_word_vector(w) for w in words]

            # Calculate pairwise cosine similarity for all 6 pairs
            for i, j in itertools.combinations(range(len(words)), 2):
                try:
                    sim = 1 - cosine(embeddings[i], embeddings[j])
                except RuntimeWarning:
                    ipdb.set_trace()
                results.append({"level": level, "similarity": sim})

    df = pd.DataFrame(results)

    # Connections palette
    connections_palette = {
        0: "#f9df6d",  # Yellow
        1: "#a0c35a",  # Green
        2: "#b0c4ef",  # Blue
        3: "#ba81c5",  # Purple
    }

    # # Plotting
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
    plt.title("Cosine Similarity (FastText) among words within Connections Categories")
    plt.ylabel(None)
    ax.set_xlim(-0.2, 1.0)
    ax.set_yticklabels([])
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.savefig(f"connections_fasttext_{word_type}.png")
    ax.clear()
