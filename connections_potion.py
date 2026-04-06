import itertools
import json
import warnings

import emoji
import ipdb
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from model2vec import StaticModel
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

model_id = "minishlab/potion-base-32M"
model = StaticModel.from_pretrained("minishlab/potion-base-32M")

# Load connections data
print("Reading connections.json...")
with open("connections.json", "r") as f:
    data = json.load(f)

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

        # Skip if data missing or empty
        if all(w.strip() == "" for w in words):
            continue

        # Get embeddings for each word (using lowercase for better matching)
        embeddings = model.encode(words)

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
    ax.text(-0.42, i, labels[level], va="center", ha="left")
sns.despine(ax=ax, left=True, bottom=False)
plt.title("Cosine Similarity among words within Connections Categories")
plt.ylabel(None)
ax.set_xlim(-0.3, 1.0)
ax.set_yticklabels([])
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.savefig("connections_potion.png")
ax.clear()
