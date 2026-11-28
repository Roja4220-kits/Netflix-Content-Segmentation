"""
Task 4 (Medium) - Netflix Content Segmentation
Group Netflix titles into meaningful clusters with unsupervised learning.

Dataset columns: show_id, type, title, director, country, date_added,
                 release_year, rating, duration, listed_in
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # remove this line if you want plot windows
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

RANDOM_STATE = 42
DATA_PATH = "Dataset.csv"
K_RANGE = range(2, 11)

df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape, "\n")

# ---------------------------------------------------------------------
# STEP 1: Prepare numerical and categorical features
# ---------------------------------------------------------------------
feat = pd.DataFrame(index=df.index)

# --- Numerical features
feat["release_year"] = df["release_year"]
added = pd.to_datetime(df["date_added"].str.strip(), errors="coerce")
feat["year_added"] = added.dt.year
feat["years_to_netflix"] = (added.dt.year - df["release_year"]).clip(lower=0)

num = df["duration"].str.extract(r"(\d+)")[0].astype(float)
is_movie = df["type"] == "Movie"
feat["movie_minutes"] = np.where(is_movie, num, 0)
feat["tv_seasons"] = np.where(~is_movie, num, 0)

feat["has_director"] = (df["director"].str.strip() != "Not Given").astype(int)
feat["num_countries"] = df["country"].apply(
    lambda x: 0 if x.strip() == "Not Given" else len(x.split(",")))
feat["num_genres"] = df["listed_in"].apply(lambda x: len(x.split(",")))

numeric_cols = list(feat.columns)

# --- Categorical features
# type: one-hot
feat["is_tv_show"] = (df["type"] == "TV Show").astype(int)

# rating: grouped into 4 audience categories, then one-hot encoded
rating_map = {"TV-Y": "Kids", "TV-G": "Kids", "G": "Kids", "TV-Y7": "Kids", "TV-Y7-FV": "Kids",
              "PG": "Family", "TV-PG": "Family", "PG-13": "Teens", "TV-14": "Teens",
              "R": "Adults", "TV-MA": "Adults", "NC-17": "Adults"}
rating_group = df["rating"].str.strip().map(rating_map).fillna("Unrated")
for g in ["Kids", "Family", "Teens", "Adults"]:
    feat[f"rating_{g}"] = (rating_group == g).astype(int)

# genres: multi-hot encoding of the 20 most common genres
genres = df["listed_in"].apply(lambda x: [g.strip() for g in x.split(",")])
top_g = pd.Series([g for gl in genres for g in gl]).value_counts().nlargest(20).index
for g in top_g:
    feat[f"genre_{g}"] = genres.apply(lambda gl: int(g in gl))

feat = feat.fillna(feat.median())

# --- Scaling: K-Means is distance-based, so numeric columns must be on the same scale.
# Binary columns are already 0/1 and are left as they are.
X = feat.copy()
X[numeric_cols] = StandardScaler().fit_transform(feat[numeric_cols])
print(f"Feature matrix: {X.shape[0]} rows x {X.shape[1]} columns")
print(f"  numeric: {len(numeric_cols)}, encoded categorical: {X.shape[1] - len(numeric_cols)}\n")

# ---------------------------------------------------------------------
# STEP 2: Apply clustering algorithms
# ---------------------------------------------------------------------
# 2a. Choose k for K-Means: elbow (inertia) + silhouette score
rows = []
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    rows.append({"k": k, "Inertia": km.inertia_,
                 "Silhouette": silhouette_score(X, km.labels_, sample_size=4000, random_state=RANDOM_STATE),
                 "Davies-Bouldin": davies_bouldin_score(X, km.labels_)})
k_scores = pd.DataFrame(rows)
print("K-Means model selection:")
print(k_scores.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(k_scores["k"], k_scores["Inertia"], "o-")
axes[0].set_title("Elbow method"); axes[0].set_xlabel("k"); axes[0].set_ylabel("Inertia")
axes[1].plot(k_scores["k"], k_scores["Silhouette"], "o-", color="darkorange")
axes[1].set_title("Silhouette score"); axes[1].set_xlabel("k"); axes[1].set_ylabel("Silhouette")
plt.tight_layout(); plt.savefig("elbow_silhouette.png", dpi=150)

# k = 2 trivially splits Movies from TV Shows, so choose the best k from 3 upward
# to get more informative groups.
best_k = int(k_scores[k_scores["k"] >= 3].sort_values("Silhouette", ascending=False).iloc[0]["k"])
print(f"\nChosen k (best silhouette for k >= 3): {best_k}")

# 2b. Final K-Means + two comparison algorithms
kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(X)
agglo = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit(X)
gmm = GaussianMixture(n_components=best_k, random_state=RANDOM_STATE).fit(X)
algos = {"K-Means": kmeans.labels_, "Agglomerative (Ward)": agglo.labels_,
         "Gaussian Mixture": gmm.predict(X)}

comp = []
for name, labels in algos.items():
    comp.append({"Algorithm": name,
                 "Silhouette (higher=better)": silhouette_score(X, labels, sample_size=4000, random_state=RANDOM_STATE),
                 "Davies-Bouldin (lower=better)": davies_bouldin_score(X, labels),
                 "Calinski-Harabasz (higher=better)": calinski_harabasz_score(X, labels)})
comp = pd.DataFrame(comp)
print("\nALGORITHM COMPARISON")
print(comp.round(3).to_string(index=False))

# ---------------------------------------------------------------------
# STEP 3: Identify content groups
# ---------------------------------------------------------------------
df["cluster"] = kmeans.labels_
df["rating_group"] = rating_group
profile_src = feat.copy()
profile_src["cluster"] = kmeans.labels_
sizes = df["cluster"].value_counts().sort_index()

def top_items(series_list, n=3):
    return pd.Series([i for lst in series_list for i in lst]).value_counts().head(n)

profiles = []
for c in range(best_k):
    sub = df[df["cluster"] == c]
    g_share = top_items(genres[sub.index], 3) / len(sub)
    rg = sub["rating_group"].value_counts(normalize=True)
    p = {
        "Cluster": c,
        "Titles": len(sub),
        "Share %": round(100 * len(sub) / len(df), 1),
        "% TV Show": round(100 * (sub["type"] == "TV Show").mean(), 1),
        "Median release year": int(sub["release_year"].median()),
        "Median movie minutes": int(profile_src.loc[sub.index, "movie_minutes"].replace(0, np.nan).median())
                                if (sub["type"] == "Movie").any() else 0,
        "Avg seasons (TV)": round(profile_src.loc[sub.index, "tv_seasons"].replace(0, np.nan).mean(), 1)
                            if (sub["type"] == "TV Show").any() else 0,
        "% has director": round(100 * profile_src.loc[sub.index, "has_director"].mean(), 1),
        "Median years to Netflix": int(profile_src.loc[sub.index, "years_to_netflix"].median()),
        "Avg countries listed": round(profile_src.loc[sub.index, "num_countries"].mean(), 2),
        "Top rating group": f"{rg.index[0]} ({100*rg.iloc[0]:.0f}%)",
        "Top genres": ", ".join(f"{g} ({100*s:.0f}%)" for g, s in g_share.items()),
    }
    profiles.append(p)
profiles = pd.DataFrame(profiles)

# Automatic descriptive name from the cluster's dominant traits
def make_name(row):
    kind = "TV Shows" if row["% TV Show"] >= 50 else "Movies"
    rating = row["Top rating group"].split(" (")[0]
    if row["Avg countries listed"] < 0.2:
        trait = "Country not listed"
    elif row["Median years to Netflix"] >= 10:
        trait = "Older / classic releases"
    else:
        trait = row["Top genres"].split(" (")[0]
    return f"{kind} | {trait} | {rating}"
profiles["Name"] = profiles.apply(make_name, axis=1)
name_map = dict(zip(profiles["Cluster"], profiles["Name"]))
df["cluster_name"] = df["cluster"].map(name_map)

pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
print("\nCLUSTER PROFILES")
for _, r in profiles.iterrows():
    print(f"\nCluster {r['Cluster']}: {r['Name']}")
    for col in ["Titles", "Share %", "% TV Show", "Median release year", "Median movie minutes",
                "Avg seasons (TV)", "% has director", "Median years to Netflix",
                "Avg countries listed", "Top rating group", "Top genres"]:
        print(f"   {col:22s}: {r[col]}")

profiles.to_csv("cluster_profiles.csv", index=False)
df[["show_id", "title", "type", "rating", "cluster", "cluster_name"]].to_csv(
    "titles_with_clusters.csv", index=False)

# ---------------------------------------------------------------------
# STEP 4: Visualize clusters
# ---------------------------------------------------------------------
pca = PCA(n_components=2, random_state=RANDOM_STATE)
coords = pca.fit_transform(X)
print(f"\nPCA: 2 components explain {100*pca.explained_variance_ratio_.sum():.1f}% of the variance")

palette = sns.color_palette("tab10", best_k)
fig, ax = plt.subplots(figsize=(9, 6.5))
for c in range(best_k):
    m = df["cluster"] == c
    ax.scatter(coords[m, 0], coords[m, 1], s=8, alpha=0.5, color=palette[c],
               label=f"{c}: {name_map[c]} (n={m.sum()})")
cent = pca.transform(kmeans.cluster_centers_)
ax.scatter(cent[:, 0], cent[:, 1], c="black", marker="X", s=180, edgecolor="white")
ax.set_title("Netflix content clusters (K-Means, PCA projection)")
ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)")
ax.set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)")
from matplotlib.lines import Line2D
handles, labels = ax.get_legend_handles_labels()
handles = [Line2D([0], [0], marker="o", linestyle="", color=h.get_facecolor()[0][:3], markersize=6)
           for h in handles]
handles.append(Line2D([0], [0], marker="X", linestyle="", color="black", markersize=9))
labels.append("Centroids")
ax.legend(handles, labels, fontsize=7, loc="best")
plt.tight_layout(); plt.savefig("cluster_scatter_pca.png", dpi=150)

# Cluster sizes
plt.figure(figsize=(8, 4))
plt.bar([f"C{c}" for c in range(best_k)], sizes.values, color=palette)
for i, v in enumerate(sizes.values):
    plt.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
plt.title("Cluster sizes"); plt.ylabel("Titles")
plt.tight_layout(); plt.savefig("cluster_sizes.png", dpi=150)

# Heatmap of average (scaled) feature values per cluster
heat = X.groupby(kmeans.labels_).mean()
heat.index = [f"C{c}" for c in heat.index]
# keep the most distinguishing features: largest spread across clusters
top_cols = heat.std().nlargest(18).index
plt.figure(figsize=(12, 5))
sns.heatmap(heat[top_cols], cmap="coolwarm", center=0, annot=True, fmt=".2f",
            annot_kws={"size": 7}, cbar_kws={"label": "Mean value"})
plt.title("Cluster centroids: most distinguishing features")
plt.xticks(rotation=60, ha="right")
plt.tight_layout(); plt.savefig("cluster_heatmap.png", dpi=150)

# Movie minutes and release year by cluster
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
mv = df[df["type"] == "Movie"].copy()
mv["movie_minutes"] = profile_src.loc[mv.index, "movie_minutes"]
sns.boxplot(data=mv, x="cluster", y="movie_minutes", ax=axes[0], palette="tab10")
axes[0].set_title("Movie length by cluster (Movies only)")
sns.boxplot(data=df, x="cluster", y="release_year", ax=axes[1], palette="tab10")
axes[1].set_title("Release year by cluster")
plt.tight_layout(); plt.savefig("cluster_distributions.png", dpi=150)

# ---------------------------------------------------------------------
# STEP 5: Interpret cluster characteristics
# ---------------------------------------------------------------------
print("\nINTERPRETATION")
for _, r in profiles.iterrows():
    kind = "TV Shows" if r["% TV Show"] >= 50 else "Movies"
    extra = (f"typical length {r['Median movie minutes']} min"
             if kind == "Movies" else f"about {r['Avg seasons (TV)']} season(s) on average")
    print(f"Cluster {r['Cluster']} ({r['Share %']}% of catalogue): mostly {kind}, "
          f"rated {r['Top rating group']}, {extra}, median release year {r['Median release year']}, "
          f"{r['Median years to Netflix']} yr(s) between release and Netflix, "
          f"genres: {r['Top genres']}.")
