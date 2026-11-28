# Netflix Content Segmentation

Task 4 (Medium) - Auspify, *Bring Future Through Tech*

An unsupervised learning project that groups Netflix titles into meaningful clusters using K-Means and compares it with two other clustering algorithms.

## Objective
Discover natural content groups in the Netflix catalogue without using any labels, visualize them, and describe what makes each group different.

## Skills Covered
- K-Means clustering
- Data scaling
- Cluster analysis (elbow, silhouette, Davies-Bouldin)
- Dimensionality reduction (PCA) for visualization
- Unsupervised machine learning

## Dataset
`Dataset.csv` has 8,790 Netflix titles (same dataset as Tasks 2 and 3). No target column is used for training.

## Workflow

### Step 1: Prepare numerical and categorical features
33 features in total.

| Type | Features |
|---|---|
| Numerical (8, standardised) | release year, year added, years between release and Netflix, movie minutes, TV seasons, has director, number of countries, number of genres |
| Categorical (25, encoded) | content type (binary), rating group (Kids / Family / Teens / Adults, one-hot), top 20 genres (multi-hot) |

Numeric features are scaled with `StandardScaler` because K-Means is distance-based. Binary columns are already 0/1 and are left as they are. `title` and `show_id` are not used.

### Step 2: Apply clustering algorithms
**Choosing k.** K-Means was run for k = 2 to 10 and judged with the elbow method, silhouette score and Davies-Bouldin index.

| k | Silhouette | Davies-Bouldin |
|---|---|---|
| 2 | 0.279 | 1.458 |
| 3 | 0.292 | 1.334 |
| **4** | **0.319** | **1.147** |
| 5 | 0.215 | 1.391 |
| 6 | 0.218 | 1.389 |

k = 2 only separates Movies from TV Shows, which is not informative, so k was chosen from 3 upward. **k = 4** had the best silhouette and the lowest Davies-Bouldin score.

![Elbow and silhouette](elbow_silhouette.png)

**Algorithm comparison (k = 4).**

| Algorithm | Silhouette (higher is better) | Davies-Bouldin (lower is better) | Calinski-Harabasz (higher is better) |
|---|---|---|---|
| **K-Means** | **0.319** | **1.147** | **2431** |
| Agglomerative (Ward) | 0.271 | 1.311 | 2241 |
| Gaussian Mixture | 0.129 | 2.882 | 1615 |

K-Means is best on all three measures, so it is used for the final segmentation.

### Step 3: Identify content groups

| Cluster | Name | Titles | Share |
|---|---|---|---|
| 0 | Movies, mainstream (International Movies, Adults) | 5,206 | 59.2% |
| 1 | TV Shows (International TV Shows, Adults) | 2,693 | 30.6% |
| 2 | Movies, country not listed (Adults) | 281 | 3.2% |
| 3 | Movies, older / classic releases (Teens) | 610 | 6.9% |

Full profiles are in `cluster_profiles.csv`, and each title's cluster is in `titles_with_clusters.csv`.

### Step 4: Visualize clusters
PCA reduces the 33 features to 2 components for plotting (they explain 45.8% of the variance, so the 2D view is a simplification).

![Cluster scatter](cluster_scatter_pca.png)
![Cluster sizes](cluster_sizes.png)
![Cluster heatmap](cluster_heatmap.png)
![Cluster distributions](cluster_distributions.png)

### Step 5: Interpret cluster characteristics

| | Cluster 0 | Cluster 1 | Cluster 2 | Cluster 3 |
|---|---|---|---|---|
| Content type | 100% Movies | 97% TV Shows | 89% Movies | 97% Movies |
| Median release year | 2017 | 2018 | 2019 | 1993 |
| Typical length | 98 min | 1.8 seasons | 92 min | 108 min |
| Has a director | 98% | 8% | 100% | 96% |
| Years from release to Netflix | 1 | 0 | 0 | 26 |
| Countries listed | 1 | 1 | 0 | 1 |
| Top rating group | Adults (49%) | Adults (43%) | Adults (36%) | Teens (41%) |
| Top genres | International Movies, Dramas, Comedies | International TV Shows, TV Dramas, TV Comedies | International Movies, Dramas, Documentaries | Dramas, Comedies, International Movies |

- **Cluster 0, mainstream movies:** the largest group. Recent feature films with a credited director.
- **Cluster 1, TV Shows:** almost all TV content. These rarely list a director, which is the strongest separator.
- **Cluster 2, country not listed:** the clusterer grouped titles with a missing country. This is a data-quality pattern and not a genuine content genre, and it is worth noting honestly.
- **Cluster 3, classics:** older films (median release 1993) that reached Netflix about 26 years later, with more Dramas and Comedies and a Teens rating lean.

## Key Observations
- The strongest structure in the data is Movies versus TV Shows, driven by director presence and duration type.
- K-Means beat Agglomerative and Gaussian Mixture on every metric.
- A silhouette of 0.32 means the clusters are real but overlap, which is typical for mixed categorical and numeric data.
- Clusters separate on type, age of the title and metadata completeness more than on genre.
- Limitation: K-Means treats one-hot columns as numeric. Using K-Prototypes or Gower distance would handle mixed data more rigorously.

## How to Run
```bash
pip install -r requirements.txt
python netflix_content_segmentation.py
```
Keep `Dataset.csv` in the same folder. The script saves the charts and both CSV files.

## Project Structure
```
├── Dataset.csv
├── netflix_content_segmentation.py
├── requirements.txt
├── README.md
├── .gitignore
├── cluster_profiles.csv
├── titles_with_clusters.csv
├── elbow_silhouette.png
├── cluster_scatter_pca.png
├── cluster_sizes.png
├── cluster_heatmap.png
└── cluster_distributions.png
```

## Tech Stack
Python, pandas, NumPy, scikit-learn, matplotlib, seaborn
