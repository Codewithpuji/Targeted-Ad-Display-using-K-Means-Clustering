# ============================================================
# Targeted Ad Display using K-Means Clustering
# MSc Data Analytics — Poojitha Kalyanam (2023)
# University for the Creative Arts, Germany
#
# Dataset: Kaggle E-commerce Dataset
# https://www.kaggle.com/datasets/lissetteg/ecommerce-dataset
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score, davies_bouldin_score

# ── 1. Load Dataset ──────────────────────────────────────────
# Download from Kaggle and place 'ecommerce_data.csv' in the project root
# Dataset columns: InvoiceNo, StockCode, Description, Quantity,
#                  InvoiceDate, UnitPrice, CustomerID, Country

df = pd.read_csv('ecommerce_data.csv')
print("Dataset shape:", df.shape)
print(df.head())

# ── 2. Preprocessing ─────────────────────────────────────────

# Step 1: Drop rows with missing values
df = df.dropna()

# Step 2: Select only the relevant columns
df = df[['CustomerID', 'Description']]

# Step 3: Remove leading/trailing whitespace from Description
df['Description'] = df['Description'].str.strip()

# Step 4: Remove rows with empty descriptions
df = df[df['Description'] != '']

print(f"\nCleaned dataset shape: {df.shape}")

# ── 3. Group by Customer ──────────────────────────────────────
# Aggregate all product descriptions per customer into a single string
grouped_data = df.groupby('CustomerID')['Description'].apply(
    lambda x: ' '.join(x)
).reset_index()

grouped_data.columns = ['CustomerID', 'ItemList']
print(f"\nUnique customers: {len(grouped_data)}")
print(grouped_data.head())

# ── 4. Feature Extraction — CountVectorizer ───────────────────
# Convert text descriptions into a numerical feature matrix
# Each row = one customer, each column = a word/token
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(grouped_data['ItemList'])

print(f"\nFeature matrix shape: {X.shape}")

# ── 5. K-Means Clustering ─────────────────────────────────────
K = 5  # 5 customer segments: Sport, Cinema, Art, Fashion, Music
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
kmeans.fit(X)

# Assign cluster labels to each customer
grouped_data['Cluster'] = kmeans.labels_

print("\nCluster distribution:")
print(grouped_data['Cluster'].value_counts().sort_index())

# ── 6. Map Clusters to Ad Banners ────────────────────────────
ad_banners = {
    0: 'Sport Banner',
    1: 'Cinema Banner',
    2: 'Artistic Banner',
    3: 'Fashion Banner',
    4: 'Music Banner'
}

grouped_data['AdBanner'] = grouped_data['Cluster'].map(ad_banners)

print("\nSample customer → ad banner assignments:")
print(grouped_data[['CustomerID', 'Cluster', 'AdBanner']].head(15))

# ── 7. Display Ad Banners ────────────────────────────────────
print("\n── Targeted Ad Assignments ────────────────────────────")
for _, row in grouped_data.iterrows():
    print(f"Customer {int(row['CustomerID'])} → {row['AdBanner']}")

# ── 8. Visualisation — Cluster Scatter Plot ───────────────────
plt.figure(figsize=(12, 6))
colors = ['red', 'blue', 'green', 'orange', 'purple']
banner_names = list(ad_banners.values())

for cluster_id in range(K):
    cluster_subset = grouped_data[grouped_data['Cluster'] == cluster_id]
    plt.scatter(
        cluster_subset.index,
        cluster_subset['Cluster'],
        c=colors[cluster_id],
        label=banner_names[cluster_id],
        alpha=0.6,
        s=40
    )

plt.title('Customer Segmentation — K-Means Clustering (K=5)', fontsize=14)
plt.xlabel('Customer Index')
plt.ylabel('Cluster')
plt.yticks(range(K), banner_names)
plt.legend(title='Ad Banner', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('cluster_scatter.png', dpi=150)
plt.show()
print("Scatter plot saved as cluster_scatter.png")

# ── 9. Cluster Size Bar Chart ────────────────────────────────
cluster_counts = grouped_data['Cluster'].value_counts().sort_index()

plt.figure(figsize=(8, 5))
plt.bar(banner_names, cluster_counts.values, color=colors, alpha=0.8, edgecolor='black')
plt.title('Number of Customers per Segment', fontsize=13)
plt.xlabel('Ad Banner / Segment')
plt.ylabel('Number of Customers')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('cluster_distribution.png', dpi=150)
plt.show()
print("Bar chart saved as cluster_distribution.png")

# ── 10. Evaluation ───────────────────────────────────────────
X_dense = X.toarray()

sil_score = silhouette_score(X_dense, kmeans.labels_)
db_score  = davies_bouldin_score(X_dense, kmeans.labels_)

print(f"\n── Clustering Evaluation ──────────────────────────────")
print(f"Silhouette Score    : {sil_score:.4f}  (higher = better, range: -1 to 1)")
print(f"Davies-Bouldin Score: {db_score:.4f}  (lower = better)")
print(f"Inertia             : {kmeans.inertia_:.2f}")

# ── 11. Summary ──────────────────────────────────────────────
print("\n── Segment Summary ────────────────────────────────────")
summary = grouped_data.groupby('AdBanner')['CustomerID'].count().reset_index()
summary.columns = ['Segment', 'Customers']
summary['Percentage'] = (summary['Customers'] / summary['Customers'].sum() * 100).round(1)
print(summary.to_string(index=False))
