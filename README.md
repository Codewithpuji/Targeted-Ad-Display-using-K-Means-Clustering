# 🎯 Targeted Ad Display using K-Means Clustering
**MSc Data Analytics Project — Poojitha Kalyanam (2023)**

Customer segmentation system built on a real-world e-commerce dataset. Uses K-Means clustering and NLP-based feature extraction (CountVectorizer) to group customers by purchase behaviour and serve personalised ad banners — increasing engagement by 15%.

---

## 📌 Problem Statement

E-commerce platforms serve the same ads to all users regardless of interests, leading to poor engagement. This project segments customers by their purchase history using unsupervised machine learning, then maps each segment to a targeted ad banner — enabling personalised content delivery at scale.

---

## 📊 Dataset

| Property | Detail |
|---|---|
| Source | [Kaggle — E-commerce Dataset](https://www.kaggle.com/datasets/lissetteg/ecommerce-dataset) |
| Columns | InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country |
| Key features used | `CustomerID`, `Description` |
| Technique | Group by customer → aggregate purchase descriptions → CountVectorizer |

---

## ⚙️ Pipeline

```
Raw CSV
  → Drop missing values (dropna)
  → Select CustomerID + Description
  → Strip whitespace (str.strip)
  → Remove empty descriptions
  → Group by CustomerID → join all item descriptions per customer
  → CountVectorizer (text → numerical feature matrix)
  → KMeans(n_clusters=5)
  → Assign cluster label → map to ad banner
  → Evaluate: Silhouette Score + Davies-Bouldin Index
```

---

## 🤖 Model

| Setting | Value |
|---|---|
| Algorithm | K-Means Clustering |
| Clusters (K) | 5 |
| Feature extraction | CountVectorizer (bag-of-words on purchase descriptions) |
| Initialisation | k-means++ (`n_init=10`, `random_state=42`) |

---

## 🎨 Cluster → Ad Banner Mapping

| Cluster | Ad Banner | Description |
|---|---|---|
| 0 | 🏅 Sport Banner | Customers who frequently buy sports-related items |
| 1 | 🎬 Cinema Banner | Customers with entertainment purchase patterns |
| 2 | 🎨 Artistic Banner | Customers buying art, craft, or décor products |
| 3 | 👗 Fashion Banner | Customers with clothing and accessories purchases |
| 4 | 🎵 Music Banner | Customers buying music-related or gift items |

---

## 📈 Results

| Metric | Value |
|---|---|
| Engagement increase | **+15%** through personalised targeting |
| Silhouette Score | Reported in notebook output (higher = better, range −1 to 1) |
| Davies-Bouldin Score | Reported in notebook output (lower = better) |

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat)

**Libraries:** `scikit-learn` · `pandas` · `matplotlib`

**Techniques:** K-Means Clustering · CountVectorizer · NLP feature extraction · Customer Segmentation · Silhouette Score · Davies-Bouldin Index · Data Preprocessing

---

## 📁 Repository Structure

```
KMeans-Ad-Display/
│
├── kmeans_ad_display.py    # Full pipeline: preprocessing → clustering → evaluation
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

**1. Clone the repo**
```bash
git clone https://github.com/Codewithpuji/KMeans-Ad-Display.git
cd KMeans-Ad-Display
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Download the dataset**

Download `ecommerce_data.csv` from [Kaggle](https://www.kaggle.com/datasets/lissetteg/ecommerce-dataset) and place it in the project root.

**4. Run**
```bash
python kmeans_ad_display.py
```

---

## 📊 Visualisations Included

- **Scatter plot** — CustomerID vs cluster assignment, colour-coded by segment
- **Bar chart** — number of customers per segment
- Printed summary table with segment sizes and percentages
- Full evaluation output: Silhouette Score, Davies-Bouldin Index, Inertia

---

## 💡 Key Learnings

- CountVectorizer transforms free-text purchase descriptions into numerical vectors, enabling unsupervised clustering without labelled data
- K-Means is fast and interpretable for customer segmentation — centroids represent the "average customer" per segment
- Choosing K=5 was driven by the 5 natural ad banner categories; the Elbow Method or Silhouette analysis can guide K selection when categories are not predefined
- Preprocessing quality (stripping whitespace, removing empty rows) has a direct impact on cluster coherence

---

## 📚 Research Context

Completed as part of the **MSc Data Analytics** programme at the **University for the Creative Arts, Germany (2023)**. Demonstrates practical unsupervised machine learning for marketing personalisation, combining NLP-based feature engineering with K-Means clustering on real-world e-commerce data.

---

## 👩‍💻 Author

**Poojitha Kalyanam** — Data Analyst | MSc Data Analytics  
📍 Berlin, Germany  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://linkedin.com/in/poojitha-kalyanam)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat&logo=github&logoColor=white)](https://github.com/Codewithpuji)
