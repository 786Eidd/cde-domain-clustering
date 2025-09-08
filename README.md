# 📊 CDE & Domain Mapping — Clustering Analysis

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![Colab](https://img.shields.io/badge/Notebook-Open%20in%20Colab-orange)](https://colab.research.google.com/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> End-to-end analysis of **Common Data Elements (CDEs)** with **domain mappings** using embeddings, clustering, visualization, and redundancy detection.
> This repo demonstrates **machine learning, NLP, clustering, and data visualization** skills for real-world data engineering & AI applications.

---

## 🚀 Features

✔️ Preprocess CDE text fields (**Name, Question, Definition**)
✔️ Generate embeddings using **two transformer models** (`all-MiniLM-L6-v2`, `paraphrase-MiniLM-L3-v2`)
✔️ Cluster with **HDBSCAN** (automatic cluster discovery + noise detection)
✔️ Dimensionality reduction with **UMAP** for 2D visualization
✔️ Evaluate clusters with **Silhouette Score** & **Davies-Bouldin Index**
✔️ Detect **outliers/noise** and **redundant CDEs** (cosine similarity)
✔️ Align clusters with **domain labels**
✔️ Export results to **CSV + plots**

---

## 📂 Project Structure

```
cde-domain-clustering/
├── data/                     # (put CSVs here, not tracked in git)
│   ├── data_eng_task.csv
│   └── eng_task_domain_tiny_ids.csv
├── outputs/                  # generated clustering results & plots
├── notebooks/                # exploratory work
│   └── data_engineer.ipynb   # Colab notebook
├── src/                      # source code
│   └── pipeline.py           # main pipeline script
├── requirements.txt          # dependencies
├── README.md                 # this file
├── LICENSE                   # license info
└── .gitignore
```

---

## ⚡ Quick Start

### 1️⃣ Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/cde-domain-clustering.git
cd cde-domain-clustering
```

### 2️⃣ Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate     # (Linux/macOS)
# .venv\Scripts\activate      # (Windows PowerShell)

pip install -r requirements.txt
```

### 3️⃣ Place your data

Put the provided CSVs inside the `data/` folder:

* `data_eng_task.csv`
* `eng_task_domain_tiny_ids.csv`

### 4️⃣ Run the pipeline

```bash
python src/pipeline.py \
  --data data/data_eng_task.csv \
  --domains data/eng_task_domain_tiny_ids.csv \
  --output outputs/clustering_results.csv
```

---

## 📊 Results & Visuals

Example clustering visualization (UMAP + HDBSCAN):

![UMAP Example](outputs/umap_all-MiniLM-L6-v2.png)

**Outputs produced:**

* `outputs/clustering_results.csv` → final cluster assignments
* `outputs/umap_*.png` → UMAP scatter plots
* `outputs/redundant_pairs_*.csv` → redundant pair detections

---

## 🔍 Key Findings

* `all-MiniLM-L6-v2` slightly outperformed `paraphrase-MiniLM-L3-v2` on clustering metrics.
* HDBSCAN identified **314 outliers/noise records**.
* **6 redundant pairs** detected with cosine similarity > 0.9.
* Good alignment observed between clusters & provided domain labels.

---

## 📌 Next Steps

* Try additional embedding models (e.g., BERT, RoBERTa).
* Scale redundancy detection with **FAISS/ANN** for big data.
* Map clusters to domains with **topic modeling** or advanced alignment methods.
* Extend evaluation to include **KMeans, OPTICS, Hierarchical Clustering**.

---

## 🛠 Tech Stack

* **Python 3.9+**
* **Pandas, NumPy, scikit-learn**
* **Sentence-Transformers**
* **HDBSCAN, UMAP**
* **Matplotlib, Seaborn**

---
