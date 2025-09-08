import argparse
import os
from pathlib import Path
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import hdbscan
from sklearn.metrics import silhouette_score, davies_bouldin_score
import umap
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from tqdm.auto import tqdm

sns.set(style='whitegrid')

def ensure_dirs(*paths):
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)

def load_data(data_csv, domain_csv):
    tasks = pd.read_csv(data_csv)
    domains = pd.read_csv(domain_csv)
    # simple col cleanup
    tasks.columns = [c.strip() for c in tasks.columns]
    domains.columns = [c.strip() for c in domains.columns]
    return tasks, domains

def preprocess(tasks, text_cols=['Name','Question','Definition']):
    for c in text_cols:
        if c in tasks.columns:
            tasks[c] = tasks[c].fillna('')
    # if some columns missing, join existing ones
    cols = [c for c in text_cols if c in tasks.columns]
    tasks['combined_text'] = tasks[cols].agg(' '.join, axis=1)
    tasks['cleaned_text'] = tasks['combined_text'].str.lower().str.replace(r'[^\w\s]','', regex=True)
    return tasks

def embed_texts(texts, model_name='all-MiniLM-L6-v2', batch_size=64):
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=batch_size, convert_to_numpy=True)
    return embeddings

def run_hdbscan(embeddings, min_cluster_size=5, min_samples=None):
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
    labels = clusterer.fit_predict(embeddings)
    return labels, clusterer

def reduce_umap(embeddings, n_components=2, random_state=42):
    reducer = umap.UMAP(n_components=n_components, random_state=random_state)
    reduced = reducer.fit_transform(embeddings)
    return reduced

def visualize_umap(reduced, labels, title, outpath):
    plt.figure(figsize=(8,6))
    df = pd.DataFrame(reduced, columns=['x','y'])
    df['label'] = labels.astype(str)
    ax = sns.scatterplot(data=df, x='x', y='y', hue='label', palette='tab20', s=20, legend='full')
    ax.set_title(title)
    plt.legend(bbox_to_anchor=(1.05,1), loc='upper left')
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()

def detect_redundancy(embeddings, threshold=0.9, top_k_pairs=500):
    sims = cosine_similarity(embeddings)
    n = sims.shape[0]
    pairs = []
    for i in range(n):
        for j in range(i+1, n):
            s = sims[i,j]
            if s >= threshold:
                pairs.append((i,j,float(s)))
    pairs = sorted(pairs, key=lambda x:-x[2])
    return pairs[:top_k_pairs]

def evaluate_clusters(embeddings, labels):
    mask = labels != -1
    if mask.sum() <= 1 or len(np.unique(labels[mask])) < 2:
        return {}
    emb_masked = embeddings[mask]
    labels_masked = labels[mask]
    sil = silhouette_score(emb_masked, labels_masked)
    db = davies_bouldin_score(emb_masked, labels_masked)
    return {'silhouette': float(sil), 'davies_bouldin': float(db)}

def main(args):
    ensure_dirs('outputs')
    tasks, domains = load_data(args.data, args.domains)
    tasks = preprocess(tasks)
    texts = tasks['cleaned_text'].astype(str).tolist()

    # Embeddings (two models)
    methods = [m.strip() for m in args.models.split(',')]
    results_rows = []

    for m in methods:
        print(f'Generating embeddings with {m} ...')
        emb = embed_texts(texts, model_name=m, batch_size=args.batch_size)
        print('Running HDBSCAN...')
        labels, clusterer = run_hdbscan(emb, min_cluster_size=args.min_cluster_size)
        print('Reducing dimensionality with UMAP...')
        reduced = reduce_umap(emb)

        # visualize
        umap_png = f'outputs/umap_{m.replace("/", "_")}.png'
        visualize_umap(reduced, labels, title=f'UMAP - {m}', outpath=umap_png)
        print('Saved UMAP to', umap_png)

        # evaluate
        evals = evaluate_clusters(emb, labels)
        print('Evaluation:', evals)

        # redundancy
        print('Detecting redundant pairs (this checks all pairs; might be slow for large datasets)...')
        pairs = detect_redundancy(emb, threshold=args.redundancy_threshold)
        pairs_df = pd.DataFrame(pairs, columns=['i','j','similarity'])
        pairs_df.to_csv(f'outputs/redundant_pairs_{m.replace("/", "_")}.csv', index=False)

        # collect results for CSV
        for idx, row in tasks.iterrows():
            domain_val = None
            # if tinyId present, try to find domain
            if 'tinyId' in tasks.columns:
                tid = row['tinyId']
                # find matching domains
                match = domains[domains['tiny_ids'] == tid]
                if not match.empty and 'domain' in match.columns:
                    domain_val = match['domain'].iloc[0]
            results_rows.append({
                'id': row.get('tinyId', idx),
                'text': row.get('combined_text', ''),
                'method': m,
                'hdbscan_label': int(labels[idx]),
                'domain': domain_val
            })

    # save aggregated results
    res_df = pd.DataFrame(results_rows)
    out_csv = args.output
    res_df.to_csv(out_csv, index=False)
    print('Saved clustering results to', out_csv)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/data_eng_task.csv')
    parser.add_argument('--domains', default='data/eng_task_domain_tiny_ids.csv')
    parser.add_argument('--models', default='all-MiniLM-L6-v2,paraphrase-MiniLM-L3-v2')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--min_cluster_size', type=int, default=5)
    parser.add_argument('--redundancy_threshold', type=float, default=0.9)
    parser.add_argument('--output', default='outputs/clustering_results.csv')
    args = parser.parse_args()
    main(args)
