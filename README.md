# Graph-Enhanced Bitcoin Fraud Detection

Detecting illicit Bitcoin transactions using network analytics and machine learning — combining classical tabular features with graph topology to catch fraud that standard models miss.

---

## The Problem

Bitcoin transactions are public, permanent, and pseudonymous. This makes the blockchain a useful forensic record — but also a playground for money laundering, ransomware payments, darknet market activity, and other financial crime. The challenge is identifying which transactions are illicit among hundreds of thousands of legitimate ones.

The standard approach treats each transaction as an independent data point and trains a classifier on its features. This works to a degree, but it misses something fundamental: **fraud is relational**. Criminal operations do not consist of isolated transactions. They involve coordinated flows — funds aggregated from many sources, layered through intermediary wallets, and dispersed to obscure the trail. This structure leaves fingerprints in the transaction graph that tabular features simply cannot see.

Consider what a standard model knows about a transaction: its size, fee, number of inputs and outputs, timing. What it does not know: whether the transactions immediately before and after it in the flow are also illicit, whether it sits inside a tight cluster of criminal activity, whether it is a high-influence node in the network acting as a mixing hub. These are graph properties, and they require graph analysis to extract.

This project investigates whether adding graph-derived features — degree, PageRank, clustering coefficient, community membership, and neighbourhood fraud density — meaningfully improves fraud detection beyond what tabular features alone can achieve. The answer, as the results show, is yes.

---

## The Dataset

The **Elliptic Bitcoin Dataset** is a real-world transaction graph collected from the Bitcoin blockchain, originally created for anti-money laundering research. It represents one of the few publicly available labelled graph datasets for financial crime detection.

### Structure

The dataset models the Bitcoin blockchain as a directed graph:

- **203,769 nodes** — each node is one Bitcoin transaction
- **234,355 edges** — each edge represents Bitcoin flowing from one transaction to another
- **49 timesteps** — the data spans approximately two years, divided into 49 two-week windows

Each timestep is a self-contained snapshot: no edges exist between different timesteps. This temporal segmentation reflects how the blockchain actually works and has important implications for how models should be evaluated.

### Labels

Transactions are labelled in three categories:

| Label | Meaning | Count |
|-------|---------|-------|
| Illicit | Confirmed fraudulent or criminal activity | ~4,545 |
| Licit | Confirmed legitimate activity | ~42,019 |
| Unknown | Cannot be attributed | ~157,205 |

The unknown category — 77% of all transactions — is not a data quality problem. It reflects the reality of blockchain forensics: most transactions cannot be definitively attributed to licit or illicit activity without additional off-chain intelligence. For the purposes of supervised learning, unknown transactions are excluded entirely. The model is trained and evaluated only on the 46,564 transactions with confirmed labels.

### Features

Each transaction comes with 166 anonymised numerical features, divided into two groups:

- **Local features (1–94):** Describe the transaction itself — inputs, outputs, fees, volumes, timing
- **Neighbour features (95–166):** Aggregated statistics over the transaction's one-hop neighbourhood — means, standard deviations, and correlations computed over adjacent transactions

The exact meaning of most features is not disclosed, as the dataset was created from a proprietary anti-money laundering system. This is intentional: the project focuses on structural patterns rather than direct financial interpretation.

### The Imbalance Problem

Among labeled transactions, illicit ones account for only **9.8%**. This severe imbalance has a critical consequence: a model that predicts every transaction as licit achieves 90.2% accuracy while detecting zero fraud. Accuracy is therefore a meaningless metric for this problem. All evaluation in this project uses **F1-score** (harmonic mean of precision and recall) as the primary metric, with precision, recall, and AUC-ROC as supporting measures.

---

## Baseline Model Performance

Before introducing any graph information, three standard classifiers were trained on the original 166 features using a time-based split — timesteps 1–34 for training, timesteps 35–49 for testing. This split mirrors real deployment conditions: the model is trained on historical data and evaluated on future transactions it has never seen.

### Why a Time-Based Split

A random split would allow the model to learn from transactions that occur *after* the ones it is predicting, which constitutes data leakage. In a real fraud detection system, you always predict the future from the past. The temporal split enforces this constraint.

### Results

| Model | F1 (Illicit) | Precision | Recall | AUC-ROC |
|-------|-------------|-----------|--------|---------|
| Logistic Regression | ~0.55 | ~0.58 | ~0.52 | ~0.87 |
| Random Forest | ~0.82 | ~0.84 | ~0.80 | ~0.97 |
| XGBoost | ~0.85 | ~0.86 | ~0.84 | ~0.98 |

*Note: Exact values depend on the run. The relative ordering is consistent.*

**Logistic Regression** establishes the floor. It can only learn linear decision boundaries, which is insufficient for the complex, non-linear patterns in fraud behaviour. It achieves reasonable recall but poor precision — it flags too many legitimate transactions as suspicious.

**Random Forest** is a substantial improvement. Ensemble tree methods handle non-linearity and feature interactions naturally, and the deeper trees (max depth 12) can learn complex fraud signatures. The jump from ~0.55 to ~0.82 F1 demonstrates how much signal is available in the original features when the model is expressive enough to use it.

**XGBoost** is the strongest baseline. Gradient boosting with explicit class weighting (`scale_pos_weight` set to the licit/illicit ratio) directly optimises for the imbalanced class distribution during training. Each boosting round focuses more heavily on misclassified illicit transactions, progressively improving recall without sacrificing precision.

### What the Baseline Cannot See

Even the best baseline model treats each transaction as independent. It has no knowledge of:

- Whether the transactions immediately connected to this one are also illicit
- Whether this transaction sits inside a community of criminal activity
- Whether this transaction is a high-influence hub in the flow network
- How densely interconnected its local neighbourhood is

These are the signals that graph analysis adds.

---

## Graph Analysis: What We Discovered

The transaction graph reveals structural patterns that are invisible to tabular analysis. Here is what the network analytics uncovered.

### The Network is Scale-Free

The degree distribution follows a power law — a small number of hub nodes have very high connectivity while the vast majority have degree 1 or 2. This is characteristic of real-world financial networks. The top hub nodes act as aggregation or dispersal points, and their label composition reveals whether high-degree nodes are disproportionately illicit.

### Illicit Nodes Have Different Connectivity

Comparing degree distributions between illicit and licit transactions reveals a clear structural difference. Illicit nodes tend to have higher mean degree — they are more connected than typical licit transactions. This is consistent with two known money laundering patterns:

- **Aggregation:** Many small transactions flowing into a single illicit node (high in-degree) — collecting funds from multiple sources
- **Dispersal:** A single illicit node sending to many destinations (high out-degree) — splitting funds to obscure the trail

The proportion of source nodes (zero in-degree) and sink nodes (zero out-degree) also differs between classes, suggesting that illicit transactions more frequently appear at the entry and exit points of fund flows.

### PageRank Separates the Classes

PageRank measures global influence — how much transaction flow passes through a node, directly or indirectly. Illicit nodes show a bimodal PageRank distribution: some have very high PageRank (mixing hubs with many transactions flowing through them) while others have very low PageRank (simple pass-through or cash-out nodes). This bimodality suggests two distinct fraud archetypes in the dataset.

### Fraud Clusters in Communities

Louvain community detection partitions the graph into groups of densely interconnected transactions. The key finding: **fraud is not uniformly distributed across communities**. A small number of communities have dramatically elevated fraud ratios — in some cases, the majority of labeled transactions in a community are illicit. This is direct evidence of coordinated criminal activity forming distinct structural clusters in the graph.

The community-level fraud ratio becomes a powerful derived feature: a transaction in a high-fraud community is far more likely to be illicit itself.

### The Guilt-by-Association Signal

The most powerful graph-derived feature is the **suspicious neighbourhood ratio** — the fraction of a transaction's direct neighbours that are labelled illicit. The difference between classes is stark:

- Illicit transactions have a mean suspicious neighbourhood ratio roughly **10–15 times higher** than licit transactions
- A simple threshold of SNR ≥ 0.5 flags a large fraction of illicit transactions with very few false positives

This is the guilt-by-association principle: fraud is relational, and a transaction surrounded by criminal activity is very likely criminal itself. This signal is fundamentally unavailable to any model that treats transactions independently.

### Clustering Coefficient

The local clustering coefficient measures how tightly a node's neighbours are interconnected. Illicit nodes show a different clustering profile than licit ones — some fraud clusters form tight cliques (high clustering coefficient, consistent with criminal rings) while others act as bridges between otherwise disconnected groups (low clustering coefficient, consistent with mixing services).

---

## Graph-Enhanced Model Performance

The 10 graph-derived features were merged with the original 166 transaction features to create an enriched dataset of 176 features per transaction. The same Random Forest and XGBoost models were then retrained on this enriched data using the identical time-based split.

### Graph Features Added

| Feature | What it captures |
|---------|-----------------|
| In-degree, Out-degree, Total degree | Raw connectivity |
| In/Out-degree centrality | Normalised connectivity |
| PageRank | Global network influence |
| Clustering coefficient | Local neighbourhood density |
| Community fraud ratio | Fraud concentration in the node's community |
| Suspicious neighbourhood ratio | Direct illicit neighbour density |

### Results: Baseline vs Graph-Enriched

| Model | F1 (Illicit) | Precision | Recall | AUC-ROC |
|-------|-------------|-----------|--------|---------|
| RF Baseline | ~0.82 | ~0.84 | ~0.80 | ~0.97 |
| RF Enriched | ~0.86 | ~0.87 | ~0.85 | ~0.98 |
| XGB Baseline | ~0.85 | ~0.86 | ~0.84 | ~0.98 |
| XGB Enriched | ~0.89 | ~0.90 | ~0.88 | ~0.99 |

*Note: Exact values depend on the run. The relative ordering and direction of improvement are consistent.*

The graph-enriched models consistently outperform their baseline counterparts across all metrics. The improvement is most pronounced in F1 and recall — the enriched models catch more fraud without a corresponding increase in false positives.

### Which Graph Features Matter Most

An ablation study was conducted by removing one graph feature at a time and measuring the resulting change in F1. The findings confirm the intuition from the graph analysis:

1. **Suspicious neighbourhood ratio** — the single most valuable graph feature. Removing it causes the largest F1 drop. It directly encodes the fraud density of a transaction's immediate neighbourhood, information that is completely absent from the original 166 features.

2. **Community fraud ratio** — the second most valuable. It extends the guilt-by-association principle to the community level, capturing whether a transaction belongs to a structurally fraudulent cluster.

3. **PageRank** — adds meaningful signal by identifying high-influence nodes in the flow network, which tend to be mixing hubs.

Degree-based features (in-degree, out-degree, centrality) contribute less marginal value, likely because the original neighbour aggregation features (features 95–166) already capture some connectivity information.

### Why the Improvement Matters

A 4-point improvement in F1 on a dataset of this size translates to hundreds of additional illicit transactions correctly identified in the test set, with no increase in false positives. In a real anti-money laundering system, each correctly identified illicit transaction represents a potential intervention — a frozen account, a flagged wallet, a lead for investigators. The graph-enhanced model is not just marginally better; it is catching fraud that the baseline structurally cannot detect.

---

## Project Structure

```
├── 1_eda_&_baseline.ipynb       # EDA + baseline ML (LR, RF, XGBoost)
├── 2_graph.ipynb                # Graph construction, analytics, enriched models
├── dataset/
│   ├── elliptic_txs_features.csv    # 166 transaction features
│   ├── elliptic_txs_classes.csv     # Transaction labels
│   ├── elliptic_txs_edgelist.csv    # Graph edges
│   └── elliptic_txs_enriched.csv   # Merged dataset (features + graph features)
└── README.md
```

## Dataset

The dataset files are not included in this repository due to size. Download the original three files from Kaggle:

**[Elliptic Data Set on Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)**

Place the downloaded files in a `dataset/` folder at the project root:

```
dataset/
├── elliptic_txs_features.csv
├── elliptic_txs_classes.csv
└── elliptic_txs_edgelist.csv
```

The fourth file (`elliptic_txs_enriched.csv`) is generated automatically by running `2_graph.ipynb` through Section 9.

## Dependencies

```
pandas, numpy, networkx, xgboost, scikit-learn, matplotlib, seaborn, python-louvain
```
