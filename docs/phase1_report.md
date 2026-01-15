# Phase 1 Report: Data Pipeline & Analysis

## 1. Project Overview
For the first phase of the NewsSumm project, I established the data processing pipeline. The objective was to transform the raw Excel dataset into a machine-learning-ready format. I successfully converted the data into JSON Lines (JSONL) format and partitioned it into Training (80%), Validation (10%), and Test (10%) sets.

## 2. Data Structure
The dataset is now organized for Multi-Document Summarization:
* **Input:** A "cluster" of multiple news articles discussing the same event.
* **Output:** A single, human-written reference summary.
* **Format:** `jsonl` (Standard industry format for text data).

## 3. Dataset Statistics (Training Set)
I performed a statistical analysis on the training partition to understand the input volume:

| Metric | Value |
| :--- | :--- |
| **Total Clusters** | 279001 |
| **Avg. Articles per Cluster** | 1.00 |
| **Avg. Tokens per Cluster** | 333.50 |
| **Max Tokens Observed** | 4919 |

## 4. Visualizations

### A. Article Distribution
This histogram shows the number of source articles available per cluster. It helps us understand the variance in input size.
![Documents Distribution](plot_docs_dist.png)

### B. Token Length Distribution
This chart displays the total token count per cluster. This data is critical for determining the `max_seq_length` hyperparameter for the model in Phase 2.
![Tokens Distribution](plot_tokens_dist.png)