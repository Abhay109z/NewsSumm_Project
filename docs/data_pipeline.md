# Phase 1: Data Pipeline & Preprocessing Architecture

## 1. Objective
In accordance with the project guidelines for **Phase 1: Dataset Understanding**, this pipeline was built to ingest, clean, and standardize the raw news dataset. The goal was to create a consistent data loader, perform statistical analysis, and generate the machine-learning-ready splits required for the NewsSumm system.

## 2. Pipeline Architecture
The data processing workflow transforms raw Excel data into JSON Lines (`.jsonl`) format through four distinct stages:

### Stage 1: Ingestion
* **Source:** Raw Excel Dataset (`.xlsx`).
* **Loader Script:** `newssumm_dataset.py`
* **Logic:** Uses `pandas` to load the dataframe and verifies the existence of critical columns (`Articles`, `Summary`, `Id`).

### Stage 2: Preprocessing & Cleaning
To prepare the text for Transformer models (LED/PRIMERA), we applied the following normalization rules:
* **Noise Removal:** Stripped extraneous whitespace, tabs (`\t`), and non-printable characters using Regex.
* **Cluster Formatting:** Grouped related articles into a single input sequence to support Multi-Document Summarization (MDS).
* **Delimiter:** Individual articles within a cluster are separated by a special token (e.g., ` ||| ` or ` </s> `) to help the model distinguish sources.

### Stage 3: Statistical Analysis & Tokenization
We analyzed the dataset to determine model constraints and hyperparameters:
* **Tokenizer:** Hugging Face `AutoTokenizer` (aligned with `allenai/led-base-16384`).
* **Metrics Calculated:**
    * *Article Count Distribution:* Analyzed the number of source documents per event.
    * *Token Length Distribution:* Calculated total input length to set the `max_model_length`.
* **Visualizations:** Generated distribution plots saved to `docs/plots/`.

### Stage 4: Stratified Partitioning
The processed data was split into standard machine learning partitions:
* **Training Set (80%):** Used for model fine-tuning.
* **Validation Set (10%):** Used for hyperparameter tuning and loss monitoring.
* **Test Set (10%):** A held-out set strictly for final ROUGE and BERTScore evaluation.

---

## 3. Output Data Schema
The pipeline serializes data into **JSON Lines**, the standard format for Hugging Face `datasets`.

**File Locations:**
* `dataset/train.jsonl`
* `dataset/val.jsonl`
* `dataset/test.jsonl`

**JSON Entry Structure:**
```json
{
  "id": "cluster_unique_id",
  "articles": [
    "Full text of Article 1...",
    "Full text of Article 2..."
  ],
  "summary": "Human-written abstractive summary of the event."
}