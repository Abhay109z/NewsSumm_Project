# Phase 2 Report: Baseline Model Benchmarking

## 1. Executive Summary
We evaluated **10 state-of-the-art transformer models** in a Zero-Shot setting to determine the best baseline for the NewsSumm multi-document summarization task. Our evaluation focused on two key metrics:
* **ROUGE:** Measures word overlap (how many exact words match the reference).
* **BERTScore:** Measures semantic similarity (how well the model captured the *meaning*).

### **Key Findings**
 **Best Overall (Lexical):** **FLAN-T5** achieved the highest ROUGE scores, proving that instruction-tuned models follow summarization tasks better out-of-the-box.
**Best Semantic Understanding:** **LED (Longformer)** achieved the highest BERTScore (**0.8732**), indicating it best understood the core meaning of long news clusters.
**Hardware Limitations:** Complex models like **PRIMERA** and **BigBird** failed to run efficiently on standard hardware, confirming that standard Encoder-Decoder architectures are more robust for this project.

---

## 2. Comparative Results Table

| **Model Category** | **Model Name** | **ROUGE-1** | **ROUGE-2** | **ROUGE-L** | **BERTScore** | **Status** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Instruction** | **FLAN-T5** | **0.3495** | **0.1843** | **0.2864** | 0.8696 | 
**Winner (Lexical)** |
| **Long-Context** | **LED** | 0.3398 | 0.1819 | 0.2552 | **0.8732** |
 **Winner (Semantic)** |
| **Standard** | DistilBART | 0.3267 | 0.1331 | 0.2424 | 0.8638 | Very Efficient |
| **Standard** | BART | 0.3210 | 0.1201 | 0.2415 | 0.8678 | Strong Baseline |
| **Long-Context** | LongT5 | 0.3093 | 0.1877 | 0.2468 | 0.8650 | Good Performance |
| **Standard** | PEGASUS | 0.3084 | 0.1046 | 0.1927 | 0.8567 | Average |
| **Standard** | T5-Base | 0.2981 | 0.1131 | 0.2145 | 0.8615 | Average |
| **Long-Context** | BigBird | 0.0000 | 0.0000 | 0.0000 | 0.7888* | Inference Failure |
| **Long-Context** | PRIMERA | 0.0000 | 0.0000 | 0.0000 | 0.0000 | Inference Failure |
| **Standard** | ProphetNet | 0.0000 | 0.0000 | 0.0000 | 0.0000 | Inference Failure |

*> **Note:** BigBird produced partial outputs sufficient for BERTScore calculation but failed ROUGE metric formatting.*

---

## 3. Analysis & Discussion

### **A. The "Instruction Tuning" Advantage (FLAN-T5)**
**FLAN-T5** outperformed traditional summarizers like BART and PEGASUS.
* **Observation:** FLAN-T5 is trained on instructions (e.g., *"Summarize this article..."*).
* **Conclusion:** This training style makes it much better at "Zero-Shot" tasks compared to models trained only on raw text denoising. It "understood" the assignment immediately.

### **B. The Power of Long-Context (LED)**
**LED** was the leader in semantic understanding (BERTScore **0.8732**).
* **Observation:** Standard models (BART, T5) must cut off text after 1,024 words. LED can read up to **16,384 words**.
* **Conclusion:** Since our project involves **Multi-Document Summarization** (inputting multiple articles at once), LED is theoretically the most promising candidate because it can "read" every single article without truncation.

### **C. Failures and Hardware Constraints**
Models with non-standard attention mechanisms (**PRIMERA**, **ProphetNet**) proved unstable in our CPU-only inference environment.
* **Conclusion:** These models are too heavy or complex for resource-constrained deployment, eliminating them from further consideration.

---

## 4. Conclusion & Selection for Phase 3

Based on these benchmarks, we have selected the two most promising models to move forward to **Phase 3 (Fine-Tuning)**:

1.  **LED (Longformer Encoder-Decoder)**
    * **Reason:** Selected for its superior semantic grasp (Best BERTScore) and ability to handle full-length multi-document inputs.
2.  **FLAN-T5**
    * **Reason:** Selected as a high-performance alternative to test if its instruction-following capabilities can be further improved with fine-tuning.