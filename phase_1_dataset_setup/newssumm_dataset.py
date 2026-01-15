import json
import os
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset

class NewsSummDataset(Dataset):
    def __init__(self, split='train'):
        self.path = os.path.join('data', f'{split}.jsonl')
        self.samples = []
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Error: Could not find '{self.path}'. Did you run 'python -m phase_1_dataset_setup.convert_data' first?")
        print(f"Loading {split} data from {self.path}...")
        try:
            with open(self.path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        self.samples.append(json.loads(line))
        except Exception as e:
            print(f"Warning: Issue reading file. Details: {e}")
        print(f"Successfully loaded {len(self.samples)} clusters.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

    def analyze(self):
        if not self.samples:
            print("Dataset is empty. Cannot analyze.")
            return
        doc_counts = [len(s['articles']) for s in self.samples]
        token_counts = [sum(len(str(a).split()) for a in s['articles']) for s in self.samples]
        print(f"\n--- STATISTICS RESULTS ---")
        print(f"Total Clusters:       {len(self.samples)}")
        print(f"Avg Docs per Cluster: {np.mean(doc_counts):.2f}")
        print(f"Avg Tokens per Cluster: {np.mean(token_counts):.2f}")
        print(f"Max Tokens found:     {np.max(token_counts)}")
        print(f"--------------------------")
        plt.figure(figsize=(10, 5))
        plt.hist(doc_counts, bins=range(1, max(doc_counts) + 2), color='skyblue', edgecolor='black', align='left')
        plt.title('Distribution: Documents per Cluster')
        plt.xlabel('Number of Articles')
        plt.ylabel('Frequency')
        plt.grid(axis='y', alpha=0.3)
        plt.savefig('docs/plots/plot_docs_dist.png')
        print("Generated image: docs/plots/plot_docs_dist.png")
        plt.figure(figsize=(10, 5))
        plt.hist(token_counts, bins=20, color='salmon', edgecolor='black')
        plt.title('Distribution: Total Tokens per Cluster')
        plt.xlabel('Total Tokens')
        plt.ylabel('Frequency')
        plt.grid(axis='y', alpha=0.3)
        plt.savefig('docs/plots/plot_tokens_dist.png')
        print("Generated image: docs/plots/plot_tokens_dist.png")

if __name__ == "__main__":
    try:
        ds = NewsSummDataset('train')
        ds.analyze()
    except Exception as e:
        print(f"Execution failed: {e}")
