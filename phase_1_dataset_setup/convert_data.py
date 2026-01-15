import pandas as pd
import json
import os
import random

def convert_excel_to_jsonl():
    input_path = os.path.join("data", "newssumm dataset.xlsx")
    
    if not os.path.exists(input_path):
        print(f"ERROR: {input_path} not found.")
        return

    print(f"Reading {input_path}...")
    df = pd.read_excel(input_path)
    
    clusters = []
    print("Processing rows...")
    
    for index, row in df.iterrows():
        text = str(row.get('article_text', '')).strip()
        summary = str(row.get('human_summary', '')).strip()
        if not text or not summary:
            continue
        clusters.append({
            'cluster_id': f"id_{index}",
            'articles': [text],
            'summary': summary
        })

    print(f"Processed {len(clusters)} valid samples.")

    random.seed(42)
    random.shuffle(clusters)
    
    n = len(clusters)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)

    train = clusters[:train_end]
    val = clusters[train_end:val_end]
    test = clusters[val_end:]

    def save(data, name):
        path = os.path.join("data", name)
        with open(path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item) + '\n')
        print(f"Created {name}: {len(data)} samples")

    save(train, 'train.jsonl')
    save(val, 'val.jsonl')
    save(test, 'test.jsonl')
    print("\nSUCCESS! You can now run 'python -m phase_1_dataset_setup.newssumm_dataset'")

if __name__ == "__main__":
    convert_excel_to_jsonl()
