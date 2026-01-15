import pandas as pd
import json
import os
import random

def convert_excel_to_jsonl():
    candidates = [
        os.path.join("data", "NewsSumm Dataset.xlsx"),
        os.path.join("data", "newssumm dataset.xlsx"),
        os.path.join("data", "NewsSumm Dataset.csv"),
        os.path.join("data", "newssumm dataset.csv"),
    ]
    input_path = None
    for c in candidates:
        if os.path.exists(c):
            input_path = c
            break
    if not input_path:
        print("ERROR: No dataset file found in data/. Expected one of:", candidates)
        return

    print(f"Reading {input_path}...")
    try:
        if input_path.lower().endswith(".xlsx"):
            df = pd.read_excel(input_path)
        else:
            df = pd.read_csv(input_path)
    except Exception as e:
        print(f"ERROR reading {input_path}: {e}")
        return
    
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
