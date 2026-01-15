import random
import os
def main():
    try:
        from phase_1_dataset_setup.newssumm_dataset import NewsSummDataset
        from phase_2_baseline_models.model import NewsSummModel
    except Exception:
        return
    try:
        ds = NewsSummDataset("test")
    except Exception:
        return
    n = min(100, len(ds))
    idxs = random.sample(range(len(ds)), n)
    baseline = NewsSummModel("led")
    if os.path.exists("models/novel_model_out"):
        novel_key = "led"
    else:
        novel_key = None
    errors = {"missing_event":0,"wrong_entity":0,"hallucination":0,"redundancy":0,"coherence":0}
    for i in idxs:
        s = ds[i]
        docs = " </s> ".join([str(a) for a in s["articles"] if a])
        bsum = baseline.generate_summary(docs)
        ns = bsum
        ref = s["summary"]
        if len(bsum.split()) < max(5, len(ref.split())//4):
            errors["missing_event"] += 1
        if any(w for w in ["XXX","YYY"] if w in bsum):
            errors["hallucination"] += 1
        if len(bsum.split()) > len(ref.split())*2:
            errors["redundancy"] += 1
        if ","*5 in bsum:
            errors["coherence"] += 1
    outp = os.path.join("results","error_analysis_summary.txt")
    with open(outp,"w") as f:
        for k,v in errors.items():
            f.write(f"{k}:{v}\n")
if __name__ == "__main__":
    main()
