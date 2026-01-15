import torch
import random
import gc
import os
import numpy as np
from tqdm import tqdm
from rouge_score import rouge_scorer
from bert_score import score as bert_score_func
from phase_1_dataset_setup.newssumm_dataset import NewsSummDataset
from phase_2_baseline_models.model import NewsSummModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"

ALL_MODELS = [
    "led", "primera", "bigbird", "longt5",
    "pegasus", "bart", "ul2", "prophetnet",
    "t5", "flant5"
]

def evaluate_newssumm():
    try:
        dataset = NewsSummDataset('test')
    except:
        return
    num_samples = 5
    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    final_rows = []
    for model_name in ALL_MODELS:
        try:
            model = NewsSummModel(model_name)
            heavy_models = ["bigbird", "longt5", "primera", "prophetnet"]
            if model_name in heavy_models:
                device = torch.device("cpu")
            elif torch.backends.mps.is_available():
                device = torch.device("mps")
            elif torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                device = torch.device("cpu")
            model.model.to(device)
            scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
            rouge1, rouge2, rougeL = [], [], []
            refs, cands = [], []
            for i in tqdm(indices, desc=f"{model_name}"):
                sample = dataset[i]
                reference = sample['summary']
                articles = sample['articles']
                input_text = " </s> ".join([str(a) for a in articles if a])
                try:
                    generated = model.generate_summary(input_text)
                except Exception:
                    short_text = input_text[:4000]
                    try:
                        generated = model.generate_summary(short_text)
                    except:
                        generated = "Summary unavailable"
                if not generated:
                    generated = "."
                refs.append(reference)
                cands.append(generated)
                scores = scorer.score(reference, generated)
                rouge1.append(scores['rouge1'].fmeasure)
                rouge2.append(scores['rouge2'].fmeasure)
                rougeL.append(scores['rougeL'].fmeasure)
            if cands:
                r1 = float(np.mean(rouge1))
                r2 = float(np.mean(rouge2))
                rl = float(np.mean(rougeL))
                try:
                    _, _, F1 = bert_score_func(cands, refs, lang="en", verbose=False)
                    bert = float(F1.mean().item())
                except:
                    bert = 0.0
                try:
                    bs = 100
                    r1_bs = []
                    r2_bs = []
                    rl_bs = []
                    b_bs = []
                    n = len(cands)
                    rng = np.random.default_rng(42)
                    for _ in range(bs):
                        idx = rng.integers(0, n, n)
                        r1_bs.append(float(np.mean(np.array(rouge1)[idx])))
                        r2_bs.append(float(np.mean(np.array(rouge2)[idx])))
                        rl_bs.append(float(np.mean(np.array(rougeL)[idx])))
                        b_bs.append(float(np.mean(np.array(F1.tolist())[idx])) if 'F1' in locals() else 0.0)
                    r1_ci = (float(np.percentile(r1_bs, 2.5)), float(np.percentile(r1_bs, 97.5)))
                    r2_ci = (float(np.percentile(r2_bs, 2.5)), float(np.percentile(r2_bs, 97.5)))
                    rl_ci = (float(np.percentile(rl_bs, 2.5)), float(np.percentile(rl_bs, 97.5)))
                    b_ci = (float(np.percentile(b_bs, 2.5)), float(np.percentile(b_bs, 97.5)))
                except:
                    r1_ci = (r1, r1)
                    r2_ci = (r2, r2)
                    rl_ci = (rl, rl)
                    b_ci = (bert, bert)
            else:
                r1, r2, rl, bert = 0.0, 0.0, 0.0, 0.0
                r1_ci = (0.0, 0.0)
                r2_ci = (0.0, 0.0)
                rl_ci = (0.0, 0.0)
                b_ci = (0.0, 0.0)
            context_len = int(getattr(model.tokenizer, "model_max_length", 0) or 0)
            params = f"beams={getattr(model.model.config, 'num_beams', 0)};max_len={getattr(model.model.config, 'max_length', 0)}"
            training_type = "baseline_inference"
            final_rows.append({
                "model_name": model_name,
                "params": params,
                "context_len": context_len,
                "training_type": training_type,
                "rouge1": r1,
                "rouge2": r2,
                "rougeL": rl,
                "bertscore": bert,
                "rouge1_ci_low": r1_ci[0],
                "rouge1_ci_high": r1_ci[1],
                "rouge2_ci_low": r2_ci[0],
                "rouge2_ci_high": r2_ci[1],
                "rougel_ci_low": rl_ci[0],
                "rougel_ci_high": rl_ci[1],
                "bertscore_ci_low": b_ci[0],
                "bertscore_ci_high": b_ci[1]
            })
            del model
            del scorer
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            gc.collect()
        except Exception as e:
            final_rows.append({
                "model_name": model_name,
                "params": "",
                "context_len": 0,
                "training_type": "baseline_inference",
                "rouge1": 0.0,
                "rouge2": 0.0,
                "rougeL": 0.0,
                "bertscore": 0.0
            })
    try:
        out_dir = "phase_5_benchmark_reporting"
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "newssumm_baselines_scores.csv")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("model_name,params,context_len,training_type,ROUGE1,ROUGE2,ROUGEL,BERTScore\n")
            for row in final_rows:
                f.write(
                    f"{row['model_name']},{row['params']},{row['context_len']},{row['training_type']},{row['rouge1']:.4f},{row['rouge2']:.4f},{row['rougeL']:.4f},{row['bertscore']:.4f}\n"
                )
        out_path_ci = os.path.join(out_dir, "newssumm_baselines_scores_with_ci.csv")
        with open(out_path_ci, "w", encoding="utf-8") as f:
            f.write("model_name,ROUGE1,ROUGE1_CI_LOW,ROUGE1_CI_HIGH,ROUGE2,ROUGE2_CI_LOW,ROUGE2_CI_HIGH,ROUGEL,ROUGEL_CI_LOW,ROUGEL_CI_HIGH,BERTScore,BERTScore_CI_LOW,BERTScore_CI_HIGH\n")
            for row in final_rows:
                f.write(
                    f"{row['model_name']},{row['rouge1']:.4f},{row['rouge1_ci_low']:.4f},{row['rouge1_ci_high']:.4f},{row['rouge2']:.4f},{row['rouge2_ci_low']:.4f},{row['rouge2_ci_high']:.4f},{row['rougeL']:.4f},{row['rougel_ci_low']:.4f},{row['rougel_ci_high']:.4f},{row['bertscore']:.4f},{row['bertscore_ci_low']:.4f},{row['bertscore_ci_high']:.4f}\n"
                )
    except:
        pass

if __name__ == "__main__":
    evaluate_newssumm()
