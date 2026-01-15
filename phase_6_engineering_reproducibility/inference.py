import torch
import random
from phase_1_dataset_setup.newssumm_dataset import NewsSummDataset
from phase_2_baseline_models.model import NewsSummModel

def evaluate_on_real_data():
    try:
        test_ds = NewsSummDataset('test')
    except Exception:
        return
    model = NewsSummModel()
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model.model.to(device)
    idx = random.randint(0, len(test_ds) - 1)
    sample = test_ds[idx]
    articles = sample['articles']
    input_text = " </s> ".join([str(a) for a in articles])
    generated_summary = model.generate_summary(input_text)
    print(generated_summary)

if __name__ == "__main__":
    evaluate_on_real_data()
