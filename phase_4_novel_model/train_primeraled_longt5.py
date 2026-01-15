import torch
import os
import gc
import argparse
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)
from phase_1_dataset_setup.newssumm_dataset import NewsSummDataset

MODEL_MAP = {
    "led": "allenai/led-base-16384",
    "primera": "google/primera-multi_news",
    "longt5": "google/long-t5-tglobal-base"
}

def train(args):
    model_name = MODEL_MAP[args.model_key]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    try:
        train_ds = NewsSummDataset('train')
        val_ds = NewsSummDataset('val')
    except:
        return
    def encode(ds):
        items = []
        limit = len(ds) if args.max_train_samples is None else args.max_train_samples if ds is train_ds else args.max_eval_samples
        limit = min(len(ds), limit if limit else len(ds))
        for i in range(limit):
            sample = ds[i]
            text = " </s> ".join([str(a) for a in sample['articles'] if a])
            enc = tokenizer(
                text,
                max_length=args.input_length,
                truncation=True,
                padding=False
            )
            lab = tokenizer(
                sample['summary'],
                max_length=args.target_length,
                truncation=True,
                padding=False
            )
            items.append({
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "labels": lab["input_ids"]
            })
        return items
    train_items = encode(train_ds)
    val_items = encode(val_ds)
    class SimpleDataset(torch.utils.data.Dataset):
        def __init__(self, data):
            self.data = data
        def __getitem__(self, idx):
            return self.data[idx]
        def __len__(self):
            return len(self.data)
    hf_train = SimpleDataset(train_items)
    hf_val = SimpleDataset(val_items)
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        predict_with_generate=True,
        logging_steps=50,
        save_total_limit=1,
        remove_unused_columns=False,
        push_to_hub=False,
        use_mps_device=True if (torch.backends.mps.is_available() and args.device == "mps") else False,
        no_cuda=True if args.device == "cpu" else False
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=hf_train,
        eval_dataset=hf_val,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )
    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    gc.collect()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_key", type=str, choices=list(MODEL_MAP.keys()), default="led")
    p.add_argument("--output_dir", type=str, default="./newssumm_finetuned_led")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--input_length", type=int, default=4096)
    p.add_argument("--target_length", type=int, default=256)
    p.add_argument("--max_train_samples", type=int, default=256)
    p.add_argument("--max_eval_samples", type=int, default=64)
    p.add_argument("--device", type=str, choices=["cpu","mps","cuda"], default="cpu")
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    train(args)

if __name__ == "__main__":
    main()
