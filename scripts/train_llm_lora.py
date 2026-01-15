import argparse
import os
import sys
sys.path.append(os.getcwd())
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", type=str, default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--output_dir", type=str, default="./models/llm_lora_out")
    p.add_argument("--input_length", type=int, default=4096)
    p.add_argument("--target_length", type=int, default=256)
    p.add_argument("--max_train_samples", type=int, default=64)
    p.add_argument("--max_eval_samples", type=int, default=16)
    args = p.parse_args()
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        from peft import LoraConfig, get_peft_model
    except Exception:
        print("PEFT or Transformers not available")
        return
    os.makedirs(args.output_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = 0
    model = AutoModelForCausalLM.from_pretrained(args.base_model)
    target = ["q_proj","v_proj"]
    try:
        mt = getattr(model.config, "model_type", "")
        if "gpt2" in mt:
            target = ["c_attn"]
    except Exception:
        pass
    cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, target_modules=target)
    model = get_peft_model(model, cfg)
    try:
        from phase_1_dataset_setup.newssumm_dataset import NewsSummDataset
    except Exception:
        print("Dataset module not available")
        return
    try:
        train_ds = NewsSummDataset("train")
        val_ds = NewsSummDataset("val")
    except Exception:
        print("Dataset not ready")
        return
    def format_sample(s):
        docs = " [DOC] ".join([str(a) for a in s["articles"] if a])
        prompt = "You are a news editor. " + docs
        inputs = tok(prompt, max_length=args.input_length, truncation=True, padding=False, return_tensors="pt")
        labels = tok(s["summary"], max_length=args.target_length, truncation=True, padding=False, return_tensors="pt")
        return {"input_ids": inputs["input_ids"][0], "attention_mask": inputs["attention_mask"][0], "labels": labels["input_ids"][0]}
    train_items = [format_sample(train_ds[i]) for i in range(min(len(train_ds), args.max_train_samples))]
    val_items = [format_sample(val_ds[i]) for i in range(min(len(val_ds), args.max_eval_samples))]
    class DS(torch.utils.data.Dataset):
        def __init__(self, data):
            self.data = data
        def __len__(self):
            return len(self.data)
        def __getitem__(self, i):
            return self.data[i]
    tr = DS(train_items)
    vl = DS(val_items)
    from transformers import Trainer, TrainingArguments, DataCollatorForLanguageModeling
    args_tr = TrainingArguments(output_dir=args.output_dir, per_device_train_batch_size=1, per_device_eval_batch_size=1, num_train_epochs=1, logging_steps=10, save_strategy="epoch", eval_strategy="epoch")
    collator = DataCollatorForLanguageModeling(tok, mlm=False)
    trainer = Trainer(model=model, args=args_tr, train_dataset=tr, eval_dataset=vl, data_collator=collator, tokenizer=tok)
    trainer.train()
    model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
if __name__ == "__main__":
    main()
