import argparse
import os
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", type=str, default="google/long-t5-tglobal-base")
    p.add_argument("--output_dir", type=str, default="./models/novel_model_out")
    p.add_argument("--input_length", type=int, default=4096)
    p.add_argument("--target_length", type=int, default=256)
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    from transformers import AutoTokenizer, Seq2SeqTrainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq
    import torch
    from models.novel_newssumm_model import NovelNewsSumm
    from phase_1_dataset_setup.newssumm_dataset import NewsSummDataset
    tok = AutoTokenizer.from_pretrained(args.backbone)
    model = NovelNewsSumm(args.backbone)
    try:
        tr = NewsSummDataset("train")
        vl = NewsSummDataset("val")
    except Exception:
        return
    def encode(ds):
        items = []
        for i in range(min(len(ds), 2000)):
            s = ds[i]
            x = " </s> ".join([str(a) for a in s["articles"] if a])
            enc = tok(x, max_length=args.input_length, truncation=True, padding=False)
            lab = tok(s["summary"], max_length=args.target_length, truncation=True, padding=False)
            items.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": lab["input_ids"]})
        return items
    tr_items = encode(tr)
    vl_items = encode(vl)
    class DS(torch.utils.data.Dataset):
        def __init__(self, d):
            self.d = d
        def __len__(self):
            return len(self.d)
        def __getitem__(self, i):
            return self.d[i]
    ds_tr = DS(tr_items)
    ds_vl = DS(vl_items)
    args_tr = Seq2SeqTrainingArguments(output_dir=args.output_dir, per_device_train_batch_size=1, per_device_eval_batch_size=1, num_train_epochs=1, logging_steps=20, save_strategy="epoch", eval_strategy="epoch")
    trainer = Seq2SeqTrainer(model=model, args=args_tr, train_dataset=ds_tr, eval_dataset=ds_vl, tokenizer=tok, data_collator=DataCollatorForSeq2Seq(tok))
    trainer.train()
    model.backbone.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
if __name__ == "__main__":
    main()
