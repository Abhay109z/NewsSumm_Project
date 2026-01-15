import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_MAP = {
    "led": "allenai/led-base-16384",
    "primera": "google/primera-multi_news",
    "bigbird": "google/bigbird-pegasus-large-bigpatent",
    "longt5": "google/long-t5-tglobal-base",
    "pegasus": "google/pegasus-multi_news",
    "bart": "facebook/bart-large-cnn",
    "ul2": "google/ul2",
    "prophetnet": "microsoft/prophetnet-large-cnndm",
    "t5": "t5-base",
    "flant5": "google/flan-t5-base"
}

class NewsSummModel(torch.nn.Module):
    def __init__(self, model_key='led'):
        super().__init__()
        if model_key not in MODEL_MAP:
            raise ValueError(f"Unknown model: {model_key}. Available: {list(MODEL_MAP.keys())}")
        self.model_name = MODEL_MAP[model_key]
        self.model_key = model_key
        print(f"⏳ Loading Model: {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self.model.config.num_beams = 2
        self.model.config.max_length = 256
        self.model.config.min_length = 50
        self.model.config.length_penalty = 2.0
        self.model.config.early_stopping = True
        self.model.config.no_repeat_ngram_size = 3
        print(f" {model_key.upper()} loaded successfully.")

    def generate_summary(self, text):
        if "t5" in self.model_key or self.model_key == "ul2":
            text = "summarize: " + text
        if self.model_key in ["led", "primera", "longt5", "bigbird", "ul2"]:
            max_input = 4096
        else:
            max_input = 1024
        inputs = self.tokenizer(text, padding="max_length", truncation=True, max_length=max_input, return_tensors="pt")
        input_ids = inputs.input_ids.to(self.model.device)
        attention_mask = inputs.attention_mask.to(self.model.device)
        global_attention_mask = None
        if self.model_key in ["led", "bigbird"]:
            global_attention_mask = torch.zeros_like(input_ids)
            global_attention_mask[:, 0] = 1
        gen_kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if global_attention_mask is not None:
            gen_kwargs["global_attention_mask"] = global_attention_mask
        summary_ids = self.model.generate(**gen_kwargs)
        return self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)

if __name__ == "__main__":
    test_model = "primera"
    print(f" Initializing NewsSumm with {test_model}...")
    model = NewsSummModel(test_model)
    dummy_text = "The NewsSumm project is benchmarking 10 different AI models. " * 50
    print("\n Generating test summary...")
    try:
        summary = model.generate_summary(dummy_text)
        print(f"Generated Summary: {summary}")
        print("\n SUCCESS: The model is working!")
    except Exception as e:
        print(f" Error: {e}")
