import torch
def build_backbone(name):
    from transformers import AutoModelForSeq2SeqLM
    return AutoModelForSeq2SeqLM.from_pretrained(name)
class NovelNewsSumm(torch.nn.Module):
    def __init__(self, backbone_name):
        super().__init__()
        self.backbone = build_backbone(backbone_name)
        hidden = getattr(self.backbone.config, "d_model", 768)
        self.salience_head = torch.nn.Linear(hidden, 1)
    def forward(self, input_ids=None, attention_mask=None, labels=None):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        logits = out.logits
        sal = self.salience_head(logits.mean(dim=1))
        loss = out.loss
        loss = loss + 0.01 * sal.abs().mean()
        return type("Out", (), {"loss": loss, "logits": logits})
