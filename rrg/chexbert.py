"""CheXbert: a trained labeller that reads which findings a report states.

Compares generated and real reports finding by finding. Downloads the published
checkpoint (about 1.3 GB) on first use.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from .encode import device

CLASSES = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
           "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture",
           "Support Devices", "No Finding"]
FIVE = [CLASSES.index(c) for c in ("Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion")]


class CheXbert(nn.Module):
    def __init__(self):
        super().__init__()
        from huggingface_hub import hf_hub_download
        from transformers import BertConfig, BertModel, BertTokenizer
        self.bert = BertModel(BertConfig.from_pretrained("bert-base-uncased"))
        self.linear_heads = nn.ModuleList([nn.Linear(768, 4) for _ in range(13)] + [nn.Linear(768, 2)])
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        saved = torch.load(hf_hub_download("StanfordAIMI/RRG_scorers", "chexbert.pth"), map_location="cpu",
                           weights_only=False)
        state = {k.removeprefix("module."): v for k, v in saved["model_state_dict"].items()}
        missing, unexpected = self.load_state_dict(state, strict=False)
        if [k for k in (*missing, *unexpected) if "position_ids" not in k]:
            raise RuntimeError("CheXbert checkpoint did not load completely")
        self.to(device()).eval()

    @torch.no_grad()
    def label(self, reports, batch=32):
        """1 where a finding is stated as present, one row per report."""
        out = []
        for i in range(0, len(reports), batch):
            text = [" ".join(r.split()) for r in reports[i:i + batch]]
            x = self.tokenizer(text, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device())
            first = self.bert(input_ids=x["input_ids"], attention_mask=x["attention_mask"])[0][:, 0]
            out.append(torch.stack([h(first).argmax(1) == 1 for h in self.linear_heads], 1).cpu().numpy())
        return np.concatenate(out).astype(int)


def chexbert_scores(labels, reference):
    findings, real = labels[:, :13], reference[:, :13]
    both = (findings & real).sum()
    return {
        "chexbert_f1_14": f1_score(reference, labels, average="micro", zero_division=0),
        "chexbert_f1_5": f1_score(reference[:, FIVE], labels[:, FIVE], average="micro", zero_division=0),
        "abnormal_precision": both / max(findings.sum(), 1),
        "abnormal_recall": both / max(real.sum(), 1),
    }
