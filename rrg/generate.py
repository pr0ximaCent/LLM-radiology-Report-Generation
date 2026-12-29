"""Write a findings section from the selected phrases with a frozen language model."""

import json
import re

import torch

from .observations import OBSERVATIONS

SYSTEM = (
    "You are an expert radiology assistant. Generate a coherent chest X-ray FINDINGS section from the given key "
    "phrases. Combine them into natural, well-phrased sentences. Only one image is provided, so avoid any "
    "comparison to prior studies or mentions of previous imaging. Do not introduce findings that are not supported "
    'by the provided key phrases. Write in English only. Output ONLY JSON: {"report": "..."}'
)
EXAMPLE = (
    '["cardiomegaly", "clear lungs", "no pleural effusion", "no pneumothorax"]',
    '{"report": "The cardiac silhouette is enlarged. The lungs are clear. There is no pleural effusion or '
    'pneumothorax."}',
)


def build_messages(phrases, prior=None, minimum=0.12, most=4):
    """The same prompt for every method. Only the phrases change."""
    request = json.dumps(phrases)
    if prior is not None:
        likely = [OBSERVATIONS[i].replace("_", " ") for i in (-prior).argsort() if prior[i] >= minimum][:most]
        if likely:
            request += f"\n\n[image-suggested findings to prioritize if supported: {', '.join(likely)}]"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": EXAMPLE[0]},
            {"role": "assistant", "content": EXAMPLE[1]}, {"role": "user", "content": request}]


def parse_report(answer):
    """Read the report out of the model's JSON, even if the JSON is slightly broken."""
    answer = re.sub(r"```(?:json)?", "", answer, flags=re.I).strip()
    block = re.search(r"\{.*\}", answer, re.S)
    if block:
        try:
            report = str(json.loads(block.group(0)).get("report", "")).strip()
            if report:
                return report
        except (json.JSONDecodeError, AttributeError):
            pass
    quoted = re.search(r'"report"\s*:\s*"([^"]+)"', answer)
    if quoted:
        return quoted.group(1).strip()
    lines = [line.strip() for line in answer.split("\n") if len(line.strip()) > 20]
    return max(lines, key=len) if lines else answer


class ReportWriter:
    def __init__(self, name):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        if not torch.cuda.is_available():
            raise RuntimeError("report writing needs an NVIDIA GPU (the reported runs used two T4 cards)")
        self.tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, device_map="auto", quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")).eval()

    @torch.no_grad()
    def __call__(self, phrases, priors, batch=2):
        """phrases and priors: {study: value}. Returns {study: report}."""
        rows, out = list(phrases), {}
        for start in range(0, len(rows), batch):
            part = rows[start:start + batch]
            prompts = [self.tokenizer.apply_chat_template(build_messages(phrases[i], priors[i]), tokenize=False,
                                                          add_generation_prompt=True) for i in part]
            x = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                               max_length=1024).to(self.model.device)
            y = self.model.generate(**x, max_new_tokens=150, min_new_tokens=30, do_sample=False,
                                    repetition_penalty=1.15, no_repeat_ngram_size=3,
                                    pad_token_id=self.tokenizer.eos_token_id)
            for i, answer in zip(part, self.tokenizer.batch_decode(y[:, x["input_ids"].shape[1]:],
                                                                   skip_special_tokens=True)):
                out[i] = parse_report(answer)
            if start % 100 == 0:
                print(f"  report {start}/{len(rows)}")
        return out
