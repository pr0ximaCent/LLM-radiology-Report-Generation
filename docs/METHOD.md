# Method in detail

## 1. Phrases

Each findings section is cut at full stops, commas, "but" and "and". Every piece is reduced to its core:

| Kind | Report text | Phrase |
|---|---|---|
| Present | "Mild left basilar atelectasis" | `atelectasis` |
| Absent | "No pleural effusion" | `no pleural effusion` |
| Normal | "The heart size is normal" | `heart size normal` |

Removed on the way: severity and side ("mild", "left"), comparisons with earlier scans ("unchanged", "improved"), and filler words.

Phrases with an MPNet similarity of at least 0.90 are merged. The most frequent wording represents the group.

**Lists after "no".** Cutting at commas separates "no" from later items in a list:

| "No consolidation, pneumothorax, or effusion" | Phrases |
|---|---|
| Default, as in the original run | `no consolidation`, `pneumothorax`, `or effusion` |
| `--carry-negation` | `no consolidation`, `no pneumothorax`, `no effusion` |

With the switch, "no" stays active until the sentence ends or a piece starts a new statement ("..., and the heart **is** enlarged").

## 2. Image and phrase vectors

| Model | Input | Output |
|---|---|---|
| RAD-DINO | X-ray | 196 patch vectors (14 x 14) and one summary vector |
| BiomedCLIP | X-ray or text | One vector in a shared image-text space |
| MPNet `all-mpnet-base-v2` | Phrase | One vector with 768 numbers |

All three stay frozen. Image vectors are computed once and saved.

## 3. First stage

A two-layer network maps each patch, joined with the BiomedCLIP vector of the whole image, into the MPNet space. A phrase gets the score of its best-matching patch, and the top 50 become candidates.

**Training targets.** For every finding present in a study, the most frequent phrase that states it is a target, with at most 4 per study. Normal studies get one normal phrase and count 0.3 times as much, because most studies are normal.

**Loss.** InfoNCE with several targets. Phrases with similar wording but a different finding count 3 times as much, so the network learns to tell them apart.

**Image prior.** BiomedCLIP estimates how well each of 14 standard findings fits the image. The estimate can move matching candidates up (`prior_fused`). It had almost no effect.

## 4. Second stage: the reranker

Input per candidate: MPNet vector, frequency in the training reports, and rank in the first stage. All are mapped to 256 numbers and added.

Two blocks follow. In each block $b$:

$$x \leftarrow x + \tanh(g_b)\cdot\text{SelfAttention}(x)$$

$$x \leftarrow x + \tanh(h_b)\cdot\text{CrossAttention}(x, \text{image patches})$$

$$x \leftarrow x + \text{FeedForward}(x)$$

The gates $g_b$ and $h_b$ start at 0, so attention is off at first. A linear layer gives one score per candidate.

**Labels.** A candidate is right if its similarity to a phrase of the real report is at least 0.85.

**Loss.** Right or wrong for each phrase, plus the order of the list:

$$L = \text{BCE} + 0.3\cdot\text{ListNet}$$

**Settings:** AdamW, learning rate 1e-4, 30 epochs, batch size 16, 4 attention heads.

## 5. Writing the report

Qwen2.5-7B-Instruct gets the top 10 phrases and one worked example, and answers in JSON. All methods share the same prompt and settings, so only the phrases differ: no sampling, repetition penalty 1.15, no repeated 3-word sequences, 30 to 150 new tokens.

## 6. Scores

| Level | Score |
|---|---|
| Phrases | Precision, recall and F1 for the top 3, 5, 7 and 10; studies with an unconfirmed finding; real findings kept |
| Reports | ROUGE-L, CheXbert F1, share of reports with unsupported content |
| Comparison | Bootstrap over studies, 1,000 rounds, 95% interval |

## What differs from the original notebooks

| Topic | Notebooks | This repo |
|---|---|---|
| Layout | Two long notebooks | Package, tests, command line |
| Phrase rules | | Same output on all 3,199 reports |
| Lists after "no" | Cut at commas | Same by default, with a switch |
| RadGraph scores | Included | Left out, needs older library versions |
| Experiments that were dropped | Included | Left out, see the experiment log |
