# Experiment log

How the project developed. The phrase rules and the candidate lists changed between stages, so **numbers from different stages cannot be compared with each other**. The final numbers are in the [README](../README.md#results).

## 1. Zero-shot lookup

BiomedCLIP without any training found few of the right phrases (recall of the top 50 about 0.05). This led to a trained first stage.

## 2. Trained first stage

RAD-DINO vectors mapped into the MPNet phrase space did much better: recall of the top 50 about 0.29 when similar wording counts, 0.17 for exact matches.

## 3. The reranker made things worse at first

**Cause:** the first-stage rank was divided by a different number in training (length of a short labelled list) and in testing (length of the full list). The network learned a scale it never saw again.

**Fix:** divide by the same number both times.

| After the fix | F1, top 5 |
|---|---|
| First stage | 0.195 |
| Best reranker (image attention only) | **0.238** |

Rank and frequency alone explained a large part of the gain.

## 4. Phrases written by a language model

[early_version.ipynb](../notebooks/early_version.ipynb) lets a language model extract the phrases instead of rules. The first stage became much stronger, and reranking no longer helped:

| | Value |
|---|---|
| Recall of the 50 candidates | 0.491 |
| F1, top 5, first stage | **0.523** |
| F1, top 5, reranked | 0.504 |

Reranking seems most useful when the first stage is weak. The final version went back to rules, which are simpler and always give the same result.

## 5. Report writing

| Tried | What happened | Kept |
|---|---|---|
| Strong penalties against repetition | Broken, partly non-English text, ROUGE-L about 0.03 | No |
| Adding the reason for the examination to the prompt | More mentions of other views, no benefit | No |
| Mild repetition penalty, no sampling | Stable text | Yes |

## 6. Final version

Phrase rules, merging at 0.90, patch-based first stage with BiomedCLIP, and the gated reranker. Recall of the 50 candidates is 0.169, and the vocabulary could reach 0.891. The first stage is therefore the main limit.

## What was learned

1. How phrases are built affects everything after it.
2. The first stage loses most of the right phrases before the reranker sees them.
3. Reordering helps, but a simple scorer gets most of the gain.
4. Less unsupported content came together with fewer real findings. Both have to be measured.
