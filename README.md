# Second-Stage Cross-Modal Phrase Reranking for Retrieval-Augmented Radiology Report Generation

This repository contains our research on **second-stage phrase reranking for retrieval-augmented chest X-ray radiology report generation (RRG)**.

Our starting point is the retrieval-augmented paradigm used by **RA-RRG**, where clinically meaningful key phrases are retrieved from a training database and then passed to an LLM to generate a report. We study whether a second-stage reranking step can improve the quality of the retrieved phrases before generation.

The project is intentionally resource-aware: our experiments use the **IU X-Ray / Open-i dataset**, a small train/test setting compared with MIMIC-CXR, frozen pretrained encoders, lightweight trainable components, and **Qwen2.5-7B-Instruct in 4-bit quantization on 2× NVIDIA T4 GPUs**.

---

## 1. Research Question

> **Can a second-stage, image-aware reranker improve the clinical relevance of retrieved key phrases and the downstream quality of retrieval-augmented radiology reports?**

We investigate this question progressively rather than assuming that a more complex reranker is automatically better. Our experiments examine:

- phrase construction and canonicalization,
- image-to-phrase retrieval,
- second-stage candidate reranking,
- end-to-end report generation,
- input-agnostic hallucination/faithfulness signals, and
- ablations that separate the contribution of attention from simple ranking priors.

---

## 2. Core Pipeline

### Baseline

```text
Chest X-ray
    ↓
First-stage image-to-phrase retrieval
    ↓
Top-M phrases
    ↓
Qwen2.5-7B-Instruct
    ↓
Generated radiology report
```

### Ours

```text
Chest X-ray
    ↓
First-stage image-to-phrase retrieval
    ↓
Top-50 candidate phrases
    ↓
Second-stage reranker
    ↓
Top-M phrases
    ↓
Qwen2.5-7B-Instruct
    ↓
Generated radiology report
```

The reranker jointly processes candidate phrase representations and image representations, while also receiving first-stage ranking/frequency features.

---

## 3. Dataset

We use the **IU X-Ray / Open-i** dataset because it was accessible within our compute and data-access constraints.

Current usable setting:

| Split | Studies |
|---|---:|
| Train | 2,241 |
| Validation | 319 |
| Test | 639 |
| **Total** | **3,199** |

The split is performed at the `uid` level to avoid overlap between train, validation, and test studies. We use frontal studies for the main experiments.

### Why IU X-Ray?

The main reference systems we build from, including RA-RRG, use MIMIC-CXR at substantially larger scale. Our experiments instead investigate what can be achieved in a smaller-data and lower-compute regime. This changes the absolute benchmark setting, so historical and external benchmark numbers are interpreted as context rather than direct apples-to-apples comparisons.

---

## 4. Phrase Construction

### Rule-based extraction

We first extract compact concepts from the FINDINGS section using rules that:

- remove comparison/history terms such as `prior`, `unchanged`, `stable`, `increased`, `decreased`, and similar expressions,
- preserve clinically meaningful negation,
- separate normal findings from true negation,
- remove non-essential severity/laterality modifiers, and
- reduce report clauses to reusable finding concepts.

This substantially reduces the amount of input-agnostic information passed downstream.

### MPNet semantic deduplication

We then encode candidate phrases using **MPNet (`all-mpnet-base-v2`)** and merge highly similar phrases using cosine similarity. A similarity threshold of **0.92** was used in the main canonicalization workflow.

This helped convert noisy, fragmented phrase extraction into a smaller reusable concept vocabulary.

### Qwen canonicalization experiment

We also explored Qwen-based phrase canonicalization. It produced a stronger retrieval configuration in one experiment, but we did not adopt that version as the final pipeline because we favored the simpler rule-based + semantic-dedup approach for the main study.

---

## 5. Image Representation and Retrieval

We evaluated several image-to-phrase retrieval strategies.

### BiomedCLIP baseline

Zero-shot BiomedCLIP retrieval was weak:

```text
Recall@50 ≈ 0.048
```

This motivated a learned retrieval projection.

### RAD-DINO → MPNet projection

We use **RAD-DINO** as the image encoder and learn a projection into the **MPNet phrase embedding space**.

The retrieval model uses a multi-positive contrastive objective and experiments with false-negative-aware supervision.

One of our strongest early retrieval configurations reached approximately:

```text
Soft Recall@50  ≈ 0.293
Exact Recall@50 ≈ 0.168
```

The same retrieval family was later reconfigured as the phrase vocabulary and candidate construction evolved. The latest experiments report approximately:

```text
Soft Recall@50 ≈ 0.169
```

with a soft oracle ceiling of approximately **0.891**.

The gap between actual retrieval and oracle coverage is one of the clearest findings of the project: **first-stage image-to-phrase retrieval remains a major bottleneck.**

### Global vs. patch retrieval

We evaluated both global RAD-DINO representations and patch-level retrieval. Global retrieval was substantially stronger in an early comparison; later patch-based variants were retained as diagnostic experiments rather than treated as a guaranteed improvement.

### Encoder fusion and pathology prior

We also tested additional retrieval refinements, including encoder fusion and a pathology/classifier prior. The pathology prior did not change latest soft Recall@50:

```text
Retrieval     = 0.169
Prior-fused   = 0.169
Δ             = 0.000
```

These experiments helped identify that the dominant limitation is candidate coverage rather than simply adding more prior information.

---

## 6. Second-Stage Reranker

The reranker receives the **Top-50 candidates** from the first-stage retrieval model.

Conceptually:

```text
Candidate phrase embeddings
          +
Image features
          +
First-stage rank/frequency features
          ↓
Candidate scoring / reranking
          ↓
Top-M phrases
```

The model family includes:

- candidate projection,
- self-attention across candidate phrases,
- cross-attention from candidate phrases to image features,
- rank/frequency feature fusion, and
- gated residual branches.

The training objective combines binary classification with a ListNet component.

---

## 7. Important Implementation Discovery: Rank-Feature Normalization Bug

Our first reranker experiments underperformed the retrieval baseline. We traced a major implementation inconsistency to the rank feature.

During training, rank normalization used the size of the short labeled candidate list, while evaluation normalized rank over the full candidate list. This meant the model learned a ranking scale that did not match the scale it saw at inference.

We fixed the normalization so training and evaluation used the same candidate-count convention.

This produced our first clear post-fix reranking gain:

| Variant | F1@5 |
|---|---:|
| First-stage baseline | 0.195 |
| Best early `-self` / cross-only | **0.238** |
| Absolute change | **+0.043** |
| Relative change | **≈ +22%** |

This was an important milestone. It demonstrated that the second-stage reranking idea could improve phrase selection, while the accompanying ablation showed that **rank + frequency features explained a large portion of the gain**.

---

## 8. Phrase-Level Results Across Later Experiments

Our later, internally consistent evaluation gives the following result:

| Top-M | Baseline P | Reranked P | Baseline R | Reranked R | Baseline F1 | Reranked F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0.131 | **0.225** | 0.063 | **0.108** | 0.085 | **0.146** |
| 5 | 0.117 | **0.193** | 0.094 | **0.155** | 0.104 | **0.172** |
| 7 | 0.131 | **0.174** | 0.147 | **0.196** | 0.138 | **0.184** |
| 10 | 0.132 | **0.158** | 0.212 | **0.254** | 0.163 | **0.195** |

In this configuration, reranking improves precision, recall, and F1 at every tested Top-M.

At M=5:

```text
F1: 0.104 → 0.172
Δ:  +0.068
```

At M=10:

```text
F1: 0.163 → 0.195
Δ:  +0.032
```

The project also contains earlier configurations with different phrase vocabularies and retrieval setups. Those are retained as historical diagnostics and are not treated as directly interchangeable with the latest configuration.

---

## 9. Reranker Ablation: What Actually Produced the Gain?

The latest three-seed ablation is:

| Variant | F1@5 |
|---|---:|
| Full self + cross | 0.174 ± 0.003 |
| Cross only | 0.183 ± 0.005 |
| Text only (`-cross`) | **0.214 ± 0.002** |
| MLP only (`-self -cross`) | **0.212 ± 0.001** |
| First-stage baseline | 0.104 |

This gives us an important methodological finding:

> The **reranking stage** is consistently useful relative to the first-stage baseline, but the full self-attention + cross-attention architecture is not required to obtain the gain.

The results also reinforce the earlier post-fix finding that **simple rank/frequency information is a major source of the improvement**.

We therefore treat cross-modal attention as one explored mechanism inside the reranker rather than claiming that attention alone explains the performance gain.

---

## 10. End-to-End Report Generation

For final report generation we use **Qwen2.5-7B-Instruct in 4-bit quantization**.

The latest controlled experiment was run on the same 639-study test set for baseline, reranked, and prior-fused conditions.

### Latest ROUGE-L

| Condition | ROUGE-L |
|---|---:|
| Baseline | 0.163680 |
| Reranked | **0.188319** |
| Prior-fused | 0.164750 |
| Reranked − baseline | **+0.024639** |
| Relative change | **≈ +15.1%** |

Our peak ROUGE-L in this project is therefore **0.1883**.

This remains distinct from external RA-RRG results, such as the reported **26.3 ROUGE-L** on its frontal MIMIC-CXR setting, because the datasets, splits, retrieval formulations, phrase construction, and generation protocols differ substantially. fileciteturn49file3

We use the external number as methodological context rather than as an apples-to-apples benchmark.

---

## 11. Faithfulness / Input-Agnostic Hallucination Analysis

One of our extensions is to explicitly measure **input-agnostic information** in generated reports.

The analysis is inspired by the same clinical concern emphasized in recent factual RRG work: a single image cannot justify information such as unsupported prior comparisons, procedures, communications, or view references.

Our latest diagnostic gives:

| Diagnostic | Baseline | Reranked | Absolute change |
|---|---:|---:|---:|
| ANY input-agnostic category | 0.667 | **0.380** | **−0.287** |
| `view` category | 0.648 | **0.376** | **−0.272** |

Thus the latest reranked reports show a substantial reduction in detected input-agnostic content.

We interpret this as a **faithfulness-oriented diagnostic**, not as definitive clinical ground truth. The reranked reports are also somewhat shorter and more templated, so omission and compression can contribute to the reduction. This is why we report the diagnostic together with ROUGE-L and phrase-level retrieval rather than treating it as a stand-alone measure of clinical correctness.

For comparison, LLM-RG4 introduced an explicit quantitative hallucination metric based on the percentage of reports containing input-agnostic information; in its conventional single-view setting it reported a hallucination rate of about **1.4%** for its model. fileciteturn48file0L385-L390

Our contribution in this project is to add a similar **quantitative faithfulness-oriented evaluation dimension to a retrieval-based RRG pipeline**, alongside the retrieval and generation metrics.

---

## 12. Generation-Control Experiments

We also tested generation settings because the LLM can otherwise dominate the downstream result.

### Aggressive repetition control

A more aggressive decoding configuration produced malformed, non-English, and JSON-like outputs and reduced ROUGE-L to approximately:

```text
ROUGE-L ≈ 0.028
```

We therefore rolled back to the more stable decoding configuration used in the final controlled comparison.

### Indication injection

We experimented with injecting the IU indication into the generation prompt. This increased `view` references and did not provide the expected benefit, so we reverted the change.

These experiments reinforced an important methodological principle: **generation settings must be held constant when comparing baseline and reranked retrieval.**

---

## 13. Why Our Resource-Constrained Setup Matters

The reference systems motivating this work were designed around much larger datasets and compute budgets. For example, RA-RRG reports training on hundreds of thousands of MIMIC-CXR images and evaluates large-scale multimodal retrieval and RAG configurations. fileciteturn46file0L397-L430

We instead worked with:

- **3,199 usable IU studies**,
- **2,241 training studies**,
- **2× NVIDIA T4 GPUs**,
- frozen pretrained encoders,
- lightweight trainable projection/reranking modules, and
- **Qwen2.5-7B in 4-bit quantization**.

This constrained setting motivated several design choices:

1. We reused strong pretrained medical representations instead of training large vision-language encoders from scratch.
2. We separated retrieval and reranking so expensive cross-modal computation is applied only to the Top-50 candidates.
3. We used a lightweight open model for report generation instead of relying on very large closed models.
4. We focused on diagnosing the bottleneck and isolating the value of reranking instead of attempting to reproduce every component of a full MIMIC-scale pipeline.

Our results show that a useful second-stage retrieval refinement can still be studied and quantified under substantially lower computational requirements.

---

## 14. Relationship to RA-RRG

RA-RRG provides the main methodological starting point for our work. It explicitly argues that accurate key-phrase retrieval is central to RRG and uses phrase extraction to remove comparison-related information before generation. fileciteturn46file0L67-L98

Our experiments extend that retrieval-augmented idea in a different direction:

```text
RA-RRG-style retrieval
        ↓
Top-K candidate phrases
        ↓
NEW: second-stage reranking
        ↓
Top-M image-relevant phrases
        ↓
LLM generation
```

The key research question is therefore not whether retrieval-augmented RRG is useful in general, but whether **candidate refinement after first-stage retrieval can further improve the information supplied to the generator**.

---

## 15. Relationship to LLM-RG4

LLM-RG4 is particularly relevant to our faithfulness analysis because it explicitly distinguishes information that is inferable from the available input from input-agnostic content and reports a dedicated hallucination metric. fileciteturn48file0L33-L43 fileciteturn48file0L385-L390

Our setting differs in two important ways:

- We operate a **retrieval-augmented** pipeline rather than training the LLM-RG4 architecture.
- Our hallucination diagnostic is used to analyze generated reports produced from retrieved phrases, allowing us to ask whether improved candidate selection changes the amount of input-agnostic information produced downstream.

This creates a complementary evaluation perspective: **retrieval quality, report quality, and faithfulness can be examined together.**

---

## 16. What We Learned

Our experiments lead to four main findings.

### Finding 1 — Phrase construction strongly controls retrieval quality

Canonicalization and semantic deduplication substantially changed the reuse and retrievability of clinical concepts. The quality of the phrase database is therefore a first-order design choice.

### Finding 2 — First-stage retrieval remains the main bottleneck

The gap between actual Recall@50 and the soft oracle ceiling shows that much clinically relevant information remains present in the database but is not reached by the image-to-phrase retriever.

### Finding 3 — Second-stage reranking improves candidate selection

After correcting the rank-feature normalization bug, the reranker produced clear phrase-level improvements, and the latest configuration improves precision, recall, and F1 at M=3, 5, 7, and 10.

### Finding 4 — The simplest reranking signals explain much of the gain

Our ablations show that text/rank/frequency-aware variants can match or exceed the full self+cross architecture. This indicates that the important contribution is **candidate refinement after retrieval**, not necessarily architectural complexity.

---

## 17. Current Best Results at a Glance

| Component | Baseline / reference | Our result | Betterment observed |
|---|---:|---:|---|
| Zero-shot image retrieval | BiomedCLIP ≈ 0.048 Recall@50 | RAD-DINO→MPNet ≈ **0.293 soft Recall@50** (early best) | Learned medical image→phrase alignment substantially improved retrieval |
| Early reranking milestone | 0.195 F1@5 | **0.238 F1@5** | **+0.043 absolute / ≈22% relative** |
| Latest phrase retrieval, M=5 | 0.104 F1 | **0.172 F1** | **+0.068 absolute** |
| Latest phrase retrieval, M=10 | 0.163 F1 | **0.195 F1** | **+0.032 absolute** |
| Latest report generation | 0.163680 ROUGE-L | **0.188319** | **+0.024639 / ≈15.1% relative** |
| Latest input-agnostic diagnostic | 0.667 | **0.380** | **−0.287 absolute** |
| Latest `view` diagnostic | 0.648 | **0.376** | **−0.272 absolute** |
| Retrieval ceiling | Actual soft Recall@50 0.169 | Soft oracle ≈ **0.891** | Large recoverable retrieval gap remains |

---

## 18. Reproducibility

The main experiment is designed around the following fixed components:

```text
Dataset: IU X-Ray / Open-i
Split: UID-level 70/10/20
Image encoder: RAD-DINO
Text encoder: MPNet all-mpnet-base-v2
Candidate pool: Top-50
Reranker: lightweight second-stage scorer
Generator: Qwen2.5-7B-Instruct, 4-bit
Test studies: 639
Main seeds: 42 for the primary configuration; multi-seed reranker ablations
```

### Reproducing the experiment

1. Prepare the IU X-Ray dataset in the expected directory structure.
2. Install the Python dependencies listed in the environment file / notebook.
3. Run data loading and UID-level splitting.
4. Build canonical phrase vocabulary and MPNet embeddings.
5. Encode images with RAD-DINO and cache features.
6. Train the image→phrase projection.
7. Build Top-50 retrieval candidates.
8. Train the second-stage reranker.
9. Generate baseline and reranked reports with the same Qwen prompt and decoding configuration.
10. Evaluate phrase retrieval, ROUGE-L, and the input-agnostic faithfulness diagnostic.

Cached features and generated reports can be reused to avoid unnecessary GPU recomputation.

---

## 19. Repository Structure

A suggested organization is:

```text
.
├── README.md
├── notebooks/
│   └── ranker-17-sept-11pm.ipynb
├── src/
│   ├── data.py
│   ├── phrase_extraction.py
│   ├── retrieval.py
│   ├── reranker.py
│   ├── generation.py
│   └── evaluation.py
├── configs/
│   └── experiment.yaml
├── results/
│   ├── phrase_retrieval/
│   ├── report_generation/
│   └── ablations/
└── docs/
    └── experiment_record.md
```

The exact folder layout can be adapted to the final repository structure.

---

## 20. Citation

If you use this work, please cite the project paper once available.

Relevant starting points for this research include:

**RA-RRG — Leveraging LLMs for Multimodal Retrieval-Augmented Radiology Report Generation via Key Phrase Extraction**

```text
https://arxiv.org/abs/2504.07415
```

**LLM-RG4 — Flexible and Factual Radiology Report Generation across Diverse Input Contexts**

```text
https://arxiv.org/abs/2412.12001
```

---

## 21. Status

This repository documents an ongoing experimental study. The current results establish a clear second-stage reranking signal, a measurable downstream ROUGE-L improvement, and a quantitative input-agnostic faithfulness diagnostic under a resource-constrained IU X-Ray setting.

The strongest current interpretation is that **retrieval candidate refinement is useful, while first-stage retrieval coverage and simple rank/frequency priors remain important limiting factors**.

The code and experiment record should therefore be read as a research study of **retrieval quality, candidate refinement, and downstream faithfulness**, rather than as a claim that a single architectural component explains every observed improvement.
