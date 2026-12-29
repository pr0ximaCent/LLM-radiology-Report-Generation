# Choosing the Right Phrases for AI-Written Chest X-ray Reports

**A system looks up short phrases that fit an X-ray, puts the best ones first, and lets a language model turn them into a report. This project studies the step in the middle: putting the best phrases first.**

![Framework](assets/framework.png)

| | |
|---|---|
| **Task** | Write the findings section of a chest X-ray report |
| **Idea** | A small second-stage network reorders 50 candidate phrases while looking at the image |
| **Data** | IU X-Ray, 3,199 studies with one frontal image each |
| **Trained parts** | Two small networks. All large models stay frozen. |
| **Hardware** | Two NVIDIA T4 cards |

| Main results on 639 test studies | First stage only | With reranking |
|---|---|---|
| Phrase F1, top 5 | 0.104 | **0.172** |
| Report overlap with the real report (ROUGE-L) | 0.164 | **0.188** |
| Reports with content one image cannot support | 66.7% | **38.0%** |
| Real findings still mentioned, top 5 phrases | **57.5%** | 20.4% |
| Agreement on 5 key findings (CheXbert-5 F1) | **0.268** | 0.157 |

Reranked reports are closer to the wording of real reports and contain less unsupported content. They also mention fewer of the real findings. [Results](#results) shows both sides.

## Contents

[The question](#the-question) · [Method](#method) · [Results](#results) · [How to run](#how-to-run) · [Files](#files) · [Ideas for changing it](#ideas-for-changing-it) · [Limitations](#limitations) · [Data](#data)

## The question

A language model that writes a report straight from an image can invent things. One safer way is to first look up short phrases from real reports, such as "no pleural effusion", and let the model write only from those.

The report can then only be as good as the phrases. The first lookup is fast but rough: good phrases are often somewhere among the 50 candidates, but not at the top.

> Does a second look at the candidates, with the image in view, improve the phrases and the final report?

## Method

| Step | What happens | File |
|---|---|---|
| **1. Phrases** | Cut each training report into short phrases and merge near-identical ones | `phrases.py` |
| **2. Encode** | Three frozen models describe images and phrases as vectors | `encode.py` |
| **3. First stage** | A small network maps image patches into the phrase space. The 50 closest phrases become candidates. | `retrieval.py` |
| **4. Second stage** | The reranker scores the 50 candidates and sorts them again | `reranker.py` |
| **5. Write** | A language model turns the top 10 phrases into a findings section | `generate.py` |
| **6. Score** | Phrases and reports are compared with the real report | `metrics.py`, `chexbert.py` |

**Models used:** RAD-DINO and BiomedCLIP for images, MPNet for phrases, Qwen2.5-7B-Instruct in 4-bit for writing.

### Inside the reranker

Each candidate phrase enters with its meaning, how common it is, and its rank in the first stage. Then, twice in a row:

1. **Phrases look at each other** (self-attention), for example to notice repeats
2. **Phrases look at the image** (cross-attention over 196 patches)

Both attention parts sit behind gates that start closed, so the network begins as a simple scorer and opens them only if that helps. It is trained to tell right from wrong phrases and to put right ones first.

Details, formulas and settings: [docs/METHOD.md](docs/METHOD.md).

## Results

All numbers come from the original run on 639 test studies. The tables are also stored as CSV in [results/original_run](results/original_run). The code in this repo is a cleaned-up version of the original notebooks and has not been used for a full new run yet.

### Phrases: more right ones at the top

| Top phrases kept | Precision | Recall | F1 |
|---|---|---|---|
| 3 | 0.131 → **0.225** | 0.063 → **0.108** | 0.085 → **0.146** |
| 5 | 0.117 → **0.193** | 0.094 → **0.155** | 0.104 → **0.172** |
| 7 | 0.131 → **0.174** | 0.147 → **0.196** | 0.138 → **0.184** |
| 10 | 0.132 → **0.158** | 0.212 → **0.254** | 0.163 → **0.195** |

*First stage → reranked.*

### Which part of the reranker matters

| Order of the candidates, top 5 | F1 | Studies with an unconfirmed finding | Real findings kept |
|---|---|---|---|
| First stage | 0.104 | 98.7% | **0.575** |
| Most common phrase first | 0.143 | 99.8% | 0.105 |
| BiomedCLIP similarity | 0.051 | **43.3%** | 0.185 |
| Vote of similar X-rays | 0.189 | 71.4% | 0.145 |
| **Reranker, reported run** | 0.172 | 71.7% | 0.204 |
| Reranker, full (3 seeds) | 0.174 ± 0.003 | 69.0% | 0.233 |
| Reranker without image | **0.214 ± 0.002** | 62.8% | 0.182 |
| Reranker without phrase-to-phrase | 0.183 ± 0.005 | 75.3% | 0.225 |
| Reranker without attention | 0.212 ± 0.002 | 68.1% | 0.181 |

- Reordering helps F1, but the full network is not needed for it. Simpler versions score higher.
- Looking at the image helps with something else: those versions keep more of the real findings (0.23 against 0.18).

### Reports

| Phrases or method | ROUGE-L | RadGraph | CheXbert-14 | CheXbert-5 | Unsupported content |
|---|---|---|---|---|---|
| First stage | 0.164 | 0.135 | 0.304 | **0.268** | 66.7% |
| First stage + image prior | 0.165 | 0.139 | 0.270 | 0.244 | 64.2% |
| Vote of similar X-rays | 0.186 | 0.145 | 0.297 | 0.147 | 44.1% |
| **Reranker** | 0.188 | 0.153 | 0.270 | 0.157 | 38.0% |
| *No language model:* pick 3 fitting sentences | 0.188 | 0.176 | 0.354 | 0.221 | 46.3% |
| *No language model:* copy the report of the most similar X-ray | **0.258** | **0.258** | **0.394** | 0.267 | **33.2%** |

| Reranker minus first stage | Difference | 95% interval |
|---|---|---|
| ROUGE-L | +0.025 | +0.019 to +0.031 |
| Unsupported content | −0.286 | −0.338 to −0.233 |
| CheXbert-14 | −0.034 | −0.079 to +0.009 |
| CheXbert-5 | −0.111 | −0.164 to −0.062 |

**What this says:**

- Reranking clearly improves wording overlap and reduces unsupported content. The drop is not only caused by shorter reports: among 176 studies with equally long reports it is 71.6% → 39.2%.
- It lowers agreement on five key findings, because fewer findings are mentioned at all.
- Copying the report of the most similar X-ray is a strong and simple baseline on this dataset. IU X-Ray has many near-identical normal reports, which favours copying.
- The first stage is the bottleneck. Its 50 candidates cover only 17% of the real phrases, while the vocabulary could cover 89%.

<details>
<summary>What the measures mean</summary>

| Measure | Meaning |
|---|---|
| Precision, recall, F1 | A phrase counts as right if its meaning is close to a phrase in the real report (MPNet similarity of at least 0.85) |
| Unconfirmed finding | At least one selected phrase states a finding that the real report does not state |
| Real findings kept | Share of findings in the real reports that the selected phrases still mention |
| ROUGE-L | Overlap in wording with the real report |
| RadGraph | Overlap in medical terms and how they relate |
| CheXbert-14 / -5 | Agreement on 14 or 5 standard findings, read by a trained labeller |
| Unsupported content | Share of reports that mention earlier scans, procedures, other views or phone calls, found with keyword rules. Real reports: 31.8%. |
</details>

Earlier versions and what was learned on the way: [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md).

## How to run

### 1. Set up

Needs Python 3.10 or newer. Tested with Python 3.12.

```bash
git clone https://github.com/pr0ximaCent/LLM-radiology-Report-Generation.git
cd LLM-radiology-Report-Generation
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux or macOS
pip install -r requirements.txt
```

For an NVIDIA GPU on Windows, install PyTorch with the command from [pytorch.org](https://pytorch.org/get-started/locally/) first.

### 2. Check that it works

```bash
pytest                                            # made-up data, no downloads
```

### 3. Get the data

```bash
python scripts/download_data.py --studies 60      # reports and 60 images, to try things out
python scripts/download_data.py                   # everything, about 14 GB
```

No account needed. More in [data/README.md](data/README.md).

### 4. Run the three steps

```bash
python -m rrg.run phrases      # encode, retrieve, train the reranker, score phrases
python -m rrg.run reports      # write reports with the language model
python -m rrg.run score        # score the reports
```

| Step | Needs | Writes to `runs/main/` |
|---|---|---|
| `phrases` | A GPU helps. Works on a CPU, slowly. | `phrase_scores.csv`, `phrases.json`, trained networks |
| `reports` | NVIDIA GPU | `reports/*.json` |
| `score` | CPU is enough | `report_scores.csv` |

| Option | Meaning |
|---|---|
| `--limit 60` | Use only the first studies |
| `--epochs 5` | Shorter reranker training (default 30) |
| `--image-batch 4` | Fewer X-rays at a time (default 32), for computers with little memory |
| `--seeds 42` | One seed instead of three |
| `--methods first_stage reranker_full_42` | Write reports only for these |
| `--chexbert` | Also score with CheXbert, downloads about 1.3 GB |
| `--carry-negation` | Apply "no" to the whole list it starts, see [Limitations](#limitations) |

RadGraph is not included. It needs its own package and older library versions.

## Files

```
rrg/
  config.py         every setting, with the original values as defaults
  data.py           one frontal image per study, split by study
  phrases.py        reports -> phrases -> vocabulary
  observations.py   keyword rules for 14 standard findings
  encode.py         the three frozen encoders
  retrieval.py      first stage
  reranker.py       second stage (start here)
  baselines.py      simple alternatives to compare with
  generate.py       phrases -> report
  metrics.py        phrase and report scores
  chexbert.py       trained finding labeller
  run.py            the three steps from the command line
scripts/            dataset download
tests/              checks on made-up data
data/               dataset notes. The data is downloaded, not stored here.
docs/               method details and experiment log
notebooks/          an early version of the pipeline
results/original_run/   result tables as CSV
assets/             figures
```

## Ideas for changing it

| Idea | Where |
|---|---|
| Improve the first stage, the largest gap | `retrieval.py`: loss, targets, number of patches |
| Repeat everything with `--carry-negation` | Changes training targets and scores, so compare within one setting |
| Reward keeping findings, not only phrase matches | `rerank_loss` in `reranker.py` |
| Start from the most similar report and correct it with phrases | `copy_nearest_report` in `baselines.py` |
| Try another language model | `generator` in `config.py` |
| Use a larger dataset, such as MIMIC-CXR | A new loader in `data.py` with the same columns |

## Limitations

- **Lists after "no".** Reports are cut at every comma, as in the original run. In "No consolidation, pneumothorax, or effusion" only the first item keeps its "no". The other items then look like findings that are present, which affects training targets, phrase scores and the phrases given to the language model. `--carry-negation` applies the "no" to the whole list. The results above were made without it.
- **Fewer findings.** Reranked reports leave out more real findings. For a medical use, that matters more than wording.
- **Rules, not doctors.** Findings and unsupported content are found with keyword rules. No radiologist rated the reports.
- **Small and mostly normal data.** 3,199 studies from one source. Results may not carry over.
- **Threshold.** With a stricter phrase match (0.90 instead of 0.85), the reranker no longer beats the first stage.
- This is a research project, not a medical tool.

## Data

[IU X-Ray, also called Open-i](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university), CC BY-NC-ND 4.0: non-commercial use, no sharing of changed versions. It is not stored in this repo.
