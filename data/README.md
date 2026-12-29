# Data

The X-rays and reports are downloaded, not stored in this repo:

```bash
python scripts/download_data.py --text-only     # reports only, about 1 MB
python scripts/download_data.py --studies 60    # reports plus the first 60 images
python scripts/download_data.py                 # everything, about 14 GB
```

Source: [Chest X-rays (Indiana University)](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university) on Kaggle, CC BY-NC-ND 4.0. Patient details were removed by the publisher, and removed words appear as `XXXX`.

```
data/iu-xray/
  indiana_reports.csv         one row per study: findings, impression, ...
  indiana_projections.csv     one row per image: file name, frontal or lateral
  images/images_normalized/   the X-rays as PNG
```

## What is used

1. Keep studies that have a findings section and a frontal image.
2. Keep the first frontal image of each study.
3. Split by study with seed 42.

| Part | Studies |
|---|---|
| Training | 2,241 |
| Validation | 319 |
| Test | 639 |
| **Total** | **3,199** |

## From reports to phrases

| | Count |
|---|---|
| Phrases per report, on average | 6.2 |
| Different phrases in the training reports | 3,340 |
| After merging near-identical ones (similarity of at least 0.90) | 2,522 |

The merged count can differ by a few between library versions.
