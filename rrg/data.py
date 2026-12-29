"""IU X-Ray (Open-i): one frontal image and one findings text per study."""

from pathlib import Path

import numpy as np
import pandas as pd


def _find(root, name):
    hits = sorted(Path(root).rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found in {root}. Run: python scripts/download_data.py")
    return hits[0]


def load_studies(data_dir, need_images=True):
    """Join images with reports. Keep the first frontal image of each study with findings."""
    reports = pd.read_csv(_find(data_dir, "indiana_reports.csv"), dtype={"uid": str})
    images = pd.read_csv(_find(data_dir, "indiana_projections.csv"), dtype={"uid": str})
    table = images.merge(reports[["uid", "findings"]], on="uid", how="left")
    table["findings"] = table["findings"].fillna("").astype(str).str.strip()
    table = table[(table["findings"] != "") & table["projection"].str.contains("frontal", case=False, na=False)]
    table = table.sort_values("filename").drop_duplicates("uid", keep="first").reset_index(drop=True)
    if need_images:
        folder = next(Path(data_dir).rglob("images_normalized"), Path(data_dir))
        table["image"] = [str(folder / f) for f in table["filename"]]
        table = table[[Path(p).exists() for p in table["image"]]].reset_index(drop=True)
        if table.empty:
            raise FileNotFoundError(f"no X-ray images in {folder}")
    return table


def add_split(table, val_fraction=0.10, test_fraction=0.20, seed=42):
    """70% train, 10% validation, 20% test. A study is never in two parts."""
    uids = table["uid"].unique().tolist()
    np.random.default_rng(seed).shuffle(uids)
    n_test, n_val = int(len(uids) * test_fraction), int(len(uids) * val_fraction)
    part = {u: "test" for u in uids[:n_test]}
    part.update({u: "val" for u in uids[n_test:n_test + n_val]})
    table = table.copy()
    table["split"] = [part.get(u, "train") for u in table["uid"]]
    return table


def rows(table, split):
    return np.flatnonzero((table["split"] == split).to_numpy())
