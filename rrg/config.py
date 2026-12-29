"""Every setting in one place. The defaults are the ones used for the reported results."""

from dataclasses import dataclass


@dataclass
class Config:
    data_dir: str = "data/iu-xray"
    out_dir: str = "runs/main"
    seed: int = 42
    val_fraction: float = 0.10
    test_fraction: float = 0.20

    # frozen encoders
    biomedclip: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    raddino: str = "microsoft/rad-dino"
    mpnet: str = "all-mpnet-base-v2"
    patch_grid: int = 14
    image_batch: int = 32

    # phrases
    carry_negation: bool = False  # see rrg/phrases.py
    dedup_threshold: float = 0.90

    # first stage: image -> phrases
    top_k: int = 50
    proj_epochs: int = 60
    proj_lr: float = 5e-4
    proj_temperature: float = 0.05
    proj_batch: int = 32
    patches_per_study: int = 8
    max_positives: int = 4
    normal_weight: float = 0.3
    hard_negative_weight: float = 3.0
    prior_strength: float = 0.15

    # second stage: reranker
    dim: int = 256
    heads: int = 4
    blocks: int = 2
    epochs: int = 30
    lr: float = 1e-4
    batch_size: int = 16
    match_threshold: float = 0.85  # two phrases mean the same above this cosine
    list_weight: float = 0.3

    # report writing
    generator: str = "Qwen/Qwen2.5-7B-Instruct"
    phrases_per_report: int = 10
