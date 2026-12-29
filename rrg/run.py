"""The whole experiment in three steps. Each step saves its results for the next one.

python -m rrg.run phrases      # encode, retrieve 50 candidates, train the reranker, score phrases
python -m rrg.run reports      # write reports with the language model (NVIDIA GPU needed)
python -m rrg.run score        # score the reports

Useful options: --limit 200 (few studies), --epochs 5, --seeds 42 43 44, --carry-negation
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import baselines, metrics
from .config import Config
from .data import add_split, load_studies, rows
from .encode import BiomedCLIP, TextEncoder, device, encode_images
from .observations import label_study
from .phrases import build_vocabulary, canonicalize, extract_phrases
from .reranker import VARIANTS, CandidateFeatures, rerank, train_reranker
from .retrieval import Targets, apply_prior, pathology_prior, retrieve, train_projection


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1), encoding="utf-8")


def read_json(path):
    return {int(k): v for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items()}


def load_table(cfg, limit=None, need_images=True):
    table = load_studies(cfg.data_dir, need_images)
    if limit:
        table = table.head(limit)
    return add_split(table, cfg.val_fraction, cfg.test_fraction, cfg.seed)


def step_phrases(cfg, limit, seeds):
    out, dev = Path(cfg.out_dir), device()
    out.mkdir(parents=True, exist_ok=True)
    table = load_table(cfg, limit)
    found = [extract_phrases(t, cfg.carry_negation) for t in table["findings"]]
    table = table[[bool(p) for p in found]].reset_index(drop=True)
    found, findings = [p for p in found if p], table["findings"].tolist()
    train, test = rows(table, "train"), rows(table, "test")
    print(f"{len(table)} studies: {len(train)} train, {len(rows(table, 'val'))} validation, {len(test)} test")

    embed = TextEncoder(cfg.mpnet)
    vocab, representative = build_vocabulary([found[i] for i in train], embed, cfg.dedup_threshold)
    truth = [canonicalize(p, representative) for p in found]
    train_truth = [truth[i] for i in train]
    print(f"vocabulary: {len(representative)} phrases -> {len(vocab)} after merging")

    clip_images, dino, patches = encode_images(table["image"].tolist(), cfg, out / "features")
    clip = BiomedCLIP(cfg.biomedclip)

    print("first stage: image to phrases")
    vectors = embed(vocab)
    model = train_projection(train, Targets(vocab, vectors, train_truth, cfg.max_positives),
                             [label_study(t) for t in truth], truth, patches, clip_images, cfg, dev)
    candidates = retrieve(model, range(len(table)), vocab, vectors, patches, clip_images, cfg.top_k, dev)
    torch.save(model.state_dict(), out / "projection.pt")
    first = {int(i): candidates[int(i)] for i in test}
    print(f"  recall of the {cfg.top_k} candidates: {metrics.recall_at_k(first, truth, embed, cfg.match_threshold):.3f}")

    prior = pathology_prior(clip_images, clip)
    features = CandidateFeatures(train_truth)
    orders = {
        "first_stage": first,
        "prior_fused": {i: apply_prior(c, prior[i], cfg.prior_strength) for i, c in first.items()},
        "frequency": baselines.by_frequency(first, features),
        "biomedclip": baselines.by_image_text_similarity(first, clip_images, clip.texts),
        "neighbour_vote": baselines.by_neighbour_vote(first, train, dino, truth, embed, cfg.match_threshold),
    }
    print("second stage: reranker")
    for variant in VARIANTS:
        for seed in seeds:
            net = train_reranker(train, candidates, truth, embed, features, patches, cfg, variant, seed, dev)
            torch.save(net.state_dict(), out / f"reranker_{variant}_{seed}.pt")
            orders[f"reranker_{variant}_{seed}"] = rerank(net, test, candidates, embed, features, patches, dev)

    scores = pd.DataFrame([
        {"method": name, "top": top, **metrics.phrase_scores(o, truth, findings, embed, top, cfg.match_threshold)}
        for name, o in orders.items() for top in (3, 5, 7, 10)])
    scores.to_csv(out / "phrase_scores.csv", index=False)
    print(scores[scores["top"] == 5].round(3).to_string(index=False))

    keep = [n for n in orders if not n.startswith("reranker") or n.endswith(f"_{seeds[0]}")]
    save_json(out / "phrases.json", {n: {i: p[:cfg.phrases_per_report] for i, p in orders[n].items()} for n in keep})
    save_json(out / "prior.json", {int(i): prior[i].tolist() for i in test})
    save_json(out / "references.json", {int(i): findings[i] for i in test})
    reports = out / "reports"
    reports.mkdir(exist_ok=True)
    save_json(reports / "copy_nearest.json", baselines.copy_nearest_report(test, train, dino, findings))
    save_json(reports / "pick_sentences.json",
              baselines.pick_sentences(test, train, clip_images, clip.texts, findings))


def step_reports(cfg, methods):
    from .generate import ReportWriter
    out = Path(cfg.out_dir)
    phrases = json.loads((out / "phrases.json").read_text(encoding="utf-8"))
    prior = {i: np.array(p) for i, p in read_json(out / "prior.json").items()}
    writer = ReportWriter(cfg.generator)
    for name in methods or phrases:
        target = out / "reports" / f"{name}.json"
        if not target.exists():
            print(f"writing reports: {name}")
            save_json(target, writer({int(i): p for i, p in phrases[name].items()}, prior))


def step_score(cfg, chexbert):
    out, base = Path(cfg.out_dir), "first_stage"
    reference = read_json(out / "references.json")
    real, table, rouge, flags = list(reference.values()), [], {}, {}
    if chexbert:
        from .chexbert import CheXbert, chexbert_scores
        labeller = CheXbert()
        real_labels = labeller.label(real)
    for path in sorted((out / "reports").glob("*.json"), key=lambda p: p.stem != base):
        saved = read_json(path)
        reports = [saved[i] for i in reference]
        rouge[path.stem] = metrics.rouge_l(reports, real)
        flags[path.stem] = [bool(metrics.unsupported_categories(r)) for r in reports]
        row = {"method": path.stem, "words": np.mean([len(r.split()) for r in reports]),
               "rouge_l": rouge[path.stem].mean(),
               **{f"unsupported_{k}": v for k, v in metrics.unsupported_rates(reports).items()}}
        if chexbert:
            row.update(chexbert_scores(labeller.label(reports), real_labels))
        if base in rouge and path.stem != base:
            for name, values in (("rouge_l", rouge), ("unsupported", flags)):
                d = metrics.bootstrap_difference(values[path.stem], values[base])
                row[f"{name}_vs_first_stage"] = "{difference:+.3f} [{low:+.3f}, {high:+.3f}]".format(**d)
        table.append(row)
    table = pd.DataFrame(table)
    table.to_csv(out / "report_scores.csv", index=False)
    print(table.round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("step", choices=["phrases", "reports", "score"])
    parser.add_argument("--data-dir", default=Config.data_dir)
    parser.add_argument("--out-dir", default=Config.out_dir)
    parser.add_argument("--limit", type=int, default=None, help="use only the first studies")
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--proj-epochs", type=int, default=Config.proj_epochs)
    parser.add_argument("--image-batch", type=int, default=Config.image_batch, help="lower it if memory runs out")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--carry-negation", action="store_true", help='apply "no" to the whole list it starts')
    parser.add_argument("--methods", nargs="+", default=None, help="write reports only for these")
    parser.add_argument("--chexbert", action="store_true", help="also score with CheXbert")
    a = parser.parse_args()
    cfg = Config(data_dir=a.data_dir, out_dir=a.out_dir, epochs=a.epochs, proj_epochs=a.proj_epochs,
                 image_batch=a.image_batch, carry_negation=a.carry_negation)
    if a.step == "phrases":
        step_phrases(cfg, a.limit, a.seeds)
    elif a.step == "reports":
        step_reports(cfg, a.methods)
    else:
        step_score(cfg, a.chexbert)


if __name__ == "__main__":
    main()
