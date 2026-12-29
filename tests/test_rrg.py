"""Fast checks with made-up data. No downloads and no GPU needed."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from rrg import baselines, generate, metrics
from rrg.config import Config
from rrg.data import add_split, load_studies, rows
from rrg.encode import BiomedCLIP
from rrg.observations import NO_FINDING, OBSERVATIONS, asserted, label_phrase, label_study
from rrg.phrases import build_vocabulary, canonicalize, extract_phrases
from rrg.reranker import VARIANTS, CandidateFeatures, Reranker, match_labels, rerank, train_reranker
from rrg.retrieval import Projection, Targets, apply_prior, retrieve, train_projection

VOCAB = ["cardiomegaly", "no pleural effusion", "lungs clear normal", "atelectasis", "pneumothorax",
         "heart size normal", "nodule", "no pneumothorax"]


def embed(phrases):
    """A fixed random unit vector per phrase, so only identical phrases match."""
    out = []
    for p in phrases:
        v = np.random.default_rng(sum(ord(c) * 31**k for k, c in enumerate(p)) % 2**32).normal(size=32)
        out.append(v / np.linalg.norm(v))
    return np.array(out, dtype="float32")


# ---------- text ----------
def test_phrases_keep_absent_normal_and_present_apart():
    text = "The heart size is normal. Mild left basilar atelectasis. No pleural effusion."
    assert extract_phrases(text) == ["heart size normal", "atelectasis", "no pleural effusion"]


def test_list_after_no():
    text = "No consolidation, pneumothorax, or pleural effusion. Heart is enlarged."
    assert "pneumothorax" in extract_phrases(text)
    carried = extract_phrases(text, carry_negation=True)
    assert carried[:3] == ["no consolidation", "no pneumothorax", "no pleural effusion"]
    assert not carried[3].startswith("no ")


def test_carried_no_stops_at_a_new_statement():
    phrases = extract_phrases("No effusion, and the heart is enlarged.", carry_negation=True)
    assert phrases[0] == "no effusion" and not phrases[1].startswith("no ")


def test_labels():
    assert label_phrase("no pleural effusion")[OBSERVATIONS.index("pleural_effusion")] == -1
    study = label_study(["no pleural effusion", "cardiomegaly"])
    assert study[OBSERVATIONS.index("cardiomegaly")] == 1 and study[NO_FINDING] == 0
    assert label_study(["heart size normal"])[NO_FINDING] == 1
    assert asserted("no nodule") == set() and asserted("nodule") == {"lung_lesion"}


def test_vocabulary_merges_only_close_phrases():
    same = {"effusion": 0, "pleural effusion": 0, "nodule": 1}
    vocab, rep = build_vocabulary([["effusion", "nodule"], ["effusion"], ["pleural effusion"]],
                                  lambda ps: np.eye(2, dtype="float32")[[same[p] for p in ps]])
    assert vocab == ["effusion", "nodule"]
    assert canonicalize(["pleural effusion", "effusion", "unseen"], rep) == ["effusion", "unseen"]


# ---------- data ----------
def test_one_frontal_image_per_study_and_no_overlap(tmp_path):
    pd.DataFrame({"uid": range(20), "findings": ["Heart is normal."] * 19 + [None]}).to_csv(
        tmp_path / "indiana_reports.csv", index=False)
    pd.DataFrame([{"uid": u, "filename": f"{u}_{k}.png", "projection": k} for u in range(20)
                  for k in ("Frontal", "Lateral")]).to_csv(tmp_path / "indiana_projections.csv", index=False)
    table = add_split(load_studies(tmp_path, need_images=False))
    assert len(table) == 19 and (table["projection"] == "Frontal").all()
    parts = [set(rows(table, s)) for s in ("train", "val", "test")]
    assert sum(map(len, parts)) == 19 and not (parts[0] & parts[2])


# ---------- models ----------
@pytest.fixture
def world():
    """40 studies. The image patches contain the vectors of the true phrases."""
    rng = np.random.default_rng(0)
    truth = [[VOCAB[j] for j in rng.choice(len(VOCAB), 2, replace=False)] for _ in range(40)]
    patches = np.stack([np.repeat(embed(t), 2, axis=0) for t in truth]).astype("float32")
    clip = np.stack([embed(t).mean(0) for t in truth])
    return truth, patches, clip


def test_first_stage_learns_and_returns_vocabulary_phrases(world):
    truth, patches, clip = world
    cfg = Config(proj_epochs=15, patches_per_study=4)
    vectors, train = embed(VOCAB), list(range(30))
    labels = [label_study(t) for t in truth]
    targets = Targets(VOCAB, vectors, [truth[i] for i in train])
    model = train_projection(train, targets, labels, truth, patches, clip, cfg)
    found = retrieve(model, range(40), VOCAB, vectors, patches, clip, k=3)
    assert all(len(set(c)) == 3 and set(c) <= set(VOCAB) for c in found.values())
    untrained = retrieve(Projection(64, 32).eval(), range(40), VOCAB, vectors, patches, clip, k=3)
    abnormal = [i for i in range(40) if any("cardiomegaly" == p for p in truth[i])]
    rate = lambda c: np.mean(["cardiomegaly" in c[i] for i in abnormal])
    assert rate(found) >= rate(untrained) and rate(found) > 0.8


def test_hard_negatives_never_share_a_finding():
    targets = Targets(VOCAB, embed(VOCAB), [VOCAB])
    pos = [VOCAB.index("cardiomegaly")]
    assert pos[0] not in targets.hard_negatives(pos)


def test_prior_moves_a_fitting_phrase_up():
    prior = np.zeros(14)
    prior[OBSERVATIONS.index("atelectasis")] = 1
    order = apply_prior(["no pneumothorax", "atelectasis", "nodule"], prior, strength=0.5)
    assert order[0] == "atelectasis"


@pytest.mark.parametrize("variant", VARIANTS)
def test_reranker_ignores_padding(variant):
    torch.manual_seed(0)
    net = Reranker(32, 32, 16, 2, 2, variant).eval()
    torch.nn.init.constant_(net.self_gate, 1.0), torch.nn.init.constant_(net.cross_gate, 1.0)
    x, f, p = torch.randn(1, 4, 32), torch.rand(1, 4, 2), torch.randn(1, 5, 32)
    longer = torch.cat([x, torch.randn(1, 3, 32)], 1), torch.cat([f, torch.rand(1, 3, 2)], 1)
    mask = torch.tensor([[False] * 4 + [True] * 3])
    assert torch.allclose(net(x, f, p), net(*longer, p, mask)[:, :4], atol=1e-5)


def test_reranker_uses_the_image(world):
    truth, patches, _ = world
    rng = np.random.default_rng(1)
    candidates = {i: list(rng.permutation(VOCAB)) for i in range(40)}
    cfg = Config(dim=32, heads=2, blocks=1, epochs=60, lr=3e-3, batch_size=8)
    features = CandidateFeatures(truth[:30])
    net = train_reranker(range(30), candidates, truth, embed, features, patches, cfg)
    order = rerank(net, range(30, 40), candidates, embed, features, patches)
    top = lambda c: np.mean([match_labels(c[i][:2], truth[i], embed).mean() for i in range(30, 40)])
    assert all(sorted(order[i]) == sorted(candidates[i]) for i in order)
    assert top(order) > top(candidates) + 0.2


def test_biomedclip_encodes_each_text_once():
    class Model:
        seen = 0

        def encode_text(self, tokens):
            Model.seen += len(tokens)
            return tokens
    clip = BiomedCLIP.__new__(BiomedCLIP)
    clip.model, clip.cache = Model(), {}
    clip.tokenizer = lambda part: torch.tensor([[float(len(p)), 1.0] for p in part])
    first = clip.texts(["a", "bbb", "a"])
    assert np.allclose(first[0], first[2]) and not np.allclose(first[0], first[1])
    clip.texts(["bbb", "cc"])
    assert Model.seen == 3


# ---------- baselines and scores ----------
def test_neighbour_baselines_skip_the_study_itself():
    images = np.array([[1, 0], [0.9, 0.1], [0, 1]], dtype="float32")
    assert baselines.nearest(0, [0, 1, 2], images, 1)[0][0] == 1
    assert baselines.copy_nearest_report([0], [0, 1, 2], images, ["a", "b", "c"]) == {0: "b"}
    truth = [["nodule"], ["cardiomegaly"], ["nodule"]]
    order = baselines.by_neighbour_vote({0: ["nodule", "cardiomegaly"]}, [1, 2], images, truth, embed, k=1)
    assert order[0][0] == "cardiomegaly"


def test_phrase_scores():
    s = metrics.phrase_scores({0: ["cardiomegaly", "nodule"]}, [["cardiomegaly"]], ["There is cardiomegaly."],
                              embed, top=2)
    assert (s["precision"], s["recall"]) == (0.5, 1.0)
    assert s["ungrounded_studies"] == 1.0 and s["claimed_findings"] == 2
    assert s["supported_findings"] == 1 and s["findings_kept"] == 1.0


def test_unsupported_content():
    assert metrics.unsupported_categories("Heart is unchanged from prior.") == {"prior_comparison"}
    assert metrics.unsupported_categories("The lungs are clear.") == set()


def test_bootstrap():
    d = metrics.bootstrap_difference(np.arange(50) + 1.0, np.arange(50))
    assert d["difference"] == d["low"] == d["high"] == 1.0


def test_prompt_and_answer_reading():
    prior = np.zeros(14)
    prior[OBSERVATIONS.index("edema")] = 0.5
    messages = generate.build_messages(["edema"], prior)
    assert json.loads(messages[-1]["content"].split("\n")[0]) == ["edema"]
    assert "supported: edema]" in messages[-1]["content"]
    assert generate.parse_report('```json\n{"report": "Lungs are clear."}\n```') == "Lungs are clear."
    assert generate.parse_report('{"report": "Lungs are clear."') == "Lungs are clear."
