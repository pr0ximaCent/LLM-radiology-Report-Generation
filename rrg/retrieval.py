"""First stage: find 50 candidate phrases for an X-ray.

A small network maps image patches into the phrase space. It is trained towards a few
clear target phrases per study, one for each finding that is present.
"""

from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .observations import NO_FINDING, OBSERVATIONS, label_phrase


class Projection(nn.Module):
    def __init__(self, dim_in, dim_out=768, hidden=1024):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim_in, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, dim_out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def fuse(patches, clip_vector):
    """RAD-DINO patches, each joined with the BiomedCLIP vector of the whole image."""
    patches = torch.as_tensor(np.array(patches)).float()
    whole = torch.as_tensor(np.array(clip_vector)).float().expand(len(patches), -1)
    return torch.cat([patches, whole], dim=1)


class Targets:
    """Chooses which phrases a study should be close to, and which it should avoid."""

    def __init__(self, vocab, vectors, train_phrases, max_positives=4):
        self.index = {p: i for i, p in enumerate(vocab)}
        self.vectors, self.max_positives = vectors, max_positives
        self.present = np.stack([label_phrase(p) for p in vocab]) == 1
        counts = Counter(p for phrases in train_phrases for p in phrases)
        frequency = np.array([counts[p] for p in vocab])
        self.typical = {}  # observation -> most frequent phrase that states it
        for o in range(len(OBSERVATIONS)):
            found = np.flatnonzero(self.present[:, o])
            if len(found):
                self.typical[o] = int(found[np.argmax(frequency[found])])

    def positives(self, study_label, phrases):
        """Return phrase rows and whether the study shows any finding."""
        shown = [o for o in np.flatnonzero(study_label == 1) if o != NO_FINDING]
        if not shown:
            return ([self.typical[NO_FINDING]] if NO_FINDING in self.typical else []), False
        found = list(dict.fromkeys(self.typical[o] for o in shown if o in self.typical))
        if not found:
            found = [self.index[p] for p in phrases if p in self.index and self.present[self.index[p]].any()]
        return found[:self.max_positives], True

    def hard_negatives(self, positives, k=50):
        """Similar wording, different finding."""
        ranked = np.argsort(-(self.vectors[positives] @ self.vectors.T).max(0))[:k * 4]
        same = self.present[positives].any(0)
        return [j for j in ranked if j not in positives and not (self.present[j] & same).any()][:k]


def retrieval_loss(z, bank, positives, negatives, weights, temperature=0.05, negative_weight=3.0):
    """Pull each image towards its target phrases. Hard negatives and rare studies count more."""
    logits, losses = z @ bank.T / temperature, []
    for row, pos, neg, w in zip(logits, positives, negatives, weights):
        scale = torch.ones_like(row)
        scale[neg] = negative_weight
        losses.append(-w * (row[pos] - torch.logsumexp(row + scale.log(), 0)).mean())
    return torch.stack(losses).mean()


def train_projection(train_rows, targets, study_labels, phrases, patches, clip, cfg, device="cpu"):
    examples = []
    for i in train_rows:
        pos, abnormal = targets.positives(study_labels[i], phrases[i])
        if pos:
            examples.append((i, pos, targets.hard_negatives(pos, cfg.top_k), 1.0 if abnormal else cfg.normal_weight))
    print(f"  {len(examples)} training studies, {sum(e[3] == 1.0 for e in examples)} with a finding")
    model = Projection(patches.shape[-1] + clip.shape[-1], targets.vectors.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.proj_lr)
    bank, rng = torch.as_tensor(targets.vectors).to(device), np.random.default_rng(cfg.seed)
    for epoch in range(cfg.proj_epochs):
        model.train()
        total, order = [], rng.permutation(len(examples))
        for start in range(0, len(order), cfg.proj_batch):
            x, pos, neg, w = [], [], [], []
            for e in order[start:start + cfg.proj_batch]:
                i, p, n, weight = examples[e]
                pick = rng.integers(0, patches.shape[1], cfg.patches_per_study)
                x.append(fuse(patches[i][pick], clip[i]))
                for _ in pick:
                    pos.append(p), neg.append(n), w.append(weight)
            loss = retrieval_loss(model(torch.cat(x).to(device)), bank, pos, neg, w,
                                  cfg.proj_temperature, cfg.hard_negative_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total.append(loss.item())
        if (epoch + 1) % 10 == 0:
            print(f"  projection epoch {epoch + 1}  loss {np.mean(total):.3f}")
    return model.eval()


@torch.no_grad()
def retrieve(model, rows, vocab, vectors, patches, clip, k=50, device="cpu"):
    """Score a phrase by its best-matching patch and keep the top k."""
    bank, out = torch.as_tensor(vectors).to(device), {}
    for i in rows:
        best = (model(fuse(patches[i], clip[i]).to(device)) @ bank.T).max(0).values
        out[int(i)] = [vocab[j] for j in best.topk(min(k, len(vocab))).indices.tolist()]
    return out


def pathology_prior(clip_images, clip_model, temperature=0.07):
    """How strongly BiomedCLIP connects each image with each of the 14 observations."""
    prompts = [f"findings consistent with {o.replace('_', ' ')}" for o in OBSERVATIONS]
    logits = torch.as_tensor(np.array(clip_images) @ clip_model.texts(prompts).T)
    return torch.softmax(logits / temperature, dim=1).numpy()


def apply_prior(candidates, prior, strength=0.15):
    """Move phrases up if they fit the prior, and down if they deny a likely finding."""
    def value(rank, phrase):
        label = label_phrase(phrase)
        boost = prior[label == 1].sum() - 0.5 * prior[label == -1].sum()
        return 1 - rank / len(candidates) + strength * boost
    ranked = sorted(enumerate(candidates), key=lambda c: -value(*c))
    return [p for _, p in ranked]
