"""Second stage: reorder the 50 candidates while looking at the image.

Each candidate is its phrase vector plus two numbers: how common the phrase is, and where
the first stage ranked it. Candidates look at each other (self-attention) and at the image
patches (cross-attention). Both attention parts start switched off and open only if useful.
"""

from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANTS = {  # name: (self-attention, cross-attention)
    "full": (True, True),
    "text_only": (True, False),
    "image_only": (False, True),
    "mlp_only": (False, False),
}


class Reranker(nn.Module):
    def __init__(self, dim_text=768, dim_image=768, dim=256, heads=4, blocks=2, variant="full"):
        super().__init__()
        self.use_self, self.use_cross = VARIANTS[variant]
        self.text, self.image, self.features = nn.Linear(dim_text, dim), nn.Linear(dim_image, dim), nn.Linear(2, dim)
        make = lambda: nn.MultiheadAttention(dim, heads, batch_first=True)
        self.self_attention = nn.ModuleList(make() for _ in range(blocks))
        self.cross_attention = nn.ModuleList(make() for _ in range(blocks))
        self.feed = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)) for _ in range(blocks))
        self.norms = nn.ModuleList(nn.ModuleList(nn.LayerNorm(dim) for _ in range(3)) for _ in range(blocks))
        self.self_gate, self.cross_gate = nn.Parameter(torch.zeros(blocks)), nn.Parameter(torch.zeros(blocks))
        self.score = nn.Linear(dim, 1)

    def forward(self, phrases, features, patches, padding=None):
        x, memory = self.text(phrases) + self.features(features), self.image(patches)
        for b, (n1, n2, n3) in enumerate(self.norms):
            if self.use_self:
                h = n1(x)
                x = x + self.self_gate[b].tanh() * self.self_attention[b](h, h, h, key_padding_mask=padding)[0]
            if self.use_cross:
                x = x + self.cross_gate[b].tanh() * self.cross_attention[b](n2(x), memory, memory)[0]
            x = x + self.feed[b](n3(x))
        return self.score(x).squeeze(-1)


class CandidateFeatures:
    """Frequency and first-stage rank, both between 0 and 1.

    The rank is always divided by the full number of candidates. Dividing by a different
    number in training and testing made the reranker worse than no reranker at all.
    """

    def __init__(self, train_phrases):
        self.counts = Counter(p for phrases in train_phrases for p in phrases)
        self.top = np.log1p(max(self.counts.values()))

    def __call__(self, candidates):
        n = len(candidates)
        return np.array([[np.log1p(self.counts[p]) / self.top, 1 - r / n]
                         for r, p in enumerate(candidates)], dtype="float32")


def match_labels(candidates, truth, embed, threshold=0.85):
    """1 if a candidate means the same as any phrase of the real report, else 0."""
    if not truth:
        return np.zeros(len(candidates), "float32")
    return ((embed(candidates) @ embed(truth).T).max(1) >= threshold).astype("float32")


def rerank_loss(scores, labels, padding, list_weight=0.3):
    """Right or wrong per phrase (BCE) plus right phrases first (ListNet)."""
    bce = F.binary_cross_entropy_with_logits(scores[~padding], labels[~padding])
    target = labels / (labels.sum(1, keepdim=True) + 1e-9)
    listwise = -(target * F.log_softmax(scores.masked_fill(padding, -1e9), 1)).sum(1).mean()
    return bce + list_weight * listwise


def make_batch(rows, candidates, embed, features, patches, labels=None, device="cpu"):
    size, dim = max(len(candidates[i]) for i in rows), patches.shape[-1]
    x = torch.zeros(len(rows), size, embed(candidates[rows[0]][:1]).shape[1])
    f, y = torch.zeros(len(rows), size, 2), torch.zeros(len(rows), size)
    padding = torch.ones(len(rows), size, dtype=torch.bool)
    for b, i in enumerate(rows):
        n = len(candidates[i])
        x[b, :n], f[b, :n] = torch.as_tensor(embed(candidates[i])), torch.as_tensor(features(candidates[i]))
        padding[b, :n] = False
        if labels is not None:
            y[b, :n] = torch.as_tensor(labels[i])
    p = torch.as_tensor(np.stack([patches[i] for i in rows])).float().reshape(len(rows), -1, dim)
    return tuple(t.to(device) for t in (x, f, p, padding, y))


def train_reranker(train_rows, candidates, truth, embed, features, patches, cfg, variant="full", seed=None,
                   device="cpu"):
    """Train on studies that have at least one right and one wrong candidate."""
    seed = cfg.seed if seed is None else seed
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    labels = {i: match_labels(candidates[i], truth[i], embed, cfg.match_threshold) for i in map(int, train_rows)}
    usable = np.array([i for i, y in labels.items() if 0 < y.sum() < len(y)])
    if not len(usable):
        raise ValueError("no training study has both right and wrong candidates")
    dim_text = embed(candidates[int(usable[0])][:1]).shape[1]
    model = Reranker(dim_text, patches.shape[-1], cfg.dim, cfg.heads, cfg.blocks, variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    for epoch in range(cfg.epochs):
        model.train()
        total, order = [], rng.permutation(usable)
        for start in range(0, len(order), cfg.batch_size):
            *inputs, padding, y = make_batch(order[start:start + cfg.batch_size].tolist(), candidates, embed,
                                             features, patches, labels, device)
            loss = rerank_loss(model(*inputs, padding), y, padding, cfg.list_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total.append(loss.item())
        if (epoch + 1) % 10 == 0:
            print(f"  {variant} seed {seed} epoch {epoch + 1}  loss {np.mean(total):.3f}")
    return model.eval()


@torch.no_grad()
def rerank(model, rows, candidates, embed, features, patches, device="cpu"):
    out = {}
    for i in map(int, rows):
        x, f, p, padding, _ = make_batch([i], candidates, embed, features, patches, device=device)
        order = np.argsort(-model(x, f, p, padding)[0].cpu().numpy(), kind="stable")
        out[i] = [candidates[i][j] for j in order]
    return out
