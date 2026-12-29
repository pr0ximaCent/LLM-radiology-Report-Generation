"""Simple rerankers and report writers to compare against. None of them is trained.

All rerankers reorder the same 50 candidates, so only the ordering differs.
"""

import re

import numpy as np


def by_frequency(candidates, features):
    """Most common phrase first. Never looks at the image."""
    return {i: sorted(c, key=lambda p: -features.counts[p]) for i, c in candidates.items()}


def by_image_text_similarity(candidates, clip_images, clip_text):
    """BiomedCLIP similarity between the image and each phrase."""
    out = {}
    for i, c in candidates.items():
        order = np.argsort(-(clip_text(c) @ clip_images[i]), kind="stable")
        out[i] = [c[j] for j in order]
    return out


def nearest(i, train_rows, image_vectors, k=20):
    """The k training studies whose images look most like study i."""
    train_rows = np.array([t for t in train_rows if t != i])
    similarity = np.asarray(image_vectors)[train_rows] @ image_vectors[i]
    top = np.argsort(-similarity)[:k]
    return list(zip(train_rows[top].tolist(), similarity[top].tolist()))


def by_neighbour_vote(candidates, train_rows, image_vectors, truth, embed, threshold=0.85, k=20):
    """A phrase gets a vote from every similar training study whose report contains it."""
    out = {}
    for i, c in candidates.items():
        votes, vectors = np.zeros(len(c)), embed(c)
        for neighbour, weight in nearest(i, train_rows, image_vectors, k):
            if truth[neighbour]:
                votes += weight * ((vectors @ embed(truth[neighbour]).T).max(1) >= threshold)
        out[i] = [c[j] for j in np.argsort(-votes, kind="stable")]
    return out


def copy_nearest_report(rows, train_rows, image_vectors, findings):
    """No language model: reuse the report of the most similar training image."""
    return {int(i): findings[nearest(i, train_rows, image_vectors, 1)[0][0]] for i in rows}


def pick_sentences(rows, train_rows, clip_images, clip_text, findings, k=3):
    """No language model: join the 3 training sentences that fit the image best."""
    unique = {}
    for t in train_rows:
        for s in re.split(r"(?<=\.)\s+", findings[t]):
            if len(s.split()) >= 3:
                unique.setdefault(s.strip().lower(), s.strip())
    sentences = list(unique.values())
    vectors = clip_text(sentences)
    return {int(i): " ".join(sentences[j] for j in np.argsort(-(vectors @ clip_images[i]))[:k]) for i in rows}
