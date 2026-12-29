"""Keyword rules that map text to 14 standard chest X-ray observations.

A light stand-in for a trained labeller. It is used to choose training targets and to
count unsupported phrases, not as a clinical judgement.
"""

import re

import numpy as np

KEYWORDS = {
    "enlarged_cardiomediastinum": ["cardiomediastin", "mediastin"],
    "cardiomegaly": ["cardiomegaly", "enlarged heart", "enlarged cardiac", "heart size enlarg",
                     "cardiac silhouette enlarg"],
    "lung_opacity": ["opacity", "opacification", "airspace disease", "infiltrat", "opacities"],
    "lung_lesion": ["nodule", "mass", "lesion"],
    "edema": ["edema"],
    "consolidation": ["consolidation"],
    "pneumonia": ["pneumonia"],
    "atelectasis": ["atelectasis", "atelectatic"],
    "pneumothorax": ["pneumothorax"],
    "pleural_effusion": ["effusion", "pleural fluid"],
    "pleural_other": ["pleural thickening", "pleural scarring", "fibrosis"],
    "fracture": ["fracture"],
    "support_devices": ["tube", "catheter", "pacemaker", "device", "wire", "picc", "port", "sternotomy",
                        "valve", "icd"],
}
OBSERVATIONS = [*KEYWORDS, "no_finding"]
NO_FINDING = OBSERVATIONS.index("no_finding")
_negation = re.compile(r"\b(no|without|absent|free of|clear of|negative for|not|never)\b", re.I)

# The counting rule for unsupported phrases uses a slightly smaller keyword list.
_ONLY_FOR_LABELS = {"opacities", "atelectatic", "pleural fluid", "valve", "icd"}
_not_asserted = re.compile(
    r"\b(no|without|absent|free of|clear of|negative for|unremarkable|normal|resolved)\b", re.I)


def label_phrase(phrase):
    """14 numbers: 1 = present, -1 = stated absent, 0 = not mentioned."""
    text, out = phrase.lower(), np.zeros(14, dtype="int8")
    sign = -1 if _negation.search(text) else 1
    for i, words in enumerate(KEYWORDS.values()):
        if any(w in text for w in words):
            out[i] = sign
    if not out.any() and re.search("normal|clear|unremarkable", text):
        out[NO_FINDING] = 1
    return out


def label_study(phrases):
    """Combine phrase labels. Present wins over absent."""
    labels = np.stack([label_phrase(p) for p in phrases]) if phrases else np.zeros((1, 14), "int8")
    out = np.where((labels == 1).any(0), 1, np.where((labels == -1).any(0), -1, 0)).astype("int8")
    if not (out == 1).any():
        out[NO_FINDING] = 1
    return out


def asserted(text):
    """Observations a phrase claims are present. Empty if it is negated or normal."""
    text = text.lower()
    if _not_asserted.search(text):
        return set()
    return {o for o, words in KEYWORDS.items()
            if any(w in text for w in words if w not in _ONLY_FOR_LABELS)}


def reference_findings(findings):
    """Observations that a reference report says are present."""
    return set().union(*(asserted(s) for s in re.split(r"[.;]", findings)))
