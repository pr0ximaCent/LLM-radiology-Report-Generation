"""Everything that is measured, for phrases and for finished reports."""

import re

import numpy as np

from .observations import asserted, reference_findings
from .reranker import match_labels

# Things a single X-ray cannot show. Keyword rules, not a clinical judgement.
UNSUPPORTED = {
    "prior_comparison": [r"unchanged\b", r"stable\b", r"increased?\b", r"decreased?\b", r"improved?\b", "worsen",
                         r"new\b", r"again\b", "previous", r"prior\b", r"compared?\b", r"interval\b",
                         "redemonstrat", r"persistent\b", "resolv", r"earlier\b"],
    "prior_procedure": [r"ct\b", r"mri\b", r"pet\b", r"ultrasound\b", r"echocardiogram\b", r"postoperative\b",
                        r"status post\b", r"removal of\b", r"resection\b"],
    "view": [r"frontal\b", r"lateral\b", r"pa and\b", r"two views?\b", r"ap view\b", r"pa view\b"],
    "communication": [r"notified\b", r"discussed\b", "communicat", r"telephone\b", r"paged\b", r"called\b"],
}
_UNSUPPORTED = {k: re.compile(r"\b(?:" + "|".join(v) + ")", re.I) for k, v in UNSUPPORTED.items()}


def phrase_scores(ordered, truth, findings, embed, top=5, threshold=0.85):
    """Score the first `top` phrases of every study.

    precision, recall, f1     against the phrases of the real report
    ungrounded_studies        share of studies with a claimed finding the report does not confirm
    findings_kept             share of real findings that the selected phrases still mention
    """
    hits = selected = expected = bad_studies = kept = real = claims = supported = 0
    for i, phrases in ordered.items():
        chosen = phrases[:top]
        hits += int(match_labels(chosen, truth[i], embed, threshold).sum())
        selected, expected = selected + len(chosen), expected + len(truth[i])
        present = reference_findings(findings[i])
        stated = [asserted(p) for p in chosen]
        stated = [s for s in stated if s]
        good = [s & present for s in stated if s & present]
        claims, supported = claims + len(stated), supported + len(good)
        bad_studies += len(good) < len(stated)
        kept, real = kept + len(set().union(*good)), real + len(present)
    p, r = hits / max(selected, 1), hits / max(expected, 1)
    return {
        "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9),
        "ungrounded_studies": bad_studies / max(len(ordered), 1),
        "claimed_findings": claims, "supported_findings": supported,
        "findings_kept": kept / max(real, 1),
    }


def recall_at_k(candidates, truth, embed, threshold=0.85):
    """Average share of the real phrases that are among the candidates."""
    scores = [match_labels(truth[i], c, embed, threshold).mean() for i, c in candidates.items() if truth[i]]
    return float(np.mean(scores))


def unsupported_categories(report):
    return {name for name, pattern in _UNSUPPORTED.items() if pattern.search(report)}


def unsupported_rates(reports):
    """Share of reports that mention something a single X-ray cannot show."""
    found = [unsupported_categories(r) for r in reports]
    return {"any": float(np.mean([bool(f) for f in found])),
            **{name: float(np.mean([name in f for f in found])) for name in UNSUPPORTED}}


def rouge_l(reports, references):
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return np.array([scorer.score(ref, rep)["rougeL"].fmeasure for rep, ref in zip(reports, references)])


def bootstrap_difference(a, b, rounds=1000, seed=42):
    """Mean of a - b over the same studies, with a 95% interval."""
    d = np.asarray(a, float) - np.asarray(b, float)
    picks = np.random.default_rng(seed).integers(0, len(d), (rounds, len(d)))
    low, high = np.percentile(d[picks].mean(1), [2.5, 97.5])
    return {"difference": float(d.mean()), "low": float(low), "high": float(high)}
