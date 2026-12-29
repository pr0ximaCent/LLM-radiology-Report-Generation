"""Turn a findings text into short, reusable phrases.

"The heart size is normal. Mild left basilar atelectasis." ->
["heart size normal", "atelectasis"]

Three kinds of statement are kept apart:
    absent    "no pleural effusion"   -> "no pleural effusion"
    normal    "heart size is normal"  -> "heart size normal"
    present   "mild cardiomegaly"     -> "cardiomegaly"

Lists: by default the text is cut at every comma, as in the reported experiments. In
"No consolidation, pneumothorax, or effusion" only the first item keeps its "no".
With carry_negation=True the "no" applies to the whole list.
"""

import re
from collections import Counter

import numpy as np

COMPARISON = (
    "unchanged stable increased decreased improved worsened worsening new again prior previous previously "
    "compared comparison interval redemonstrat re-demonstrat persistent resolved resolving similar earlier"
).split()
MODIFIERS = [
    "mild", "moderate", "severe", "small", "large", "tiny", "trace", "minimal", "slight", "significant",
    "extensive", "subtle", "streaky", "patchy", "faint", "hazy", "focal", "diffuse", "scattered",
    "bibasilar", "basilar", "bilateral", "unilateral", "left", "right", "upper", "lower", "middle", "lobe",
    "lobar", "apical", "basal", "retrocardiac", "perihilar", "likely", "possible", "probable",
    "suggestive of", "consistent with", "may represent", "could be", "questionable", "chronic", "acute",
    "mildly", "moderately", "severely", "grossly", "essentially",
]
_comparison = re.compile(r"\b(" + "|".join(COMPARISON) + r")\w*\b", re.I)
_modifier = re.compile(r"\b(" + "|".join(MODIFIERS) + r")\b", re.I)
_negation = re.compile(r"\b(no|without|absent|free of|clear of|negative for|not|never)\b", re.I)
_normal = re.compile(r"\b(within normal limits|wnl|normal|unremarkable)\b", re.I)
_filler = re.compile(
    r"^(there (is|are)|the|a|an|is|are|with|and|of|in|at|for|seen|noted|identified|demonstrat\w*|show\w*|"
    r"reveal\w*|appear\w*|remain\w*|which|that)\b", re.I)
_joiners = re.compile(r"\b(from|to|of|with|and|in|at|the|is|are|be)\b")
# A clause with its own verb starts a new statement, so an earlier "no" stops there.
_new_statement = re.compile(
    r"\b(is|are|was|were|has|have|there|appears?|remains?|shows?|demonstrates?|noted|seen|clear|intact)\b", re.I)


def _concept(clause, inherited_no=False):
    c = clause.lower()
    normal, negated = bool(_normal.search(c)), bool(_negation.search(c)) or inherited_no
    for pattern in (_normal, _negation, _comparison, _modifier):
        c = pattern.sub(" ", c)
    c = " ".join(re.sub(r"[^a-z\s]", " ", c).split())
    before = None
    while c and c != before:
        before, c = c, _filler.sub("", c).strip()
    c = " ".join(_joiners.sub(" ", c).split())
    if len(c) < 3:
        return None
    return f"no {c}" if negated else f"{c} normal" if normal else c


def extract_phrases(text, carry_negation=False):
    text = str(text).replace("\n", " ")
    if not carry_negation:
        found = [_concept(c) for c in re.split(r"[.;,]| but | and ", text, flags=re.I)]
    else:
        found = []
        for statement in re.split(r"[.;]| but ", text, flags=re.I):
            active = False
            for clause in re.split(r",| and ", statement, flags=re.I):
                clause = re.sub(r"^\s*(or|nor)\b", " ", clause, flags=re.I)
                if _negation.search(clause):
                    active = True
                elif _normal.search(clause) or _new_statement.search(clause):
                    active = False
                found.append(_concept(clause, inherited_no=active))
    return list(dict.fromkeys(p for p in found if p))


def build_vocabulary(train_phrases, embed, threshold=0.90):
    """Merge near-identical phrases. The most frequent wording represents each group.

    Returns the vocabulary and a mapping from every training phrase to its representative.
    """
    counts = Counter(p for phrases in train_phrases for p in phrases)
    raw = sorted(counts)
    vectors = embed(raw)
    representative = {}
    for i in np.argsort([-counts[p] for p in raw]):
        if raw[i] in representative:
            continue
        for j in np.flatnonzero(vectors @ vectors[i] >= threshold):
            representative.setdefault(raw[j], raw[i])
        representative[raw[i]] = raw[i]
    return sorted(set(representative.values())), representative


def canonicalize(phrases, representative):
    return list(dict.fromkeys(representative.get(p, p) for p in phrases))
