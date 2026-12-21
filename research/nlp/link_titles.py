"""Weak supervision from event-search leads. Predict shared workbook event, never veracity.

python -m research.nlp.link_titles train
python -m research.nlp.link_titles score 'query title' 'candidate title'
"""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from src.verification.claim_extraction import extract_canonical_locations

ROOT = Path(__file__).resolve().parent
BOOK = ROOT.parents[1] / "outputs/combined-2016-2026/All-event-video-URLs-2016-2026.xlsx"
MODEL = ROOT / "title_model.json"
VIEWS = ("bigram", "trigram", "fivegram", "word", "number", "place")
FEATURES = [v + "_" + f for v in VIEWS for f in ("cosine", "containment", "disjoint_nonempty")]


def clean(s):
    s = unicodedata.normalize("NFC", s or "").casefold()
    return " ".join("".join(str(unicodedata.decimal(c)) if c.isdecimal()
                            else c if unicodedata.category(c)[0] in "LMN" else " "
                            for c in s).split())


def load_data():
    import openpyxl
    workbook = openpyxl.load_workbook(BOOK, read_only=True, data_only=True)
    try:
        it = workbook["Videos"].values
        for _ in range(4):
            next(it)
        header = next(it)
        items = [dict(zip(header, row)) for row in it if any(row)]
    finally:
        workbook.close()
    counts = Counter(clean(r["Video title"]) for r in items)
    result = []
    for r in items:
        t = clean(r["Video title"])
        channel = clean(r["Channel / account"])
        if not t or not channel or counts[t] != 1:
            continue
        result.append(dict(text=t, event=r["Event ID"], channel=channel,
                           year=r["Event date"].year))
    return items, result


def views(text):
    return [{text[i:i+n] for i in range(len(text)-n+1)} for n in (2, 3, 5)] + [
        set(text.split()), set(re.findall(r"\d+", text)), set(extract_canonical_locations(text))]


def design(records, left, right):
    """Each score depends only on two titles. No corpus IDF, date, source or category feature."""
    from sklearn.feature_extraction.text import CountVectorizer

    tokens = [views(r["text"]) for r in records]
    features = []
    for col in zip(*tokens):
        if not any(col):
            features.extend([np.zeros(len(left))] * 3)
            continue
        matrix = CountVectorizer(analyzer=lambda x: x, binary=True, dtype=np.int32).fit_transform(col)
        sizes = np.asarray(matrix.sum(axis=1)).ravel()
        both = (matrix @ matrix.T).toarray()[left, right]
        a, b = sizes[left], sizes[right]
        features.extend([both / np.sqrt(np.maximum(a*b, 1)), both / np.maximum(np.minimum(a,b), 1),
                         (both == 0) & (a > 0) & (b > 0)])
    return np.column_stack(features)


def score(first, second, model):
    records = [{"text": clean(s)} for s in (first, second)]
    if not all(r["text"] for r in records):
        raise ValueError("Two nonempty titles required")
    values = design(records, np.array([0]), np.array([1]))[0]
    return float(values @ np.array([model["weights"][f] for f in FEATURES]) + model["intercept"])


def evaluate(records, left, right, scores, reverse=None):
    # Expected success under uniform random tie-breaking, including all-zero matches.
    n = len(records)
    matrix = np.full((n, n), -np.inf)
    matrix[left, right] = scores
    matrix[right, left] = scores if reverse is None else reverse
    event = np.array([r["event"] for r in records])
    by_event = defaultdict(list)
    for i, row in enumerate(matrix):
        eligible = np.isfinite(row)
        relevant = event == event[i]
        if not np.any(eligible & relevant):
            continue
        best = row == row.max()
        by_event[event[i]].append(float(relevant[best].mean()))
    means = [float(np.mean(v)) for v in by_event.values()]
    pooled = [v for group in by_event.values() for v in group]
    return dict(eligible_queries=len(pooled), skipped=n-len(pooled), events=len(means),
                mean_over_events=round(float(np.mean(means)), 5),
                mean_over_queries=round(float(np.mean(pooled)), 5)), np.array(means)


def train():
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from src.retrieval.text_similarity import text_similarity

    items, records = load_data()
    train_set = [r for r in records if r["year"] <= 2023]
    test_set = [r for r in records if r["year"] >= 2024]
    for field in ("text", "event"):
        if {r[field] for r in train_set} & {r[field] for r in test_set}:
            raise ValueError(f"Cross-split overlap in {field}")
    # Uniformly subsample training negatives for tractability. Score every valid test pair.
    rng = np.random.default_rng(42)
    pos, neg = [], []
    for i, j in combinations(range(len(train_set)), 2):
        a, b = train_set[i], train_set[j]
        if a["channel"] == b["channel"]:
            continue
        if a["event"] == b["event"]:
            pos.append((i, j))
        elif rng.random() < .1:
            neg.append((i, j))
    left, right = np.array(pos + neg).T
    x = design(train_set, left, right)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(x, y)
    model = dict(task="same_workbook_event_ranking", label_quality="unverified_event_leads",
                 weights=dict(zip(FEATURES, clf.coef_[0].tolist())), intercept=clf.intercept_[0].item())
    left, right = np.triu_indices(len(test_set), k=1)
    channels = np.array([r["channel"] for r in test_set])
    keep = channels[left] != channels[right]
    left, right = left[keep], right[keep]
    xt = design(test_set, left, right)
    predicted = clf.decision_function(xt)
    for k in range(0, len(left), max(1, len(left)//12)):
        np.testing.assert_allclose(score(test_set[left[k]]["text"], test_set[right[k]]["text"], model),
                                   predicted[k], atol=1e-10)
    results = dict(workbook_sha256=hashlib.sha256(BOOK.read_bytes()).hexdigest(),
                   sklearn=sklearn.__version__, rows=len(items), with_title=sum(bool(r["Video title"]) for r in items),
                   status=Counter(r["Status"] for r in items), train_titles=len(train_set),
                   train_events=len({r["event"] for r in train_set}), train_positive=len(pos),
                   train_sampled_negative=len(neg), test_titles=len(test_set),
                   test_events=len({r["event"] for r in test_set}), test_pairs=len(left),
                   metric="top-1 same event ID among other named channels, uniform tie credit",
                   scores={})
    def existing(a, b):
        return [text_similarity(test_set[i]["text"], test_set[j]["text"]) for i, j in zip(a, b)]

    means = {}
    for name, values, reverse in [
        ("random", np.zeros(len(left)), None),
        ("word_cosine", xt[:, FEATURES.index("word_cosine")], None),
        ("trigram_cosine", xt[:, FEATURES.index("trigram_cosine")], None),
        ("repository_text_similarity", existing(left, right), existing(right, left)),
        ("learned", predicted, None),
    ]:
        results["scores"][name], means[name] = evaluate(test_set, left, right, values, reverse)
    diff = 100 * (means["learned"] - means["trigram_cosine"])
    draws = np.random.default_rng(42).choice(diff, size=(10000, len(diff)))
    results["learned_minus_trigram_event_pp"] = round(float(diff.mean()), 3)
    results["event_bootstrap_95_pp"] = np.quantile(draws.mean(axis=1), [.025, .975]).round(3).tolist()
    MODEL.write_text(json.dumps(model, indent=2) + "\n")
    (ROOT / "title_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("train")
    scorer = commands.add_parser("score")
    scorer.add_argument("first")
    scorer.add_argument("second")
    args = parser.parse_args()
    if args.action == "train":
        train()
    else:
        print(json.dumps({"uncalibrated_rank_score": score(args.first, args.second, json.loads(MODEL.read_text()))}))
