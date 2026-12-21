"""Offline, synthetic temporal-scope pilot. Never emits a veracity label.

Run python -m research.nlp.scope train or python -m research.nlp.scope score '...'.
Only for captions containing a supported form of today's time expression.
"""
import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAIRS = ROOT / "scope_pairs.jsonl"
MODEL = ROOT / "scope_model.json"
LANGUAGES = ("en", "ne", "roman")
CUE = re.compile(r"(?<![\w\u0900-\u097f])(?:today|आज(?:को|कै|ै)?|aa?ja(?:ko|kai|i)?)(?![\w\u0900-\u097f])")


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def load_examples():
    examples = []
    seen, ids = set(), set()
    for line in PAIRS.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        group, split = row["id"], row["split"]
        if group in ids or split not in ("train", "test"):
            raise ValueError(f"Invalid or repeated family {group}")
        ids.add(group)
        for lang in LANGUAGES:
            positive, negative = row[lang]
            for label, text in ((1, positive), (0, negative)):
                clean = normalize(text)
                if clean in seen or not CUE.search(clean):
                    raise ValueError(f"Duplicate or missing temporal cue in {group}/{lang}: {text}")
                seen.add(clean)
                examples.append(dict(group=group, split=split, lang=lang, label=label, text=text))
    return examples


def ngrams(text):
    for n in range(2, 6):
        for i in range(len(text) - n + 1):
            yield text[i:i+n]


def score(text, model):
    """Standalone JSON inference. Scores are uncalibrated and require a time cue."""
    text = normalize(text)
    if not CUE.search(text):
        return None
    weights = model["features"]
    counts = Counter(ngrams(text))
    dot = norm = 0.
    for term, count in counts.items():
        if term in weights:
            idf, coef = weights[term]
            value = count * idf
            dot += value * coef
            norm += value * value
    if not norm:
        return None
    return model["intercept"] + dot / math.sqrt(norm)


def metrics(gold, guesses):
    if len(gold) != len(guesses) or not gold or len(gold) % 2:
        raise ValueError("Expected complete caption pairs")
    if list(gold) != [1, 0] * (len(gold)//2):
        raise ValueError("Unexpected pair order")
    tp = sum(y == p == 1 for y, p in zip(gold, guesses))
    tn = sum(y == p == 0 for y, p in zip(gold, guesses))
    errors = len(gold) - tp - tn
    exact = sum(list(guesses[i:i+2]) == [1, 0] for i in range(0, len(gold), 2))
    return dict(n=len(gold), true_positive=int(tp), true_negative=int(tn),
                false_positive=int(len(gold)//2 - tn), false_negative=int(len(gold)//2 - tp),
                macro_f1=round(float(tp/(2*tp+errors) + tn/(2*tn+errors)), 4),
                pairs=len(gold)//2, both_correct=exact)


def rule(text):
    from src.benchmark.consistency import interpret_caption
    anchor = "2026-06-10"
    result = interpret_caption(text, anchor)
    return int(result["affirmative"] and result.get("claimed_period") == [anchor, anchor])


def style(text):
    return [len(text), len(text.split()), text.endswith("?"),
            sum(unicodedata.category(c).startswith("P") for c in text)]


def train():
    import numpy as np
    import scipy
    import sklearn
    from scipy.sparse import vstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    data = load_examples()
    training = [r for r in data if r["split"] == "train"]
    test = [r for r in data if r["split"] == "test"]
    texts = [normalize(r["text"]) for r in training]
    labels = np.array([r["label"] for r in training])
    held = [normalize(r["text"]) for r in test]
    # All splits are by authored scenario, across all three renderings.
    vec = TfidfVectorizer(analyzer=ngrams, min_df=2, dtype=np.float64)
    x = vec.fit_transform(texts)
    xt = vec.transform(held)
    ordinary = LogisticRegression(C=4., max_iter=1000).fit(x, labels)
    # Supervise individual captions and the ordering within a matched pair.
    # Reverse the signed difference for the second example so both classes
    # have the same number of individual and pairwise training rows.
    differences = x - x[np.arange(len(texts)) ^ 1]
    paired = LogisticRegression(C=4., max_iter=1000).fit(
        vstack([x, differences]), np.tile(labels, 2))
    stylometry = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    stylometry.fit([style(t) for t in texts], labels)
    terms = vec.get_feature_names_out()
    model = dict(task="explicit_same_day_footage_assertion", synthetic_only=True,
                 training_sha256=hashlib.sha256(json.dumps(training, sort_keys=True).encode()).hexdigest(),
                 intercept=float(paired.intercept_[0]),
                 features={term: [float(idf), float(coef)] for term, idf, coef in
                           zip(terms, vec.idf_, paired.coef_[0])})
    exported = json.dumps(model, ensure_ascii=False, separators=(",", ":")) + "\n"
    model = json.loads(exported)
    logits = np.array([score(t, model) for t in held])
    np.testing.assert_allclose(logits, paired.decision_function(xt), atol=1e-10)
    guesses = {
        "cue_present": [1] * len(held),
        "style_only": stylometry.predict([style(t) for t in held]).tolist(),
        "existing_parser": [rule(r["text"]) for r in test],
        "char_logistic": ordinary.predict(xt).tolist(),
        "char_logistic_paired": (logits > 0).astype(int).tolist(),
    }
    result = dict(source="Authored synthetic contrasts only. No natural post labels.",
                  dataset_sha256=hashlib.sha256(PAIRS.read_bytes()).hexdigest(),
                  versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__),
                  train_captions=len(training), test_captions=len(test), features=len(terms),
                  train_scenarios=len({r["group"] for r in training}),
                  test_scenarios=len({r["group"] for r in test}), scores={}, errors={})
    for name, predictions in guesses.items():
        result["scores"][name] = {}
        for lang in ("all", *LANGUAGES):
            indices = [i for i, row in enumerate(test) if lang == "all" or lang == row["lang"]]
            result["scores"][name][lang] = metrics(
                [test[i]["label"] for i in indices], [predictions[i] for i in indices])
        result["errors"][name] = [
            [r["group"], r["lang"], r["label"]] for r, p in zip(test, predictions) if r["label"] != p
        ]
    MODEL.write_text(exported, encoding="utf8")
    (ROOT / "scope_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({m: r["all"] for m, r in result["scores"].items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("train")
    commands.add_parser("score").add_argument("caption")
    args = parser.parse_args()
    if args.action == "train":
        train()
    else:
        margin = score(args.caption, json.loads(MODEL.read_text(encoding="utf8")))
        print(json.dumps(dict(synthetic_probe=True, uncalibrated_margin=margin,
                              claims_same_day=margin > 0 if margin is not None else None)))
