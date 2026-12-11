"""Diagnostic recovery of two short publisher-quoted spans; no full-transcript gold is inferred."""

import csv
import json
import re
import unicodedata
from contextlib import closing
from pathlib import Path
from src.benchmark.catalog import connect


def normalize(text):
    return re.sub(r"[\s।,.!?]+", " ", unicodedata.normalize("NFC", text)).strip()


def best_span_edits(needle, text):
    previous = [0] * (len(text) + 1)
    for i, left in enumerate(needle, 1):
        current = [i]
        for j, right in enumerate(text, 1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right))
            )
        previous = current
    return min(previous)


if __name__ == "__main__":
    with (
        closing(connect()) as db,
        Path("research/experiments/published_span_checks.csv").open(
            "w", newline=""
        ) as f,
    ):
        w = csv.writer(f)
        w.writerow(
            [
                "sample",
                "extractor",
                "quoted_span",
                "exact_substring",
                "min_character_edits",
                "reference_characters",
                "investigation",
            ]
        )
        for case, extractor, quote in [
            ("RS0003", "EasyOCR", "भूकम्पले लडायो घर"),
            ("RS0005", "Whisper", "मुग्लिङको पहिरो"),
        ]:
            row = db.execute(
                """SELECT m.value_json,e.investigation FROM machine_features m JOIN posts p ON p.asset_id=m.asset_id
                         JOIN claims c ON c.post_id=p.id JOIN evidence e ON c.sample_id=e.sample_id WHERE c.sample_id=? AND m.extractor=?""",
                (case, extractor),
            ).fetchone()
            if not row:
                raise ValueError("Run OCR/ASR extraction first")
            obs = json.loads(row[0])
            text = normalize(
                obs if isinstance(obs, str) else (obs or {}).get("full_text", "")
            )
            target = normalize(quote)
            w.writerow(
                [
                    case,
                    extractor,
                    quote,
                    target in text,
                    best_span_edits(target, text),
                    len(target),
                    row[1],
                ]
            )
