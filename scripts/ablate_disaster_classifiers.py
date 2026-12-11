"""Dev-only fitted no-retrieval baselines on the same playable held-out claim cohort."""

import json
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from scripts.evaluate_disaster_claims import metrics
from src.benchmark.catalog import connect
from src.benchmark.matching import features
from src.benchmark.copy_search import vectors
from src.features.audio_fingerprint import load_audio
from src.features.ocr import extract_text


def spectrum(path):
    audio = load_audio(path, 30)
    if len(audio) < 512:
        return np.zeros(32)
    chunks = audio[: len(audio) // 512 * 512].reshape(-1, 512)
    energy = np.abs(np.fft.rfft(chunks * np.hanning(512), axis=1))[:, :256]
    return np.log1p(energy.reshape(len(chunks), 32, 8).mean(axis=(0, 2)))


def main():
    torch.set_num_threads(2)
    points = []
    with closing(connect()) as db, db:
        rows = db.execute("""SELECT c.sample_id,c.split,p.caption,a.local_path,a.sha256,a.id FROM claims c
                         JOIN posts p ON p.id=c.post_id JOIN assets a ON a.id=p.asset_id WHERE a.local_path IS NOT NULL ORDER BY c.sample_id""").fetchall()
        for r in rows:
            observed = db.execute(
                "SELECT value_json FROM machine_features WHERE extractor='EasyOCR' AND version='en-ne-one-frame' AND asset_id=?",
                (r["id"],),
            ).fetchone()
            if observed:
                text = json.loads(observed[0])
            else:
                with tempfile.TemporaryDirectory() as folder:
                    pic = Path(folder) / "sample.jpg"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-ss",
                            "1",
                            "-i",
                            r["local_path"],
                            "-frames:v",
                            "1",
                            "-vf",
                            "scale=720:-2",
                            "-threads",
                            "1",
                            str(pic),
                        ],
                        check=True,
                        timeout=20,
                    )
                    text, _ = extract_text(pic)
                db.execute(
                    "INSERT INTO machine_features VALUES(?,?,?,?,?)",
                    (
                        r["id"],
                        "EasyOCR",
                        "en-ne-one-frame",
                        json.dumps(text),
                        "extracted" if text else "empty",
                    ),
                )
                db.commit()
            frames = features(r["local_path"], r["sha256"]).frames
            points.append(
                (
                    r["sample_id"],
                    r["split"],
                    r["caption"] or text,
                    vectors(frames, r["sha256"]).mean(axis=0),
                    spectrum(r["local_path"]),
                )
            )
        truth = dict(
            db.execute(
                "SELECT sample_id,verdict FROM annotations WHERE origin='published_fact_check'"
            )
        )
    train = np.array([p[1] == "dev" for p in points])
    test = ~train
    tf = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=2000)
    tf.fit([p[2] for p in points if p[1] == "dev"])
    texts = tf.transform([p[2] for p in points]).toarray()
    modalities = {
        "text_only": texts,
        "visual_only": normalize(np.stack([p[3] for p in points])),
        "audio_only": normalize(np.stack([p[4] for p in points])),
    }
    modalities["multimodal_no_retrieval"] = np.concatenate(
        list(modalities.values()), axis=1
    )
    labels = np.array([truth[p[0]] for p in points])
    result = {
        "dev_count": int(train.sum()),
        "test_count": int(test.sum()),
        "test_ids": [p[0] for p in points if p[1] == "test"],
        "metrics": {},
    }
    for name, values in modalities.items():
        model = LogisticRegression(
            C=1, class_weight="balanced", random_state=0, max_iter=300
        )
        model.fit(values[train], labels[train])
        predicted = model.predict(values[test])
        result["metrics"][name] = metrics(
            [{"truth": a, "prediction": b} for a, b in zip(labels[test], predicted)],
            "prediction",
        )
    Path("research/experiments/no_retrieval_ablation.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
