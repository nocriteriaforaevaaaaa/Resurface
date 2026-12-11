"""Compare masked query pixels and audio only. Save machine text in the private catalog."""

import argparse
import csv
import json
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from src.benchmark.catalog import connect
from src.benchmark.matching import active_references, features
from src.features.audio_fingerprint import AudioIndex, fingerprint, load_audio
from src.benchmark.copy_search import vectors
from src.features.ocr import extract_text
from src.features.whisper_asr import transcribe
from src.config import settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--text",
        action="store_true",
        help="Run local EasyOCR and Whisper on one frame and 12 seconds of each captured query",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    with closing(connect()) as db, db:
        refs = active_references(db)
        queries = db.execute("""SELECT a.*,c.sample_id,e.reference_id FROM claims c JOIN posts p ON c.post_id=p.id
                    JOIN assets a ON a.id=p.asset_id JOIN evidence e ON e.sample_id=c.sample_id
                    WHERE c.pool='A' AND a.local_path IS NOT NULL ORDER BY c.sample_id""").fetchall()

        def encode(asset):
            frames = features(asset["local_path"], asset["sha256"]).frames
            return vectors(frames, asset["sha256"])

        refvs = [encode(r) for r in refs]
        audio = AudioIndex.build(
            [(r["id"], *fingerprint(load_audio(r["local_path"], 45))) for r in refs]
        )
        out = []
        for q in queries:
            vs = encode(q)
            reference_ids = [r["id"] for r in refs]
            scores = [float(np.max(vs @ v.T, axis=1).mean()) for v in refvs]
            ranking = [reference_ids[i] for i in np.argsort(-np.asarray(scores))]
            hits = [
                audio.video_ids[h.video_index]
                for h in audio.query(load_audio(q["local_path"], 45), len(refs))
            ]
            gold = q["reference_id"]
            row = dict(
                sample=q["sample_id"],
                closed=gold in reference_ids,
                sscd_rank=ranking.index(gold) + 1 if gold in ranking else None,
                audio_rank=hits.index(gold) + 1 if gold in hits else None,
                audio_candidates=len(hits),
            )
            existing = {
                r[0]: json.loads(r[1])
                for r in db.execute(
                    "SELECT extractor,value_json FROM machine_features WHERE asset_id=? AND ((extractor='EasyOCR' AND version='en-ne-one-frame') OR (extractor='Whisper' AND version=?))",
                    (q["id"], settings.whisper_model_name + "-12s"),
                )
            }
            if args.text and "Whisper" in existing and "EasyOCR" in existing:
                asr = existing["Whisper"] or {}
                row.update(
                    ocr_characters=len(existing["EasyOCR"]),
                    asr_characters=len(asr.get("full_text", "")),
                    asr_language=asr.get("language"),
                )
            elif args.text:
                with tempfile.TemporaryDirectory() as td:
                    pic = Path(td) / "frame.jpg"
                    wave = Path(td) / "audio.wav"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-loglevel",
                            "error",
                            "-ss",
                            "1",
                            "-i",
                            q["local_path"],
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
                        "INSERT OR REPLACE INTO machine_features VALUES(?,?,?,?,?)",
                        (
                            q["id"],
                            "EasyOCR",
                            "en-ne-one-frame",
                            json.dumps(text),
                            "extracted" if text else "empty",
                        ),
                    )
                    audio_run = subprocess.run(
                        [
                            "ffmpeg",
                            "-loglevel",
                            "error",
                            "-i",
                            q["local_path"],
                            "-vn",
                            "-t",
                            "12",
                            "-ac",
                            "1",
                            "-ar",
                            "16000",
                            str(wave),
                        ],
                        capture_output=True,
                        timeout=20,
                    )
                    asr = transcribe(wave) if audio_run.returncode == 0 else None
                    db.execute(
                        "INSERT OR REPLACE INTO machine_features VALUES(?,?,?,?,?)",
                        (
                            q["id"],
                            "Whisper",
                            settings.whisper_model_name + "-12s",
                            json.dumps(asr),
                            "extracted"
                            if asr and asr["full_text"]
                            else "empty_or_no_audio",
                        ),
                    )
                    row.update(
                        ocr_characters=len(text),
                        asr_characters=len(asr["full_text"]) if asr else 0,
                        asr_language=asr["language"] if asr else None,
                    )
                    db.commit()
            out.append(row)
        if out:
            with Path("research/experiments/modality_results.csv").open(
                "w", newline=""
            ) as f:
                writer = csv.DictWriter(f, fieldnames=out[0])
                writer.writeheader()
                writer.writerows(out)


if __name__ == "__main__":
    main()
