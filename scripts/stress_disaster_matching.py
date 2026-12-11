"""Controlled, local-only transformations of one documented reference. No derivatives are released."""

import csv
import tempfile
import subprocess
from contextlib import closing
from pathlib import Path

from src.benchmark.catalog import connect
from src.benchmark.matching import active_references, features, rank

EDITS = {
    "reencode": "scale=360:-2",
    "crop": "crop=trunc(iw*.75/2)*2:trunc(ih*.75/2)*2,scale=360:-2",
    "mirror": "hflip,scale=360:-2",
    "low_resolution": "scale=144:-2",
    "speed": "setpts=PTS/1.35,scale=360:-2",
    "text_overlay": "scale=360:-2,drawtext=text=Archive:x=10:y=10:fontsize=24:fontcolor=white",
    "partial_clip": "scale=360:-2",
    "audio_replacement": "scale=360:-2",
    "screen_border": "scale=300:200,pad=400:300:50:50:gray",
    "combined": "crop=trunc(iw*.8/2)*2:trunc(ih*.8/2)*2,hflip,scale=180:-2",
}


def main():
    with closing(connect()) as db:
        refs = active_references(db)
        origin = db.execute(
            "SELECT reference_id FROM evidence WHERE sample_id='RS0003'"
        ).fetchone()[0]
    ref = next((r for r in refs if r["id"] == origin), None)
    if ref is None:
        raise SystemExit("Hydrate RS0003 reference first")
    gallery = [(r, features(r["local_path"], r["sha256"])) for r in refs]
    output = Path("research/experiments/robustness.csv")
    with tempfile.TemporaryDirectory() as td, output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "source_case",
                "transformation",
                "synthetic",
                "rank",
                "accepted_correct",
                "gallery_size",
            ]
        )
        for name, filters in EDITS.items():
            out = Path(td) / "variant.mp4"
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-ss",
                "3" if name == "partial_clip" else "0",
                "-i",
                ref["local_path"],
            ]
            if name == "audio_replacement":
                cmd += [
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=330",
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:a",
                    "aac",
                ]
            else:
                cmd += ["-an"]
            cmd += [
                "-t",
                "6" if name == "partial_clip" else "14",
                "-vf",
                filters,
                "-threads",
                "2",
                "-c:v",
                "libx264",
                "-crf",
                "30",
                str(out),
            ]
            subprocess.run(cmd, check=True, timeout=50)
            ranks = rank(features(out), gallery)
            pos = next(i for i, r in enumerate(ranks, 1) if r["reference_id"] == origin)
            writer.writerow(
                [
                    "RS0003",
                    name,
                    True,
                    pos,
                    pos == 1 and ranks[0]["verified"],
                    len(gallery),
                ]
            )
            f.flush()


if __name__ == "__main__":
    main()
