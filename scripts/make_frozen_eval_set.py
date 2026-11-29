#!/usr/bin/env python
"""Frozen, incident-split evaluation set (roadmap step 0).

Why a new set: the old ``test_set.csv`` and ``holdout.csv`` cover only 5 incidents and SHARE them
(INC010/013/045/047), and our thresholds were tuned on ``test_set.csv``. A reviewer will ask for
a test split whose incidents were never looked at while tuning. This script

* picks one archived source video per incident (as many incidents as ``--max-sources``),
* assigns every incident to ``dev`` or ``test`` by a fixed hash (incidents used by the old sets
  are forced into ``dev``), so no incident appears in both splits,
* cuts a 20 s segment and renders the edits people actually make (below),
* writes ``data/eval/frozen_v1/manifest.csv`` with a SHA-256 per clip. Once frozen, the test
  split is only run for final numbers -- never for tuning.

Edits: recompress, crop_70, mirror, mirror_crop, text_overlay (ticker + logo), speed_125,
vertical_9x16 (blurred-fill phone repost), pip_40 (picture-in-picture over another incident's
footage), screen_record (perspective + noise + moire-ish blur), combine (two sources back to back),
grade (colour grade + grain).

Hard negatives (same incident filmed by another camera, same channel graphics with other
footage) cannot be synthesised: they must be real videos NOT in the archive, collected by
hand, and added to the manifest with ``expected_label=insufficient_evidence``.

    python scripts/make_frozen_eval_set.py --max-sources 40
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import settings  # noqa: E402
from src.storage.remote import ensure_local  # noqa: E402

OUT = ROOT / "data" / "eval" / "frozen_v1"
SEG = 20.0
OLD_SET_INCIDENTS = {"INC010", "INC013", "INC045", "INC046", "INC047"}
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
ENC = ["-c:v", "libx264", "-crf", "28", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k"]

EDITS = {
    "recompress": "scale=640:-2",
    "crop_70": "crop=iw*0.7:ih*0.7,scale=640:-2",
    "mirror": "hflip,scale=640:-2",
    "mirror_crop": "hflip,crop=iw*0.8:ih*0.8,eq=saturation=1.3:brightness=0.04,scale=640:-2",
    "text_overlay": (
        "scale=640:-2,drawbox=y=ih*0.8:w=iw:h=ih*0.2:color=red@0.85:t=fill,"
        f"drawtext=fontfile='{FONT}':text='BREAKING NEWS - FLOOD TODAY':x=12:y=h*0.84:fontsize=h/14:fontcolor=white,"
        f"drawtext=fontfile='{FONT}':text='LIVE TV':x=w-tw-12:y=10:fontsize=h/16:fontcolor=yellow"
    ),
    "speed_125": "setpts=PTS/1.25,scale=640:-2",
    "vertical_9x16": (
        "split[a][b];[a]scale=360:640:force_original_aspect_ratio=increase,crop=360:640,boxblur=20[bg];"
        "[b]scale=360:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2"
    ),
    "screen_record": (
        "scale=640:-2,pad=iw*1.12:ih*1.12:(ow-iw)/2:(oh-ih)/2:color=0x202020,"
        "perspective=x0=30:y0=12:x1=W-10:y1=30:x2=10:y2=H-18:x3=W-34:y3=H-6:sense=destination,"
        "noise=alls=12:allf=t,eq=brightness=0.05:contrast=0.9,scale=640:-2"
    ),
    "grade": "scale=640:-2,curves=preset=vintage,noise=alls=8:allf=t",
}
TWO_INPUT = {"pip_40", "combine"}
# pip_studio: the archived clip inset over footage that is NOT in the archive (a negative clip),
# like a TV studio / anchor background. Realistic PiP: nothing else in the frame matches.
NON_ARCHIVE_BG = "pip_studio"
# Restyled copies (roadmap step 7 proxies for AI restyling): rendered frame by frame with OpenCV
# at 8 fps, no audio. These are filters, NOT diffusion regeneration -- report them as proxies.
RESTYLE = ("cartoon", "paint_filter")


def render_restyle(edit: str, src: Path, start: float, dst: Path) -> bool:
    import cv2
    import numpy as np

    if dst.exists() and dst.stat().st_size > 0:
        return True
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    step = max(1, round(fps / 8))
    out = None
    n = 0
    while n < SEG * fps:
        ok, fr = cap.read()
        if not ok:
            break
        if n % step == 0:
            h, w = fr.shape[:2]
            fr = cv2.resize(fr, (640, int(640 * h / w) // 2 * 2))
            if edit == "cartoon":
                fr = cv2.stylization(fr, sigma_s=60, sigma_r=0.45)
            else:
                fr = cv2.bilateralFilter(cv2.bilateralFilter(fr, 9, 80, 80), 9, 80, 80)
                fr = (fr // 48) * 48 + 24
                hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
                hsv[..., 0] = (hsv[..., 0].astype(int) + 25) % 180
                fr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            if out is None:
                out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), 8, (fr.shape[1], fr.shape[0]))
            out.write(fr)
        n += 1
    cap.release()
    if out is not None:
        out.release()
    return dst.exists() and dst.stat().st_size > 0


def sh(cmd: list[str]) -> bool:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("  ffmpeg:", r.stderr.strip().splitlines()[-1][:200] if r.stderr.strip() else r.returncode)
    return r.returncode == 0


def duration(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def split_for(incident: str) -> str:
    if incident in OLD_SET_INCIDENTS:
        return "dev"
    return "dev" if int(hashlib.sha1(incident.encode()).hexdigest(), 16) % 2 == 0 else "test"


def render(edit: str, src: Path, start: float, dst: Path, other: tuple[Path, float] | None) -> bool:
    if dst.exists() and dst.stat().st_size > 0:
        return True
    base = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-t", f"{SEG:.0f}", "-i", str(src)]
    if edit in EDITS:
        vf = EDITS[edit]
        af = ["-af", "atempo=1.25"] if edit == "speed_125" else []
        flag = "-filter_complex" if ";" in vf else "-vf"
        return sh(base + [flag, vf] + af + ENC + [str(dst)])
    o_path, o_start = other
    second = ["-ss", f"{o_start:.2f}", "-t", f"{SEG:.0f}", "-i", str(o_path)]
    if edit in ("pip_40", NON_ARCHIVE_BG):  # the archived clip shrunk into the corner of unrelated footage
        fc = ("[1:v]scale=640:360:force_original_aspect_ratio=increase,crop=640:360,setsar=1[bg];"
              "[0:v]scale=256:-2[fg];[bg][fg]overlay=W-w-12:12[v]")
        return sh(base + second + ["-filter_complex", fc, "-map", "[v]", "-map", "1:a?"] + ENC + [str(dst)])
    # combine: 10 s of the archived clip, then 10 s of another archived clip
    fc = ("[0:v]trim=0:10,setpts=PTS-STARTPTS,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1[a];"
          "[1:v]trim=0:10,setpts=PTS-STARTPTS,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1[b];"
          "[a][b]concat=n=2:v=1:a=0[v]")
    return sh(base + second + ["-filter_complex", fc, "-map", "[v]", "-an"] + ENC[:8] + [str(dst)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-sources", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    kmap = list(csv.DictReader((ROOT / "data/eval/keyframe_map.csv").open()))
    url2vid = {r["source_url"]: r["video_id"] for r in kmap}
    by_incident: dict[str, list[dict]] = {}
    for r in csv.DictReader((ROOT / "data/incident_groups_draft.csv").open()):
        vid = url2vid.get(r["video_url"])
        if vid:
            by_incident.setdefault(r["incident_id"], []).append({**r, "video_id": vid})
    incidents = sorted(by_incident)
    rng.shuffle(incidents)
    incidents = incidents[: args.max_sources]

    (OUT / "videos").mkdir(parents=True, exist_ok=True)
    sources = []
    for inc in incidents:
        cand = sorted(by_incident[inc], key=lambda r: r["video_id"])
        pick = rng.choice(cand)
        try:
            p = ensure_local(settings.raw_videos_dir / f"{pick['video_id']}_norm.mp4")
        except Exception as exc:
            print(f"skip {inc}: {str(exc)[:80]}")
            continue
        d = duration(p)
        if d < SEG + 4:
            print(f"skip {inc}: video only {d:.0f}s")
            continue
        start = rng.uniform(max(2.0, d * 0.08), max(2.5, d * 0.85 - SEG))
        sources.append({**pick, "path": p, "start": start, "incident": inc})
        print(f"{inc} -> {pick['video_id']} ({pick['channel_name']}) @ {start:.0f}s of {d:.0f}s", flush=True)

    negs = [p for p in sorted((ROOT / "data/eval/videos").glob("neg_*.mp4")) if p.stem.split("_")[1].isdigit()]
    rows = []
    for i, s in enumerate(sources):
        others = [o for o in sources if o["incident"] != s["incident"]]
        other = rng.choice(others) if others else None
        place = (s.get("location") or "Nepal").split(",")[0].strip()[:40]
        dtype = s.get("disaster_type") or "disaster"
        for edit in list(EDITS) + sorted(TWO_INPUT) + [NON_ARCHIVE_BG] + list(RESTYLE):
            if edit in TWO_INPUT and other is None:
                continue
            name = f"{s['video_id'][:8]}_{edit}.mp4"
            dst = OUT / "videos" / name
            if edit in RESTYLE:
                ok = render_restyle(edit, s["path"], s["start"], dst)
            elif edit == NON_ARCHIVE_BG:
                if not negs:
                    continue
                ok = render(edit, s["path"], s["start"], dst, (negs[i % len(negs)], 1.0))
            else:
                ok = render(edit, s["path"], s["start"], dst, (other["path"], other["start"]) if other else None)
            if not ok:
                continue
            rows.append({
                "video_path": f"videos/{name}",
                "caption": f"{dtype.replace('_', ' ').title()} in {place} today",
                "expected_label": "old_video_reposted_as_recent",
                "expected_video_id": s["video_id"],
                # combine contains two archived sources; either is a correct match
                "also_correct_video_id": other["video_id"] if edit == "combine" else "",
                # second archived video present in the clip (PiP background / combine part 2):
                # matching it is not a false match
                "other_video_id": other["video_id"] if edit in TWO_INPUT else "",
                "other_incident_id": other["incident"] if edit in TWO_INPUT else "",
                "post_timestamp": "2026-11-16T16:57:03+00:00",
                "edit": edit,
                "incident_id": s["incident"],
                "split": split_for(s["incident"]),
                "source_segment_start_s": round(s["start"], 2),
                "sha256": sha256(dst),
            })
        print(f"[{i + 1}/{len(sources)}] {s['video_id'][:8]} rendered", flush=True)

    # existing negative clips (not in the archive): split them deterministically too
    for p in sorted((ROOT / "data/eval/videos").glob("neg_*.mp4")):
        if not p.stem.split("_")[1].isdigit():  # skip derived files such as neg_04.norm.mp4
            continue
        rows.append({
            "video_path": f"../videos/{p.name}", "caption": "", "expected_label": "insufficient_evidence",
            "expected_video_id": "", "also_correct_video_id": "", "other_video_id": "", "other_incident_id": "",
            "post_timestamp": "", "edit": "negative",
            "incident_id": "", "split": "dev" if int(p.stem.split("_")[1]) % 2 else "test",
            "source_segment_start_s": "", "sha256": sha256(p),
        })

    with (OUT / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_test = sum(r["split"] == "test" for r in rows)
    print(f"wrote {len(rows)} rows ({n_test} test, {len(rows) - n_test} dev) -> {OUT / 'manifest.csv'}")


if __name__ == "__main__":
    main()
