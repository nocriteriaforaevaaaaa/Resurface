#!/usr/bin/env python
"""Locate the time range(s) inside each news video where actual disaster footage is shown
(as opposed to anchors, studio graphics, interviews, title cards, maps, slideshows).

Method: sample frames, score each with OpenCLIP zero-shot (disaster-footage prompts for
the video's category vs. studio/anchor/graphic prompts), smooth the per-frame scores, and
merge into segments. This is a PROPOSAL: contact sheets are written next to the result so a
reviewer (human or agent) can confirm/adjust the boundaries by eye.

Per video writes <work>/<video_id>.json and <work>/<video_id>_sheet<N>.jpg. Nothing touches
the DB / FAISS index. Videos are downloaded video-only at low res into a temp dir and deleted.

Usage:
    python scripts/find_disaster_segments.py --sheet data/candidate_videos_new_agent_checked.xlsx --work /tmp/seg
    python scripts/find_disaster_segments.py --local data/raw_videos --sheet data/candidate_videos_merged.xlsx --work /tmp/seg
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import openpyxl
import torch
from loguru import logger
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent

DISASTER_PROMPTS = {
    "flood": ["flood water covering a road and houses", "a river in flood with brown muddy water", "people wading through floodwater"],
    "landslide": ["a landslide with mud and debris blocking a road on a hillside", "collapsed hillside and rocks across a highway", "vehicles buried under a landslide"],
    "fire": ["a large fire with flames and thick smoke", "a burning building at night", "a forest fire burning on a hillside"],
    "earthquake": ["collapsed houses and rubble after an earthquake", "damaged buildings with cracked walls", "people searching through rubble"],
    "other": ["an avalanche or snow slide on a mountain", "rescuers in snow on a mountain", "a glacier collapse and flood"],
    "severe_weather": ["a violent storm damaging buildings", "heavy hail and wind damage", "fallen trees and damaged roofs"],
    "infrastructure_failure": ["a collapsed bridge", "a broken dam or washed away road", "a collapsed building"],
}
GENERIC = ["a natural disaster scene with destruction", "emergency rescue operation at a disaster site"]
NON_FOOTAGE = [
    "a news anchor sitting in a television studio",
    "a news channel graphic with headline text and logo",
    "a person speaking to the camera in an interview",
    "a map or infographic with text",
    "a title card or logo animation with text on a plain background",
    "a still photo slideshow with captions",
    "an official giving a press conference at a podium",
]


def vid_from_url(url: str) -> str:
    m = re.search(r"(?:v=|youtu\.be/)([\w-]{11})", url)
    return m.group(1) if m else re.sub(r"\W", "_", url)[-20:]


def download(url: str, dest: Path) -> Path | None:
    import yt_dlp

    opts = {
        "outtmpl": str(dest / "%(id)s.%(ext)s"),
        "format": "worstvideo[height>=240]/worstvideo/worst",
        "quiet": True, "noprogress": True,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as y:
            info = y.extract_info(url, download=True)
        files = list(dest.glob(f"{info['id']}.*"))
        return files[0] if files else None
    except Exception as exc:
        logger.error(f"download failed {url}: {exc}")
        return None


FFMPEG = shutil.which("ffmpeg") or "/opt/anaconda3/bin/ffmpeg"
FFPROBE = shutil.which("ffprobe") or "/opt/anaconda3/bin/ffprobe"


def probe_duration(path: Path) -> float:
    import subprocess

    try:
        out = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return float(out)
    except Exception:
        return 0.0


def sample_frames_ffmpeg(path: Path, step_s: float, max_frames: int, duration: float):
    """Fallback for streams OpenCV stops decoding early (e.g. some AV1/VP9 video-only files)."""
    import subprocess

    if duration > step_s * max_frames:
        step_s = duration / max_frames
    tmp = Path(tempfile.mkdtemp(prefix="ff_"))
    try:
        subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-vf", f"fps=1/{step_s},scale=360:-2",
                        "-q:v", "4", str(tmp / "f_%05d.jpg")], capture_output=True, timeout=900)
        files = sorted(tmp.glob("f_*.jpg"))
        frames = [Image.open(f).convert("RGB") for f in files]
        for im in frames:
            im.load()
        times = np.array([i * step_s for i in range(len(frames))])
        return frames, times, duration, step_s
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def sample_frames(path: Path, step_s: float, max_frames: int):
    frames, times, dur, step = _sample_frames_cv2(path, step_s, max_frames)
    real = probe_duration(path)
    if real > 20 and (len(times) == 0 or times[-1] < 0.6 * real):
        logger.warning(f"{path.name}: OpenCV decoded only {times[-1] if len(times) else 0:.0f}s of {real:.0f}s; using ffmpeg")
        f2, t2, d2, s2 = sample_frames_ffmpeg(path, step_s, max_frames, real)
        if len(t2) > len(times):
            return f2, t2, d2, s2
    return frames, times, dur, step


def _sample_frames_cv2(path: Path, step_s: float, max_frames: int):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    duration = n / fps if n else 0
    if duration > step_s * max_frames:
        step_s = duration / max_frames
    every = max(1, int(round(step_s * fps)))
    frames, times, i = [], [], 0
    while True:
        if not cap.grab():
            break
        if i % every == 0:
            ok, fr = cap.retrieve()
            if ok:
                h, w = fr.shape[:2]
                scale = 360 / max(w, 1)
                fr = cv2.resize(fr, (360, max(1, int(h * scale))))
                frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
                times.append(i / fps)
        i += 1
    cap.release()
    return frames, np.array(times), duration or (times[-1] if len(times) else 0), step_s


_MODEL = None


def clip():
    global _MODEL
    if _MODEL is None:
        import open_clip
        from src.config import settings

        dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        m, _, pre = open_clip.create_model_and_transforms(settings.open_clip_model_name, pretrained=settings.open_clip_pretrained)
        tok = open_clip.get_tokenizer(settings.open_clip_model_name)
        _MODEL = (m.to(dev).eval(), pre, tok, dev)
    return _MODEL


@torch.no_grad()
def text_emb(prompts):
    m, _, tok, dev = clip()
    t = m.encode_text(tok(prompts).to(dev))
    return torch.nn.functional.normalize(t, dim=-1)


@torch.no_grad()
def image_emb(imgs, bs=48):
    m, pre, _, dev = clip()
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.stack([pre(im) for im in imgs[i:i + bs]]).to(dev)
        out.append(torch.nn.functional.normalize(m.encode_image(x), dim=-1))
    return torch.cat(out)


def disaster_score(img_emb, category: str) -> np.ndarray:
    pos = DISASTER_PROMPTS.get(category, []) + GENERIC
    P, N = text_emb(pos), text_emb(NON_FOOTAGE)
    sp = (img_emb @ P.T).max(1).values
    sn = (img_emb @ N.T).max(1).values
    # softmax over the best positive vs best negative prompt (CLIP logit scale ~100)
    return torch.sigmoid(100 * (sp - sn)).cpu().numpy()


def smooth(x: np.ndarray, k: int = 3) -> np.ndarray:
    if len(x) < k:
        return x
    pad = np.pad(x, (k // 2, k // 2), mode="edge")
    return np.array([np.median(pad[i:i + k]) for i in range(len(x))])


def to_segments(times, scores, step, thr=0.5, min_len=3.0, max_gap=6.0):
    on = scores >= thr
    segs, start = [], None
    for i, flag in enumerate(on):
        if flag and start is None:
            start = i
        if (not flag or i == len(on) - 1) and start is not None:
            end = i if flag else i - 1
            segs.append([start, end])
            start = None
    merged: list[list[int]] = []
    for s, e in segs:
        if merged and times[s] - times[merged[-1][1]] - step <= max_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    out = []
    for s, e in merged:
        a, b = float(times[s]), float(times[e] + step)
        if b - a >= min_len:
            out.append({"start_s": round(a, 1), "end_s": round(b, 1), "mean_score": round(float(scores[s:e + 1].mean()), 3)})
    return out


def fmt(t: float) -> str:
    t = int(round(t))
    return f"{t // 60:02d}:{t % 60:02d}"


def contact_sheets(frames, times, scores, out_prefix: Path, per_sheet=24, max_sheets=4):
    idx = np.linspace(0, len(frames) - 1, min(len(frames), per_sheet * max_sheets)).astype(int)
    paths = []
    for n in range(0, len(idx), per_sheet):
        chunk = idx[n:n + per_sheet]
        cols, tw = 6, 240
        rows = -(-len(chunk) // cols)
        th = int(tw * 9 / 16) + 18
        sheet = Image.new("RGB", (cols * tw, rows * th), "black")
        d = ImageDraw.Draw(sheet)
        for j, k in enumerate(chunk):
            im = frames[k].copy()
            im.thumbnail((tw, th - 18))
            x, y = (j % cols) * tw, (j // cols) * th
            sheet.paste(im, (x, y + 18))
            d.text((x + 3, y + 3), f"{fmt(times[k])}  s={scores[k]:.2f}", fill="yellow")
        p = out_prefix.parent / f"{out_prefix.name}_sheet{n // per_sheet + 1}.jpg"
        sheet.save(p, quality=70)
        paths.append(str(p))
    return paths


def process(vid: str, url: str, category: str, local: Path | None, work: Path, tmp_root: Path):
    res_path = work / f"{vid}.json"
    if res_path.exists():
        return json.loads(res_path.read_text())
    src, tmp = local, None
    if src is None:
        tmp = Path(tempfile.mkdtemp(dir=tmp_root))
        src = download(url, tmp)
    if src is None or not src.exists():
        res = {"video_id": vid, "video_url": url, "error": "download_failed"}
    else:
        frames, times, dur, step = sample_frames(src, step_s=1.0, max_frames=300)
        if not frames:
            res = {"video_id": vid, "video_url": url, "error": "no_frames"}
        else:
            emb = image_emb(frames)
            raw = disaster_score(emb, category)
            sc = smooth(raw)
            segs = to_segments(times, sc, step)
            sheets = contact_sheets(frames, times, sc, work / vid)
            res = {
                "video_id": vid, "video_url": url, "category": category,
                "duration_s": round(dur, 1), "sample_step_s": round(step, 2),
                "disaster_fraction": round(float((sc >= 0.5).mean()), 3),
                "proposed_segments": segs,
                "proposed_segments_mmss": [f"{fmt(s['start_s'])}-{fmt(s['end_s'])}" for s in segs],
                "contact_sheets": sheets,
                "frame_scores": [[round(float(t), 1), round(float(s), 3)] for t, s in zip(times, sc)],
            }
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    res_path.write_text(json.dumps(res, ensure_ascii=False))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--local", type=Path, help="dir of already-downloaded <youtube_id>.mp4 files to prefer")
    ap.add_argument("--only-approved", action="store_true", help="merged sheet: only approved+verified rows")
    ap.add_argument("--shard", default="0/1", help="i/n: process rows where index %% n == i")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    tmp_root = args.work / "_dl"
    tmp_root.mkdir(exist_ok=True)
    rows = list(openpyxl.load_workbook(args.sheet, read_only=True).active.iter_rows(values_only=True))
    hdr = list(rows[0])
    recs = [dict(zip(hdr, r)) for r in rows[1:] if r[0]]
    if args.only_approved:
        recs = [r for r in recs if r.get("approved_status") == "true" and r.get("verified_status") == "true"]
    i, n = map(int, args.shard.split("/"))
    recs = [r for k, r in enumerate(recs) if k % n == i][: args.limit]
    for k, r in enumerate(recs, 1):
        vid = vid_from_url(r["video_url"])
        cat = r.get("event_category_db") or r.get("disaster_type") or "other"
        local = (args.local / f"{vid}.mp4") if args.local and (args.local / f"{vid}.mp4").exists() else None
        res = process(vid, r["video_url"], cat, local, args.work, tmp_root)
        logger.info(f"[{k}/{len(recs)}] {vid} {cat} -> {res.get('proposed_segments_mmss', res.get('error'))}")


if __name__ == "__main__":
    main()
