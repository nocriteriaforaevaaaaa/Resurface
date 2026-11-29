#!/usr/bin/env python
"""Offline A/B benchmark of frame descriptors for copy detection (roadmap steps 0-2).

Runs entirely locally (no Postgres, no Drive at query time), so every descriptor is scored on
identical query frames against the identical archive snapshot (data/eval/keyframe_map.csv).

Two suites
----------
1. **Clips**: the labelled evaluation clips (test_set, holdout, mirror) plus the negative clips.
   Per query we rank archive videos and report
     R@1 / R@5            true source video at rank 1 / in the top 5
     R@1 (lineage)        also accepting a known re-upload of the same footage
     TPR@0FP              share of positives whose correct-video score beats EVERY impostor score
                          (best score of a video from another incident, and every negative clip):
                          "how many reposts we catch with zero false accusations"
     AUC                  correct-video score vs impostor scores
2. **Transforms**: ~N archive keyframes, each edited synthetically (mirror, crops, rotation,
   blur, JPEG, text overlay, picture-in-picture, colour, letterbox, perspective "screen
   recording", cartoon stylisation); per transform the share of edited frames whose own source
   video is ranked first, and TPR at the strict threshold set by negative-clip frames.

Score normalisation (roadmap step 2) is reported alongside raw scores: each frame-level score is
reduced by the mean similarity of that query frame's 20th-40th neighbours in the archive (a
query-adaptive background estimate: generic scenes are similar to everything, copies are not).

    python scripts/bench_copy_descriptors.py --backends clip dinov2_b sscd --out reports/copy_bench
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageOps  # noqa: E402

from src.config import settings  # noqa: E402
from src.features import copy_descriptor as cd  # noqa: E402
from src.features.phash import strip_solid_borders  # noqa: E402

import faiss  # noqa: E402  (after torch: macOS OpenMP)

faiss.omp_set_num_threads(1)

EVAL = ROOT / "data" / "eval"
POS_SETS = ["test_set.csv", "holdout.csv", "test_set_mirror.csv"]
TOPK = 200


# ---------------------------------------------------------------- descriptors
class ClipBackend:
    """OpenCLIP baseline, using the production index and model."""

    dim = 512

    def __init__(self):
        from src.features.openclip_embed import _load_model

        self.model, self.preprocess, self.device = _load_model()

    @torch.no_grad()
    def embed(self, imgs, flip=False):
        out = []
        for i in range(0, len(imgs), 32):
            b = [strip_solid_borders(_pil(x)) for x in imgs[i : i + 32]]
            if flip:
                b = [ImageOps.mirror(x) for x in b]
            t = torch.stack([self.preprocess(x) for x in b]).to(self.device)
            f = self.model.encode_image(t)
            out.append((f / f.norm(dim=-1, keepdim=True)).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)

    def index(self):
        return faiss.read_index(str(settings.faiss_index_dir / "visual_index.faiss"))


class CopyBackend:
    def __init__(self, name):
        self.name = name
        self.dim = cd.BACKENDS[name].dim

    def embed(self, imgs, flip=False):
        return cd.embed([_pil(x) for x in imgs], self.name, flip=flip)

    def index(self):
        p = cd.copy_index_path(self.name)
        if not p.exists():
            raise SystemExit(f"{p} missing: run scripts/build_copy_index.py --backend {self.name}")
        return faiss.read_index(str(p))


def _pil(x):
    if isinstance(x, Image.Image):
        return x.convert("RGB")
    if isinstance(x, np.ndarray):
        return Image.fromarray(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))
    with Image.open(x) as im:
        return im.convert("RGB")


# ---------------------------------------------------------------- archive metadata
def load_archive():
    rows = list(csv.DictReader((EVAL / "keyframe_map.csv").open()))
    vec2vid = {int(r["faiss_vector_id"]): r["video_id"] for r in rows if r["faiss_vector_id"]}
    VEC2TS.update({int(r["faiss_vector_id"]): float(r["timestamp_seconds"]) for r in rows if r["faiss_vector_id"]})
    url2vid = {r["source_url"]: r["video_id"] for r in rows}
    bp = set(json.loads((settings.faiss_index_dir / "boilerplate_ids.json").read_text())["vector_ids"])
    incident = {}
    for r in csv.DictReader((ROOT / "data" / "incident_groups_draft.csv").open()):
        if r["video_url"] in url2vid:
            incident[url2vid[r["video_url"]]] = r["incident_id"]
    lineage = defaultdict(set)
    for r in csv.DictReader((ROOT / "data" / "footage_lineage_pairs.csv").open()):
        a, b = url2vid.get(r["url_a"]), url2vid.get(r["url_b"])
        if a and b:
            lineage[a].add(b)
            lineage[b].add(a)
    # Archive pairs proven (SIFT + RANSAC) to contain the same pixels: a match to either is a
    # correct copy match, not a false accusation (scripts/verify_shared_footage.py).
    shared = EVAL / "shared_footage_pairs.csv"
    if USE_SHARED and shared.exists():
        for r in csv.DictReader(shared.open()):
            if r["verdict"] == "confirmed" and r.get("team_decision", "") not in ("not_same", "title_card"):
                lineage[r["video_a"]].add(r["video_b"])
                lineage[r["video_b"]].add(r["video_a"])
    return rows, vec2vid, bp, incident, lineage


USE_SHARED = True
VEC2TS: dict[int, float] = {}
SCORING = "top3"  # "top3": mean of 3 best frames | "tn": Temporal Network aligned (roadmap step 3)


def sample_clip(path: Path, every_s=1.0, max_frames=32):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    dur = n / fps if fps else 0
    ts = list(np.arange(0.5, max(dur - 0.25, 0.6), every_s))
    if len(ts) > max_frames:
        ts = list(np.linspace(ts[0], ts[-1], max_frames))
    frames, times = [], []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if ok:
            frames.append(fr)
            times.append(float(t))
    cap.release()
    if WITH_TIMES:
        return frames, times
    return frames


WITH_TIMES = False


# ---------------------------------------------------------------- scoring
REGIONS = False  # --regions: also search sub-regions of each frame (roadmap step 5)


def _sample_with_times(path):
    global WITH_TIMES
    WITH_TIMES = True
    try:
        return sample_clip(path)
    finally:
        WITH_TIMES = False


def frame_scores(backend, index, vec2vid, bp, frames):
    """Per query frame: {video_id: (raw best sim, normalised best sim)}, mirror included.
    With REGIONS, each frame also contributes its sub-region crops (corners, centre, insets)."""
    if not frames:
        return []
    out = [defaultdict(lambda: (-1.0, -1.0, -1.0)) for _ in frames]
    passes = [(False, list(range(len(frames))), frames), (True, list(range(len(frames))), frames)]
    if REGIONS:
        owner, crops = [], []
        for fi, fr in enumerate(frames):
            for c in cd.region_crops(_pil(fr)):
                owner.append(fi)
                crops.append(c)
        passes.append((False, owner, crops))
    for flip, owner, imgs in passes:
        q = backend.embed(imgs, flip=flip)
        S, I = index.search(q.astype(np.float32), TOPK)
        for k in range(len(imgs)):
            f = owner[k]
            bg = float(S[k, 20:40].mean())
            for s, i in zip(S[k], I[k]):
                i = int(i)
                if i < 0 or i in bp:
                    continue
                v = vec2vid.get(i)
                if v is None:
                    continue
                raw, nrm, ts = out[f][v]
                if float(s) - bg > nrm:
                    nrm, ts = float(s) - bg, VEC2TS.get(i, -1.0)
                out[f][v] = (max(raw, float(s)), nrm, ts)
    return out


def video_scores(fs, which=0, top=3):
    """Video score = mean of its top-3 per-frame scores (one coincidental frame is not enough)."""
    per = defaultdict(list)
    for d in fs:
        for v, sc in d.items():
            per[v].append(sc[which])
    return {v: float(np.mean(sorted(s, reverse=True)[:top])) for v, s in per.items()}


def clip_video_scores(cache, key, which):
    """Video scores for a cached clip under the active SCORING."""
    fs = cache[key]
    times = cache.get(key + "#t")
    if SCORING == "tn" and times is not None and which == 1:
        from src.retrieval import temporal_network as tn

        per = defaultdict(list)
        for qt, d in zip(times, fs):
            for v, sc in d.items():
                if len(sc) > 2 and sc[2] >= 0:
                    per[v].append((qt, sc[2], sc[1]))
        return {v: tn.video_score(tn.align(m, min_sim=0.0)) for v, m in per.items()}
    return video_scores(fs, which)


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    neg = np.asarray(neg)
    return float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))


# ---------------------------------------------------------------- suite 1: clips
def clip_suite(backend, index, meta, cache_path: Path):
    import pickle

    cache = {}
    if cache_path.exists():
        cache = pickle.loads(cache_path.read_bytes())
    try:
        return _clip_suite(backend, index, meta, cache)
    finally:
        cache_path.write_bytes(pickle.dumps(
            {k: (v if k.endswith("#t") else [dict(d) for d in v]) for k, v in cache.items()}))


def _clip_suite(backend, index, meta, cache):
    rows, vec2vid, bp, incident, lineage = meta
    # (group, path relative to EVAL, truth video, extra acceptable video, edit)
    queries = []
    frozen = EVAL / "frozen_v1" / "manifest.csv"
    if frozen.exists():
        for r in csv.DictReader(frozen.open()):
            if r["expected_video_id"]:
                queries.append((f"frozen_{r['split']}", f"frozen_v1/{r['video_path']}", r["expected_video_id"],
                                r["also_correct_video_id"], r["edit"], r.get("other_video_id", "")))
    for name in POS_SETS:
        for r in csv.DictReader((EVAL / name).open()):
            if r.get("expected_video_id"):
                edit = Path(r["video_path"]).stem.split("_", 1)[-1]
                queries.append(("legacy", r["video_path"], r["expected_video_id"], "", edit, ""))
    negs = [p for p in sorted((EVAL / "videos").glob("neg_*.mp4")) if p.stem.split("_")[1].isdigit()]
    results = {}
    for which, tag in ((0, "raw"), (1, "norm")):
        pos_scores, imp_scores, r1, r5, r1l, per_q = [], [], 0, 0, 0, []
        for setname, vp, truth, also, edit, other in queries:
            path = EVAL / vp
            if not path.exists():
                continue
            if vp not in cache or vp + "#t" not in cache:
                frames, times = _sample_with_times(path)
                cache[vp] = frame_scores(backend, index, vec2vid, bp, frames)
                cache[vp + "#t"] = times
            vs = clip_video_scores(cache, vp, which)
            ranked = sorted(vs, key=vs.get, reverse=True)
            ok_set = {truth} | lineage.get(truth, set()) | ({also} if also else set())
            ranks = [ranked.index(v) + 1 for v in ({truth, also} - {""}) if v in ranked]
            rank = min(ranks) if ranks else 999
            r1 += rank == 1
            r5 += rank <= 5
            r1l += bool(ranked) and ranked[0] in ok_set
            # impostor = archived video from an incident that is NOT in the clip (the source's incident,
            # and for PiP/combine also the second clip's incident, are excluded: shared footage there is real)
            present = {v for v in (truth, other) if v}
            excl = set(ok_set) | {o for v in present for o in lineage.get(v, set())} | present
            incs = {incident.get(v) for v in present} - {None}
            imp = [s for v, s in vs.items() if v not in excl and incident.get(v) not in incs]
            pos_scores.append(max(vs.get(truth, -1.0), vs.get(also, -1.0) if also else -1.0))
            imp_scores.append(max(imp) if imp else -1.0)
            per_q.append({"set": setname, "edit": edit, "clip": vp, "rank": rank, "score": round(vs.get(truth, -1), 4),
                          "best_impostor": round(imp_scores[-1], 4)})
        neg_scores = []
        for p in negs:
            key = str(p.relative_to(EVAL))
            if key not in cache or key + "#t" not in cache:
                frames, times = _sample_with_times(p)
                cache[key] = frame_scores(backend, index, vec2vid, bp, frames)
                cache[key + "#t"] = times
            vs = clip_video_scores(cache, key, which)
            neg_scores.append(max(vs.values()) if vs else -1.0)
        n = len(pos_scores)
        thr = max(imp_scores + neg_scores)
        for q, p_s, i_s in zip(per_q, pos_scores, imp_scores):
            q["caught_0fp"] = bool(p_s > thr)
        groups = {}
        for key in sorted({q["set"] for q in per_q}):
            g = [q for q in per_q if q["set"] == key]
            groups[key] = {"n": len(g), "R@1": float(np.mean([q["rank"] == 1 for q in g])),
                           "R@5": float(np.mean([q["rank"] <= 5 for q in g])),
                           "TPR@0FP": float(np.mean([q["caught_0fp"] for q in g]))}
        by_edit = {}
        for e in sorted({q["edit"] for q in per_q if q["set"].startswith("frozen")}):
            g = [q for q in per_q if q["set"].startswith("frozen") and q["edit"] == e]
            by_edit[e] = {"n": len(g), "R@1": float(np.mean([q["rank"] == 1 for q in g])),
                          "TPR@0FP": float(np.mean([q["caught_0fp"] for q in g]))}
        results[tag] = {
            "groups": groups, "by_edit": by_edit,
            "n_pos": n, "n_neg_clips": len(neg_scores),
            "R@1": r1 / n, "R@5": r5 / n, "R@1_lineage": r1l / n,
            "TPR@0FP": float(np.mean([p > thr for p in pos_scores])),
            "TPR@0FP_negclips_only": float(np.mean([p > max(neg_scores) for p in pos_scores])),
            "AUC": auc(pos_scores, imp_scores + neg_scores),
            "threshold_0FP": thr, "per_query": per_q,
        }
    return results


# ---------------------------------------------------------------- suite 2: synthetic edits
def _font(size):
    for f in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial.ttf"):
        try:
            from PIL import ImageFont
            return ImageFont.truetype(f, size)
        except Exception:
            pass
    from PIL import ImageFont
    return ImageFont.load_default()


def make_transforms(rng: random.Random, distractors: list[Image.Image]):
    def crop(f):
        def t(im):
            w, h = im.size
            cw, ch = int(w * f), int(h * f)
            x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
            return im.crop((x, y, x + cw, y + ch))
        return t

    def rotate(im):
        return im.rotate(rng.choice([-10, 10]), resample=Image.BICUBIC, expand=False)

    def jpeg(im):
        import io
        b = io.BytesIO()
        im.save(b, "JPEG", quality=12)
        return Image.open(io.BytesIO(b.getvalue())).convert("RGB")

    def text(im):
        im = im.copy()
        d = ImageDraw.Draw(im)
        w, h = im.size
        d.rectangle((0, int(h * 0.78), w, h), fill=(180, 0, 0))
        d.text((10, int(h * 0.80)), "BREAKING NEWS  ताजा समाचार  FLOOD TODAY", fill="white", font=_font(max(14, h // 14)))
        d.text((w - w // 5, 8), "TV LIVE", fill="yellow", font=_font(max(12, h // 18)))
        return im

    def pip(im):
        bg = rng.choice(distractors).resize(im.size)
        w, h = im.size
        small = im.resize((int(w * 0.45), int(h * 0.45)))
        bg.paste(small, (w - small.size[0] - 10, 10))
        return bg

    def colour(im):
        from PIL import ImageEnhance
        im = ImageEnhance.Color(im).enhance(1.6)
        im = ImageEnhance.Brightness(im).enhance(0.8)
        return ImageEnhance.Contrast(im).enhance(1.3)

    def letterbox(im):
        # landscape clip pasted into a vertical 9:16 phone frame (black bars above and below)
        w, h = im.size
        canvas = Image.new("RGB", (w, int(w * 16 / 9)), (0, 0, 0))
        canvas.paste(im, (0, (canvas.size[1] - h) // 2))
        return canvas

    def screen(im):
        a = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        h, w = a.shape[:2]
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        j = 0.08
        dst = np.float32([[w * j, h * j * 0.6], [w * (1 - j * 0.5), h * j], [w * (1 - j), h * (1 - j * 0.4)], [w * j * 0.4, h * (1 - j)]])
        a = cv2.warpPerspective(a, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=(40, 40, 40))
        a = cv2.GaussianBlur(a, (3, 3), 0)
        a = np.clip(a * 0.9 + 25, 0, 255).astype(np.uint8)
        return Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))

    def cartoon(im):
        a = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        a = cv2.stylization(a, sigma_s=60, sigma_r=0.45)
        return Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))

    def pencil(im):
        a = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        _g, colour = cv2.pencilSketch(a, sigma_s=50, sigma_r=0.07, shade_factor=0.05)
        return Image.fromarray(cv2.cvtColor(colour, cv2.COLOR_BGR2RGB))

    def paint(im):
        # posterised, heavily smoothed "painterly / AI filter" look with a shifted palette
        a = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        a = cv2.bilateralFilter(cv2.bilateralFilter(a, 9, 80, 80), 9, 80, 80)
        a = (a // 48) * 48 + 24
        hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0].astype(int) + 25) % 180
        return Image.fromarray(cv2.cvtColor(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2RGB))

    return {
        "identity": lambda im: im,
        "mirror": ImageOps.mirror,
        "crop_70": crop(0.7),
        "crop_50": crop(0.5),
        "mirror_crop_70": lambda im: ImageOps.mirror(crop(0.7)(im)),
        "rotate_10": rotate,
        "blur": lambda im: im.filter(ImageFilter.GaussianBlur(3)),
        "jpeg_q12": jpeg,
        "text_overlay": text,
        "pip_45": pip,
        "colour_grade": colour,
        "grayscale": lambda im: ImageOps.grayscale(im).convert("RGB"),
        "letterbox_vertical": letterbox,
        "screen_record": screen,
        "cartoon": cartoon,
        "pencil_sketch": pencil,
        "paint_filter": paint,
    }


def transform_suite(backend, index, meta, n_frames, seed, neg_frames):
    rows, vec2vid, bp, incident, lineage = meta
    rng = random.Random(seed)
    by_vid = defaultdict(list)
    for r in rows:
        if r["faiss_vector_id"] and int(r["faiss_vector_id"]) not in bp:
            p = settings.keyframes_dir / r["video_id"] / Path(r["frame_path"]).name
            if p.exists():
                by_vid[r["video_id"]].append(p)
    vids = sorted(by_vid)
    picks = []
    while len(picks) < n_frames and vids:
        v = rng.choice(vids)
        p = rng.choice(by_vid[v])
        with Image.open(p) as im:
            a = np.asarray(im.convert("L"))
        if a.std() < 25:  # skip near-blank frames
            continue
        picks.append((v, p))
    distractors = [_pil(f) for f in neg_frames[:40]] or [Image.new("RGB", (640, 360), (90, 90, 90))]
    T = make_transforms(rng, distractors)

    # strict threshold: best archive score over frames of the negative clips (nothing should match)
    neg_fs = frame_scores(backend, index, vec2vid, bp, neg_frames)
    neg_best = [max((sc[0] for sc in d.values()), default=-1) for d in neg_fs]
    thr = float(np.percentile(neg_best, 99)) if neg_best else 1.0

    out = {}
    for name, fn in T.items():
        imgs = [fn(_pil(p)) for _, p in picks]
        fs = frame_scores(backend, index, vec2vid, bp, imgs)
        top1, caught = 0, 0
        for (truth, _), d in zip(picks, fs):
            if not d:
                continue
            best = max(d, key=lambda v: d[v][0])
            top1 += best == truth
            caught += best == truth and d[truth][0] > thr
        out[name] = {"top1": top1 / len(picks), "top1_above_neg_p99": caught / len(picks)}
    out["_threshold_neg_frame_p99"] = thr
    out["_n_frames"] = len(picks)
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", nargs="+", default=["clip", "dinov2_b"])
    ap.add_argument("--frames", type=int, default=400, help="archive frames for the transform suite")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=str(ROOT / "reports" / "copy_bench"))
    ap.add_argument("--skip-transforms", action="store_true")
    ap.add_argument("--regions", action="store_true", help="also search frame sub-regions (PiP)")
    ap.add_argument("--scoring", default="top3", choices=["top3", "tn"])
    ap.add_argument("--skip-clips", action="store_true", help="only run the synthetic-edit suite")
    args = ap.parse_args()
    global REGIONS, SCORING
    REGIONS = args.regions
    SCORING = args.scoring
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = load_archive()
    neg_frames = []
    for p in sorted((EVAL / "videos").glob("neg_*.mp4")):
        neg_frames += sample_clip(p, every_s=2.0, max_frames=12)

    summary = {}
    for name in args.backends:
        t0 = time.time()
        backend = ClipBackend() if name == "clip" else CopyBackend(name)
        index = backend.index()
        print(f"\n=== {name}: index {index.ntotal} x {index.d}", flush=True)
        prev_json = out_dir / f"{name}.json"
        if args.skip_clips and prev_json.exists():
            res = {"clips": json.loads(prev_json.read_text())["clips"]}
        elif args.skip_clips:
            res = {"clips": {}}
        else:
            res = {"clips": clip_suite(backend, index, meta, out_dir / f"cache_{name}.pkl")}
        prev = out_dir / f"{name}.json"
        if not args.skip_transforms:
            res["transforms"] = transform_suite(backend, index, meta, args.frames, args.seed, neg_frames)
        elif prev.exists() and "transforms" in json.loads(prev.read_text()):
            res["transforms"] = json.loads(prev.read_text())["transforms"]  # unchanged by clip-suite fixes
        res["minutes"] = round((time.time() - t0) / 60, 1)
        (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1))
        summary[name] = res
        c = res["clips"]
        for tag in (("raw", "norm") if c else ()):
            m = c[tag]
            print(f"  [{tag}] n={m['n_pos']} R@1={m['R@1']:.3f} R@5={m['R@5']:.3f} R@1lin={m['R@1_lineage']:.3f} "
                  f"TPR@0FP={m['TPR@0FP']:.3f} AUC={m['AUC']:.3f}", flush=True)
        if "transforms" in res:
            print("  transforms top1:", {k: round(v["top1"], 2) for k, v in res["transforms"].items() if not k.startswith("_")}, flush=True)

    # markdown table
    lines = ["# Copy-descriptor benchmark", "",
             f"Archive snapshot: `data/eval/keyframe_map.csv`; seed {args.seed}; boilerplate frames excluded.", "",
             "## Evaluation clips (video level)", "",
             "| Descriptor | Scores | R@1 | R@5 | R@1 incl. re-uploads | Caught with 0 false accusations | AUC |",
             "|---|---|---|---|---|---|---|"]
    with_clips = {n: r for n, r in summary.items() if r["clips"]}
    for name, res in with_clips.items():
        for tag in ("raw", "norm"):
            m = res["clips"][tag]
            lines.append(f"| {name} | {tag} | {m['R@1']:.3f} | {m['R@5']:.3f} | {m['R@1_lineage']:.3f} | {m['TPR@0FP']:.3f} | {m['AUC']:.3f} |")
    for tag in (("raw", "norm") if with_clips and len(with_clips) == len(summary) else ()):
        groups = sorted(next(iter(summary.values()))["clips"][tag]["groups"])
        lines += ["", f"## By split ({tag} scores): R@1 / caught with 0 false accusations", "",
                  "| Split | n | " + " | ".join(summary) + " |", "|---|---|" + "---|" * len(summary)]
        for g in groups:
            n = next(iter(summary.values()))["clips"][tag]["groups"][g]["n"]
            lines.append(f"| {g} | {n} | " + " | ".join(
                f"{r['clips'][tag]['groups'][g]['R@1']:.2f} / {r['clips'][tag]['groups'][g]['TPR@0FP']:.2f}" for r in summary.values()) + " |")
        edits = sorted(next(iter(summary.values()))["clips"][tag]["by_edit"])
        if edits:
            lines += ["", f"## Frozen set by edit ({tag} scores): R@1 / caught with 0 false accusations", "",
                      "| Edit | n | " + " | ".join(summary) + " |", "|---|---|" + "---|" * len(summary)]
            for e in edits:
                n = next(iter(summary.values()))["clips"][tag]["by_edit"][e]["n"]
                lines.append(f"| {e} | {n} | " + " | ".join(
                    f"{r['clips'][tag]['by_edit'][e]['R@1']:.2f} / {r['clips'][tag]['by_edit'][e]['TPR@0FP']:.2f}" for r in summary.values()) + " |")
    if any("transforms" in r for r in summary.values()):
        tnames = [k for k in next(r for r in summary.values() if "transforms" in r)["transforms"] if not k.startswith("_")]
        lines += ["", "## Synthetic edits (frame level): share of edited frames whose source video ranks first", "",
                  "| Edit | " + " | ".join(summary) + " |", "|---|" + "---|" * len(summary)]
        for t in tnames:
            lines.append(f"| {t} | " + " | ".join(
                f"{r['transforms'][t]['top1']:.2f} ({r['transforms'][t]['top1_above_neg_p99']:.2f})" if "transforms" in r else "-"
                for r in summary.values()) + " |")
        lines += ["", "In brackets: also scoring above the 99th percentile of negative-clip frames (a strict threshold)."]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
