"""Bounded, CPU-only partial-copy baseline for the portable disaster benchmark."""

import os
import subprocess
import tempfile
from dataclasses import dataclass

import cv2
import numpy as np

from src.benchmark.catalog import PRIVATE, probe
from src.verification.geometric import MIN_INLIERS, MIN_INLIER_RATIO, RATIO, _fit

W, H = 400, 240
N_FRAMES = 12
VERSION = "sift-motion-v1"
cv2.setNumThreads(1)


@dataclass
class Features:
    times: np.ndarray
    frames: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray
    counts: np.ndarray
    hashes: np.ndarray


def features(path, cache_key=None):
    cache = PRIVATE / "features" / VERSION / (str(cache_key) + ".npz")
    if cache_key and cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            return Features(**dict(saved))
    duration, w, h, _ = probe(path)
    if not 0 < duration <= 3600 or w * h > 16_000_000:
        raise ValueError("Video duration or resolution exceeds the research limit")
    times = np.linspace(
        0, max(0, duration - 0.7), min(N_FRAMES, max(1, int(duration * 2)))
    )
    frames = []
    used = []
    for t in times:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-threads",
            "2",
            "-protocol_whitelist",
            "file,pipe",
            "-format_whitelist",
            "mov,matroska,webm",
            "-ss",
            f"{t:.3f}",
            "-i",
            str(path),
            "-an",
            "-sn",
            "-dn",
            "-frames:v",
            "1",
            "-vf",
            f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2",
            "-pix_fmt",
            "gray",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        data = subprocess.check_output(cmd, timeout=8, stderr=subprocess.DEVNULL)
        if len(data) == W * H:
            frames.append(np.frombuffer(data, dtype=np.uint8).reshape(H, W))
            used.append(t)
    if not frames:
        raise ValueError("No decodable video frames")
    # Exclude static browser chrome/logos from the local-feature comparison.
    stack = np.stack(frames)
    mask = (stack.std(axis=0) > 6).astype("uint8") * 255
    sift = cv2.SIFT_create(nfeatures=480)
    points = np.zeros((len(stack), 480, 2), np.float32)
    descriptors = np.zeros((len(stack), 480, 128), np.uint8)
    counts = []
    hashes = []
    for i, frame in enumerate(stack):
        k, d = sift.detectAndCompute(frame, mask)
        n = min(480, len(k))
        counts.append(n)
        if n:
            points[i, :n] = [v.pt for v in k[:n]]
            descriptors[i, :n] = d[:n].astype("uint8")
        block = cv2.dct(cv2.resize(frame, (32, 32)).astype("float32"))[:8, :8]
        hashes.append((block > np.median(block)).ravel())
    result = Features(
        np.array(used), stack, points, descriptors, np.array(counts), np.array(hashes)
    )
    if cache_key:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=cache.parent, suffix=".npz", delete=False
        ) as out:
            np.savez_compressed(out, **vars(result))
        os.replace(out.name, cache)
    return result


def rank(query, references):
    results = []
    for ref, feat in references:
        distances = np.count_nonzero(
            query.hashes[:, None] != feat.hashes[None, :], axis=2
        )
        matches = []
        # Build the nearest-neighbour tree once per reference frame.
        for j, n in enumerate(feat.counts):
            if n < 12:
                continue
            matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=3), dict(checks=32))
            matcher.add([feat.descriptors[j, :n].astype("float32")])
            matcher.train()
            for i, m in enumerate(query.counts):
                if m < 12:
                    continue
                nn = matcher.knnMatch(query.descriptors[i, :m].astype("float32"), k=2)
                good = [a for a, b in nn if a.distance < RATIO * b.distance]
                if len(good) < 12:
                    continue
                a = query.points[i, [g.queryIdx for g in good]]
                b = feat.points[j, [g.trainIdx for g in good]]
                count, ratio, _ = _fit(a, b, len(good))
                if count >= MIN_INLIERS and ratio >= MIN_INLIER_RATIO:
                    matches.append((i, j, count))
        pairs = []
        for i, j, n in matches:
            for k, l, m in matches:
                dq = query.times[k] - query.times[i]
                dr = feat.times[l] - feat.times[j]
                if dq >= 1 and dr >= 1 and abs(dq - dr) <= 4:
                    pairs.append((min(n, m), i, j, k, l))
        support = max(pairs, default=None)
        first = max(matches, key=lambda m: m[2], default=None)
        sample = (support[1], support[2]) if support else first[:2] if first else None
        result = dict(
            reference_id=ref["id"],
            url=ref["source_url"],
            location=ref["location"],
            published=ref["publication_date"],
            source_dataset=ref["source_dataset"],
            evidence_available_on=ref["evidence_available_on"],
            verified=bool(support),
            aligned_inliers=support[0] if support else 0,
            peak_inliers=first[2] if first else 0,
            phash_distance=int(distances.min()),
        )
        if support:
            _, i, j, k, l = support
            result.update(
                query_span=[
                    round(float(query.times[i]), 2),
                    round(float(query.times[k]), 2),
                ],
                reference_span=[
                    round(float(feat.times[j]), 2),
                    round(float(feat.times[l]), 2),
                ],
            )
        if sample:
            result["frame_indices"] = list(sample)
        results.append(result)
    return sorted(
        results,
        key=lambda r: (
            r["verified"],
            r["aligned_inliers"],
            r["peak_inliers"],
            -r["phash_distance"],
        ),
        reverse=True,
    )


def active_references(db, distractors=8):
    rows = db.execute("""SELECT a.id,a.source_url,a.local_path,a.sha256,r.location,r.publication_date,
                      r.source_dataset,CASE WHEN r.source_dataset='fact_check' THEN i.publication_date
                      ELSE r.publication_date END AS evidence_available_on FROM reference_assets r JOIN assets a ON r.id=a.id
                      LEFT JOIN investigations i ON i.url=r.provenance_url
                      WHERE a.local_path IS NOT NULL ORDER BY a.id""").fetchall()
    linked = [dict(r) for r in rows if r["source_dataset"] == "fact_check"]
    others = [dict(r) for r in rows if r["source_dataset"] == "existing_postgres"]
    return linked + others[:distractors]


def frame_uri(frame):
    import base64

    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
    return "data:image/jpeg;base64," + base64.b64encode(data).decode() if ok else None
