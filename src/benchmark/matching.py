"""Bounded, CPU-only partial-copy baseline for the portable disaster benchmark."""

import functools
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass

import cv2
import numpy as np

from src.benchmark.catalog import PRIVATE, probe
from src.ingestion.social import SHORT_VIDEO_SECONDS, YOUTUBE_MAX_SECONDS
from src.verification.geometric import MIN_INLIERS, MIN_INLIER_RATIO, RATIO, _fit

W, H = 400, 240
N_FRAMES = 12  # pilot fallback only (explicitly identified in reports)
DENSE_MAX_FRAMES = 120
DENSE_STEP_S = 2.0
VERSION = "sift-motion-v1"


def dense_sample_times(duration: float) -> list[float]:
    """Plan at most 120 timestamps for a single sequential decoding pass."""
    if duration <= 0:
        return [0.0]
    step = 1.0 if duration <= 30 else DENSE_STEP_S
    end = max(0.0, duration - 0.7)
    times = list(np.arange(0.0, end + 1e-9, step))
    if len(times) > DENSE_MAX_FRAMES:
        times = list(np.linspace(0.0, end, DENSE_MAX_FRAMES))
    return [float(t) for t in times] or [0.0]


def dense_frames(path, max_frames: int = DENSE_MAX_FRAMES):
    """Read timestamped colour frames, seeking between windows on long recordings."""
    duration, width, height, _codec = probe(path)
    budget = min(max_frames, DENSE_MAX_FRAMES)
    if budget <= 0 or min(width, height) <= 0:
        raise ValueError("No samples requested or invalid video size")
    if duration > SHORT_VIDEO_SECONDS:
        # Nearby frames let the verifier establish motion and alignment. Space
        # the windows across the recording without decoding the gaps.
        per_window = min(6, budget)
        window_count = budget // per_window
        last_start = duration - 0.7 - (per_window - 1) * DENSE_STEP_S
        frames, timestamps = [], []
        for start in np.linspace(0, last_start, window_count):
            batch, seconds = _decode_window(path, DENSE_STEP_S, per_window, float(start))
            frames.extend(batch)
            timestamps.extend(seconds)
        return frames, timestamps
    times = dense_sample_times(duration)[:budget]
    step = times[1] - times[0] if len(times) > 1 else 1.0
    return _decode_window(path, step, len(times))


@functools.lru_cache(maxsize=1)
def _passthrough_args():
    """Frame-timing flag for the installed FFmpeg.

    ``-fps_mode`` only exists from FFmpeg 5.1. Older builds, such as the 4.x one
    that Anaconda puts on PATH, reject it and know only ``-vsync``. Without this,
    dense decoding fails and link checks fall back to the 12 pilot frames.
    """
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-version"], capture_output=True,
                             text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return ("-fps_mode", "passthrough")
    found = re.search(r"ffmpeg version n?(\d+)\.(\d+)", out)
    if found and (int(found[1]), int(found[2])) < (5, 1):
        return ("-vsync", "passthrough")
    return ("-fps_mode", "passthrough")


def _decode_window(path, step, count, start=None):
    seek = [] if start is None else ["-ss", f"{start:.6f}"]
    origin = "setpts=PTS-STARTPTS," if start is None else ""
    filters = (
        f"{origin}select='isnan(prev_t)+gt(floor(t/{step}),floor(prev_t/{step}))',"
        "scale='min(iw,480)':'min(ih,480)':force_original_aspect_ratio=decrease,showinfo=checksum=0"
    )
    decoded = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-loglevel", "info",
         "-threads", "2", "-filter_threads", "1", "-protocol_whitelist", "file,pipe",
         "-format_whitelist", "mov,matroska,webm", *seek, "-i", str(path), "-map", "0:v:0",
         "-vf", filters, "-frames:v", str(count), *_passthrough_args(),
         "-pix_fmt", "bgr24", "-threads", "1", "-f", "rawvideo", "pipe:1"],
        capture_output=True, timeout=45, check=True,
    )
    samples = re.findall(
        rb"\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:(\S+)[^\n]*?\bs:(\d+)x(\d+)\s",
        decoded.stderr,
    )
    sizes = {(int(w), int(h)) for _, w, h in samples}
    if len(sizes) != 1:
        raise ValueError("Unable to establish a consistent decoded frame size")
    w, h = sizes.pop()
    timestamps = [float(t) + (start or 0.0) for t, _, _ in samples]
    frame_bytes = w * h * 3
    count, remainder = divmod(len(decoded.stdout), frame_bytes)
    if not count or remainder or len(timestamps) < count:
        raise ValueError("Unable to associate decoded frames with video timestamps")
    frames = np.frombuffer(decoded.stdout, dtype=np.uint8).reshape(count, h, w, 3)
    return list(frames), timestamps[:count]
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
    if not 0 < duration <= YOUTUBE_MAX_SECONDS or w * h > 16_000_000:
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


def coarse_subset(feat, limit: int = N_FRAMES):
    """Pilot-fallback view: at most ``limit`` evenly spaced frames of a dense set."""
    n = len(feat.frames)
    if n <= limit:
        return feat
    idx = np.linspace(0, n - 1, limit).round().astype(int)
    idx = np.unique(idx)
    return Features(
        feat.times[idx], feat.frames[idx], feat.points[idx],
        feat.descriptors[idx], feat.counts[idx], feat.hashes[idx],
    )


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
