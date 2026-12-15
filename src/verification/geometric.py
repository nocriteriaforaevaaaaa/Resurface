"""Geometric verification: are two frames the *same physical footage*?

CLIP/DINO scores say two frames look alike. They do not say the pixels were copied. A crop, border,
rescale, mirror or colour grade defeats perceptual hashes, so a re-edited copy of an archived clip
could not be flagged. Here we match SIFT keypoints between a query frame and a candidate frame and
fit a similarity/affine transform with RANSAC. Two shots of the same river from similar angles will
not share dozens of keypoints that all obey ONE rigid transform; a re-cut copy will.

Mirroring is tested by flipping the query frame horizontally and matching again.

The candidate frames are cut on demand from the stored normalised video (the archived keyframe JPGs
are not needed), so the verdict does not depend on what happens to be on this machine's disk.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np
from loguru import logger

from src.config import settings
from src.storage.remote import ensure_local

MAX_SIDE = 640            # downscale before feature extraction (speed; scale-invariant anyway)
RATIO = 0.75              # Lowe ratio test
MIN_GOOD_MATCHES = 12
MIN_INLIERS = 22          # RANSAC inliers needed to call a frame pair "same footage"
MIN_INLIER_RATIO = 0.40
MAX_PAIRS = 8             # (query frame, candidate frame) pairs tried per candidate
# A single passing pair is NOT enough on its own: a different camera filming the same static landmark
# (a cliff face, a bridge) also gives dozens of rigid-transform inliers on the background
# (observed: a phone video and a TV clip of the same Gorkha cliff, 47 inliers). Copied footage
# additionally keeps its timing: query frames dt apart land on candidate frames ~dt apart.
STRONG_SINGLE_INLIERS = 90      # one pair this strong is accepted alone
STRONG_SINGLE_RATIO = 0.55
TIME_TOLERANCE_S = 4.0          # keyframes are sparse (~every few s), so timing agreement is approximate
MIN_QUERY_GAP_S = 1.0

_sift = None

# Roadmap step 4. Matcher: "sift" (default; rotation-robust) or "disk_lightglue" (learned, kornia).
# Overlay masks: tickers, channel logos and burned-in captions are STATIC across a clip while the
# footage moves; their keypoints either fail to match (diluting true matches) or match the same
# logo across unrelated videos. Pixels that are textured but do not change over time are masked.
MASK_MIN_FRAMES = 4
MASK_STD = 7.0                 # per-pixel temporal std (grey levels) below which a pixel is static
MASK_MAX_FRACTION = 0.35       # more static than this => static camera, not an overlay: don't mask


def _get_sift():
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create(nfeatures=1500)
    return _sift


@dataclass
class GeoResult:
    verified: bool = False
    inliers: int = 0
    inlier_ratio: float = 0.0
    mirrored: bool = False
    pairs_tried: int = 0
    pairs_passed: int = 0
    rule: str = ""                  # "strong_single" | "time_consistent_pairs" | ""
    scale: float | None = None      # similarity scale query->candidate (shows crops/zoom)
    note: str = ""
    best_pair: dict = field(default_factory=dict)
    passed_pairs: list[dict] = field(default_factory=list)  # all geometrically passing (query_frame, candidate_ts)

    def to_dict(self) -> dict:
        return asdict(self)


def _prep(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)


def _strip_borders(gray: np.ndarray) -> np.ndarray:
    """Remove near-constant outer rows/columns (letterbox / pillarbox)."""
    rows = np.where(gray.std(axis=1) > 6)[0]
    cols = np.where(gray.std(axis=0) > 6)[0]
    if len(rows) < 20 or len(cols) < 20:
        return gray
    return gray[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def _border_box(gray: np.ndarray) -> tuple[int, int, int, int]:
    rows = np.where(gray.std(axis=1) > 6)[0]
    cols = np.where(gray.std(axis=0) > 6)[0]
    if len(rows) < 20 or len(cols) < 20:
        return 0, gray.shape[0], 0, gray.shape[1]
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


def static_overlay_mask(frames: list[np.ndarray]) -> np.ndarray | None:
    """uint8 mask at _prep() resolution: 255 = usable, 0 = static overlay (logo/ticker/caption)."""
    frames = [f for f in frames if f is not None]
    if len(frames) < MASK_MIN_FRAMES:
        return None
    g0 = _prep(frames[0])
    h, w = g0.shape
    stack = np.stack([cv2.resize(_prep(f), (w, h)) for f in frames]).astype(np.float32)
    std = stack.std(axis=0)
    edges = cv2.dilate(cv2.Canny(g0, 60, 160), np.ones((5, 5), np.uint8)) > 0
    static = (std < MASK_STD) & edges
    static = cv2.dilate(static.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if static.mean() > MASK_MAX_FRACTION:
        return None
    return np.where(static, 0, 255).astype(np.uint8)


def _features(img: np.ndarray, mask: np.ndarray | None = None):
    g = _prep(img)
    r0, r1, c0, c1 = _border_box(g)
    g = g[r0:r1, c0:c1]
    m = None
    if mask is not None:
        if mask.shape != _prep(img).shape:
            mask = cv2.resize(mask, (_prep(img).shape[1], _prep(img).shape[0]), interpolation=cv2.INTER_NEAREST)
        m = mask[r0:r1, c0:c1]
    kp, des = _get_sift().detectAndCompute(g, m)
    return kp, des


_bf = cv2.BFMatcher(cv2.NORM_L2)


def _match(kq, dq, kc, dc) -> tuple[int, float, float | None]:
    """(inliers, inlier_ratio, scale) of the best RANSAC similarity fit; zeros if none."""
    if dq is None or dc is None or len(kq) < MIN_GOOD_MATCHES or len(kc) < MIN_GOOD_MATCHES:
        return 0, 0.0, None
    good = []
    for pair in _bf.knnMatch(dq, dc, k=2):
        if len(pair) == 2 and pair[0].distance < RATIO * pair[1].distance:
            good.append(pair[0])
    if len(good) < MIN_GOOD_MATCHES:
        return 0, 0.0, None
    src = np.float32([kq[m.queryIdx].pt for m in good])
    dst = np.float32([kc[m.trainIdx].pt for m in good])
    # Similarity transform (rotation + uniform scale + shift) is what crop/rescale/border produce.
    M, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None or mask is None:
        return 0, 0.0, None
    inl = int(mask.sum())
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    if not (0.3 <= scale <= 3.5):  # absurd zoom = coincidental matches
        return 0, 0.0, None
    return inl, inl / len(good), scale


def _fit(src: np.ndarray, dst: np.ndarray, n_good: int) -> tuple[int, float, float | None]:
    if n_good < MIN_GOOD_MATCHES:
        return 0, 0.0, None
    M, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None or mask is None:
        return 0, 0.0, None
    inl = int(mask.sum())
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    if not (0.3 <= scale <= 3.5):
        return 0, 0.0, None
    return inl, inl / n_good, scale


_lg = None


def _lightglue():
    global _lg
    if _lg is None:
        import kornia.feature as KF
        import torch

        from src.features.openclip_embed import resolve_device

        dev = resolve_device(settings.torch_device)
        dev = "cpu" if dev == "mps" else dev  # DISK/LightGlue ops are not all MPS-ready
        _lg = (KF.DISK.from_pretrained("depth").to(dev).eval(), KF.LightGlueMatcher("disk").to(dev).eval(), dev, torch)
    return _lg


def _match_lightglue(q: np.ndarray, c: np.ndarray, qmask, cmask) -> tuple[int, float, float | None]:
    disk, lg, dev, torch = _lightglue()
    import kornia.feature as KF

    def feats(img, mask):
        g = _prep(img)
        r0, r1, c0, c1 = _border_box(g)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (g.shape[1], g.shape[0]))[r0:r1, c0:c1]
        t = torch.from_numpy(rgb).permute(2, 0, 1).float()[None].to(dev) / 255.0
        H, W = t.shape[-2:]
        t = torch.nn.functional.pad(t, (0, (16 - W % 16) % 16, 0, (16 - H % 16) % 16))
        with torch.no_grad():
            f = disk(t, n=1024, pad_if_not_divisible=False)[0]
        kp, desc = f.keypoints, f.descriptors
        inside = (kp[:, 0] < W - 0.5) & (kp[:, 1] < H - 0.5)   # drop keypoints in the /16 padding
        kp, desc = kp[inside], desc[inside]
        if mask is not None:
            m = cv2.resize(mask, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)[r0:r1, c0:c1]
            xy = kp.cpu().numpy().astype(int)
            keep = (xy[:, 0] < m.shape[1]) & (xy[:, 1] < m.shape[0])
            keep[keep] = m[xy[keep, 1], xy[keep, 0]] > 0
            kp, desc = kp[torch.from_numpy(keep).to(kp.device)], desc[torch.from_numpy(keep).to(desc.device)]
        return kp, desc, (H, W)

    kq, dq, hq = feats(q, qmask)
    kc, dc, hc = feats(c, cmask)
    if len(kq) < MIN_GOOD_MATCHES or len(kc) < MIN_GOOD_MATCHES:
        return 0, 0.0, None
    lafq = KF.laf_from_center_scale_ori(kq[None], torch.ones(1, len(kq), 1, 1, device=kq.device))
    lafc = KF.laf_from_center_scale_ori(kc[None], torch.ones(1, len(kc), 1, 1, device=kc.device))
    with torch.no_grad():
        _d, idx = lg(dq, dc, lafq, lafc, hw1=torch.tensor(hq), hw2=torch.tensor(hc))
    if len(idx) == 0:
        return 0, 0.0, None
    idx = idx.cpu().numpy()
    src = kq.cpu().numpy()[idx[:, 0]].astype(np.float32)
    dst = kc.cpu().numpy()[idx[:, 1]].astype(np.float32)
    return _fit(src, dst, len(idx))


def compare_frames(query_img: np.ndarray, cand_img: np.ndarray, qmask: np.ndarray | None = None,
                   cmask: np.ndarray | None = None, matcher: str | None = None) -> tuple[int, float, bool, float | None]:
    """Best (inliers, ratio, mirrored, scale) over the straight and the mirrored query."""
    matcher = matcher or settings.geometric_matcher
    best = (0, 0.0, False, None)
    if matcher == "disk_lightglue":
        for mirrored in (False, True):
            q = cv2.flip(query_img, 1) if mirrored else query_img
            m = cv2.flip(qmask, 1) if (mirrored and qmask is not None) else qmask
            inl, ratio, scale = _match_lightglue(q, cand_img, m, cmask)
            if inl > best[0]:
                best = (inl, ratio, mirrored, scale)
        return best
    kc, dc = _features(cand_img, cmask)
    for mirrored in (False, True):
        q = cv2.flip(query_img, 1) if mirrored else query_img
        m = cv2.flip(qmask, 1) if (mirrored and qmask is not None) else qmask
        kq, dq = _features(q, m)
        inl, ratio, scale = _match(kq, dq, kc, dc)
        if inl > best[0]:
            best = (inl, ratio, mirrored, scale)
    return best


def reference_video_path(video_id: str, raw_file_path: str | None, *, local_only: bool = False) -> Path | None:
    """Local path of the candidate's normalised video (fetched from Drive if archived)."""
    options = [settings.raw_videos_dir / f"{video_id}_norm.mp4"]
    if raw_file_path:
        options.append(Path(raw_file_path))
        options.append(settings.raw_videos_dir / PureWindowsPath(raw_file_path).name)
    for p in options:
        if p.is_file():
            return p
    if local_only:
        return None
    for p in dict.fromkeys(options):
        if not p.resolve().is_relative_to(settings.data_dir.resolve()):
            continue  # A stored path can refer to another installation.
        try:
            p = ensure_local(p)
        except Exception as exc:  # Drive slow/unreachable: try the next option
            logger.warning(f"geometric: cannot fetch {p.name}: {str(exc)[:100]}")
            continue
        if p.is_file():
            return p
    return None


def _frame_at(cap: cv2.VideoCapture, ts: float):
    cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
    ok, frame = cap.read()
    return frame if ok else None


STATIC_DIFF = 6.0   # mean abs grey difference (64x36 thumbnails) below which two frames show no change


def _thumb(img: np.ndarray) -> np.ndarray:
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def _time_consistent(passed: list[tuple], query_frames: list | None = None, require_motion: bool = False,
                     cand_thumbs: dict | None = None) -> bool:
    """Two passing pairs (query_ts, cand_ts, mirrored, query_idx) whose time gaps agree, same mirroring.

    ``require_motion``: the two query frames must actually differ. A FIXED camera (parliament feed,
    studio, CCTV) gives frames that line up "in time" at any moment, so timing agreement there is no
    evidence of copying (observed: DISK+LightGlue verified a parliament clip against a different
    broadcast of the same room)."""
    for i in range(len(passed)):
        for j in range(i + 1, len(passed)):
            (q1, c1, m1, i1), (q2, c2, m2, i2) = passed[i], passed[j]
            dq, dc = q2 - q1, c2 - c1
            if m1 == m2 and abs(dq) >= MIN_QUERY_GAP_S and abs(dc - dq) <= TIME_TOLERANCE_S:
                if require_motion and query_frames is not None:
                    if float(np.abs(_thumb(query_frames[i1]) - _thumb(query_frames[i2])).mean()) < STATIC_DIFF:
                        continue
                    # the ARCHIVE frames must change too: with a moving inset over a fixed-camera
                    # background the query moves while the matched (static) region does not
                    if cand_thumbs is not None and c1 in cand_thumbs and c2 in cand_thumbs:
                        if float(np.abs(cand_thumbs[c1] - cand_thumbs[c2]).mean()) < STATIC_DIFF:
                            continue
                return True
    return False


def verify_candidate(
    query_frames: list[np.ndarray],
    pair_indices: list[tuple[int, float]],
    video_id: str,
    raw_file_path: str | None,
    query_times: list[float] | None = None,
    *,
    matcher: str | None = None,
    require_motion: bool = False,
    allow_strong_single: bool = True,
    local_only: bool = False,
) -> GeoResult:
    """``pair_indices``: (query_frame_index, candidate_timestamp_seconds), best pairs first
    (chosen by embedding similarity upstream). ``query_times[i]`` is the timestamp of query frame i.

    Verified when one pair is very strong, or when two passing pairs agree in timing (copied footage
    keeps its timing; a different camera at the same landmark does not)."""
    res = GeoResult()
    path = reference_video_path(video_id, raw_file_path, local_only=local_only)
    if path is None:
        res.note = "candidate video unavailable"
        return res
    passed: list[tuple] = []
    cand_thumbs: dict = {}
    cap = cv2.VideoCapture(str(path))
    qmask = cmask = None
    if settings.geometric_overlay_masks:
        qmask = static_overlay_mask(query_frames[:: max(1, len(query_frames) // 8)])
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        dur = n / fps if fps else 0
        if dur > 4:
            cmask = static_overlay_mask([_frame_at(cap, t) for t in np.linspace(1, dur - 1, 8)])
    try:
        for qi, ts in pair_indices[:MAX_PAIRS]:
            cand = _frame_at(cap, ts)
            if cand is None:
                continue
            cand_thumbs[ts] = _thumb(cand)
            inl, ratio, mirrored, scale = compare_frames(query_frames[qi], cand, qmask, cmask, matcher=matcher)
            res.pairs_tried += 1
            if inl > res.inliers:
                res.inliers, res.inlier_ratio, res.mirrored, res.scale = inl, ratio, mirrored, scale
                res.best_pair = {"query_frame": qi, "candidate_ts": round(ts, 2)}
            if allow_strong_single and inl >= STRONG_SINGLE_INLIERS and ratio >= STRONG_SINGLE_RATIO:
                res.verified, res.rule = True, "strong_single"
            if inl >= MIN_INLIERS and ratio >= MIN_INLIER_RATIO:
                qt = query_times[qi] if query_times and qi < len(query_times) else float(qi)
                passed.append((qt, ts, mirrored, qi))
                res.passed_pairs.append(
                    {"query_frame": qi, "query_ts": round(float(qt), 2),
                     "candidate_ts": round(float(ts), 2), "mirrored": bool(mirrored)}
                )
                if not res.verified and _time_consistent(passed, query_frames, require_motion, cand_thumbs):
                    res.verified, res.rule = True, "time_consistent_pairs"
            if res.verified:
                break
    finally:
        cap.release()
    res.pairs_passed = len(passed)
    res.note = (
        f"{res.inliers} geometrically consistent keypoints, {res.pairs_passed}/{res.pairs_tried} frame pairs"
        + (f" [{res.rule}]" if res.verified else "")
        + (" (query is mirrored)" if res.verified and res.mirrored else "")
    )
    return res
