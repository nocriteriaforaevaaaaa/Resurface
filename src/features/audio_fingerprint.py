"""Landmark audio fingerprints (roadmap step 6: audio as backup evidence).

Same idea as Shazam / audfprint (Wang, 2003): pick prominent peaks in the spectrogram, pair each
anchor peak with a few later peaks, and hash (f_anchor, f_target, dt). A re-upload that keeps
the original sound shares many hashes with the archived video AT ONE CONSISTENT TIME OFFSET;
unrelated audio shares a few hashes at random offsets. The count of hashes in the best offset
bin is the match strength, and the offset says where in the archived video the clip comes from.

Survives: re-encoding, volume change, mild noise, crops/edits to the PICTURE (sound untouched),
a music bed or voice-over on top (fewer hashes, still aligned). Does NOT survive: speed or pitch
change, replaced audio. Hence audio only CONFIRMS a visual match; it never creates or vetoes one.

Pure numpy/scipy; audio is decoded with ffmpeg to 8 kHz mono.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import stft

SR = 8000
N_FFT = 512
HOP = 256                      # 32 ms frames
FRAME_S = HOP / SR
PEAK_NEIGHBOURHOOD = (15, 9)   # (freq bins, frames)
FAN_OUT = 6                    # targets per anchor
DT_MIN, DT_MAX = 1, 63         # frames between anchor and target
DF_MAX = 60                    # freq-bin distance anchor->target


def load_audio(path: Path, max_seconds: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR)]
    if max_seconds:
        cmd += ["-t", str(max_seconds)]
    cmd += ["-f", "s16le", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not r.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _peaks(y: np.ndarray) -> np.ndarray:
    """(n, 2) array of (frame, freq_bin) spectral peaks."""
    if len(y) < N_FFT * 4:
        return np.zeros((0, 2), dtype=np.int32)
    _, _, Z = stft(y, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=None)
    S = np.log1p(np.abs(Z) * 100.0)                 # (freq, time)
    S[:4] = 0                                       # drop DC / rumble
    local_max = maximum_filter(S, size=PEAK_NEIGHBOURHOOD) == S
    # adaptive floor: above the per-frame median and the global 60th percentile
    floor = np.maximum(np.median(S, axis=0, keepdims=True) + 0.5, np.percentile(S, 60))
    f, t = np.nonzero(local_max & (S > floor))
    # keep at most ~30 peaks per second (strongest first)
    order = np.argsort(-S[f, t])
    keep = order[: int(30 * S.shape[1] * FRAME_S) + 1]
    pk = np.stack([t[keep], f[keep]], axis=1)
    return pk[np.lexsort((pk[:, 1], pk[:, 0]))].astype(np.int32)


def fingerprint(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(hashes uint32, anchor frame uint32), one entry per landmark pair."""
    pk = _peaks(y)
    hs, ts = [], []
    n = len(pk)
    for i in range(n):
        t1, f1 = pk[i]
        c = 0
        j = i + 1
        while j < n and c < FAN_OUT:
            t2, f2 = pk[j]
            dt = t2 - t1
            if dt > DT_MAX:
                break
            if dt >= DT_MIN and abs(int(f2) - int(f1)) <= DF_MAX:
                hs.append((int(f1) << 15) | (int(f2) << 6) | int(dt))
                ts.append(int(t1))
                c += 1
            j += 1
    return np.asarray(hs, dtype=np.uint32), np.asarray(ts, dtype=np.uint32)


@dataclass
class AudioMatch:
    video_index: int
    aligned_hashes: int      # hashes agreeing on one time offset
    query_hashes: int
    offset_s: float          # archive time = query time + offset

    @property
    def ratio(self) -> float:
        return self.aligned_hashes / max(self.query_hashes, 1)


class AudioIndex:
    """Sorted flat arrays: fast lookup with searchsorted, stored as one .npz."""

    def __init__(self, hashes: np.ndarray, vids: np.ndarray, times: np.ndarray, video_ids: list[str]):
        order = np.argsort(hashes, kind="stable")
        self.hashes, self.vids, self.times = hashes[order], vids[order], times[order]
        self.video_ids = video_ids

    @classmethod
    def build(cls, items: list[tuple[str, np.ndarray, np.ndarray]]) -> "AudioIndex":
        ids = [vid for vid, _, _ in items]
        H = np.concatenate([h for _, h, _ in items]) if items else np.zeros(0, np.uint32)
        V = np.concatenate([np.full(len(h), k, np.uint16) for k, (_, h, _) in enumerate(items)]) if items else np.zeros(0, np.uint16)
        T = np.concatenate([t for _, _, t in items]) if items else np.zeros(0, np.uint32)
        return cls(H, V, T, ids)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, hashes=self.hashes, vids=self.vids, times=self.times,
                            video_ids=np.asarray(self.video_ids))

    @classmethod
    def load(cls, path: Path) -> "AudioIndex":
        z = np.load(path, allow_pickle=False)
        obj = cls.__new__(cls)
        obj.hashes, obj.vids, obj.times = z["hashes"], z["vids"], z["times"]
        obj.video_ids = [str(v) for v in z["video_ids"]]
        return obj

    def query(self, y: np.ndarray, top: int = 5) -> list[AudioMatch]:
        qh, qt = fingerprint(y)
        if len(qh) == 0 or len(self.hashes) == 0:
            return []
        lo = np.searchsorted(self.hashes, qh, side="left")
        hi = np.searchsorted(self.hashes, qh, side="right")
        cnt = hi - lo
        ok = (cnt > 0) & (cnt < 200)               # ignore ultra-common hashes (silence, tones)
        if not ok.any():
            return []
        idx = np.concatenate([np.arange(a, b) for a, b in zip(lo[ok], hi[ok])])
        qrep = np.repeat(qt[ok].astype(np.int64), cnt[ok])
        vids = self.vids[idx].astype(np.int64)
        offs = self.times[idx].astype(np.int64) - qrep
        # histogram over (video, offset) with +-1 frame tolerance (bin by 2 frames)
        key = vids * 10_000_000 + (offs // 2 + 5_000_000)
        uniq, counts = np.unique(key, return_counts=True)
        best: dict[int, tuple[int, int]] = {}
        for k, c in zip(uniq, counts):
            v = int(k // 10_000_000)
            if c > best.get(v, (0, 0))[0]:
                best[v] = (int(c), int(k % 10_000_000) - 5_000_000)
        res = [AudioMatch(v, c, len(qh), off * 2 * FRAME_S) for v, (c, off) in best.items()]
        res.sort(key=lambda m: -m.aligned_hashes)
        return res[:top]
