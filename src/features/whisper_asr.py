"""Audio transcription via Whisper (Section 5.7)."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

from src.config import settings
from src.storage.remote import ensure_local


def _is_hallucinated_segment(text: str) -> bool:
    """Return True when a Whisper segment is an obvious repetition/encoding hallucination."""
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.count("\ufffd") >= 2:
        return True
    words = stripped.lower().split()
    if len(words) >= 6:
        counts = Counter(words)
        most_common_freq = counts.most_common(1)[0][1]
        if len(counts) / len(words) < 0.28 or (most_common_freq / len(words)) >= 0.50:
            return True
    return False


class TranscriptSegment(TypedDict):
    start: float
    end: float
    text: str


class TranscriptResult(TypedDict):
    full_text: str
    segments: list[TranscriptSegment]
    language: str


@lru_cache(maxsize=1)
def _load_model():
    import whisper

    return whisper.load_model(settings.whisper_model_name)


def transcribe(audio_path: Path) -> TranscriptResult:
    audio_path = ensure_local(audio_path)
    model = _load_model()
    result = model.transcribe(
        str(audio_path),
        fp16=False,
        condition_on_previous_text=False,
        temperature=0.0,
        no_speech_threshold=0.45,
        logprob_threshold=-0.8,
        compression_ratio_threshold=2.2,
    )
    segments: list[TranscriptSegment] = [
        {"start": seg["start"], "end": seg["end"], "text": seg["text"].strip()}
        for seg in result.get("segments", [])
        if seg.get("no_speech_prob", 0.0) < 0.70
        and not _is_hallucinated_segment(seg.get("text", ""))
    ]
    full_text = " ".join(s["text"] for s in segments if s["text"]).strip()
    return {
        "full_text": full_text,
        "segments": segments,
        "language": result.get("language", "unknown"),
    }
