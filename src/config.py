"""Central configuration, loaded from environment variables / .env.

See .env.example for the full list of supported settings.
"""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Database ---
    database_url: str = "postgresql+psycopg2://evidence_user:evidence_pass@localhost:5432/evidence_db"

    # --- YouTube Data API (event/channel discovery, src/ingestion) ---
    youtube_data_api_key: str = ""

    # --- Social acquisition (src/ingestion/downloader.py) ---
    # Optional Netscape cookies.txt exported from a browser logged in to
    # Facebook/TikTok; some public posts are only served to logged-in sessions.
    # Operator-supplied server-side only - never accepted from API requests.
    social_cookies_file: str = ""

    # --- Storage paths ---
    data_dir: Path = DATA_DIR
    raw_videos_dir: Path = DATA_DIR / "raw_videos"
    audio_dir: Path = DATA_DIR / "audio"
    keyframes_dir: Path = DATA_DIR / "keyframes"
    ocr_frames_dir: Path = DATA_DIR / "ocr_frames"
    transcripts_dir: Path = DATA_DIR / "transcripts"
    ocr_dir: Path = DATA_DIR / "ocr"
    embeddings_dir: Path = DATA_DIR / "embeddings"
    faiss_index_dir: Path = DATA_DIR / "faiss_index"
    query_uploads_dir: Path = DATA_DIR / "query_uploads"
    models_dir: Path = DATA_DIR / "models"

    # --- Collection window (Sec 1.3 Scope) ---
    collection_window_years: int = 3

    # --- Preprocessing ---
    ffmpeg_target_fps: int = 25
    keyframes_per_scene: int = 1
    fallback_interval_seconds: float = 4.0  # Sec 5.5 fallback interval-based keyframing

    # --- Models ---
    whisper_model_name: str = "small"          # tiny|base|small|medium|large-v3
    open_clip_model_name: str = "ViT-B-32"
    open_clip_pretrained: str = "laion2b_s34b_b79k"
    ocr_engine: str = "easyocr"
    ocr_languages: list[str] = ["en", "ne"]

    # --- Retrieval / reranking (Eq. 5.3 default weights, tuned via reranking_weight_sets table) ---
    faiss_top_k: int = 50
    phash_hamming_threshold: int = 10
    # Cosine similarity at/below which a frame match counts as 0 visual evidence.
    # Tune with scripts/evaluate.py (unrelated CLIP frames typically sit ~0.5-0.7).
    visual_similarity_floor: float = 0.65

    # --- Decision thresholds (Sec 5.12) ---
    min_final_score_for_match: float = 0.55
    min_source_reliability_for_decision: float = 0.4
    # Ignore repository frames judged to be logos/end cards (see src/retrieval/boilerplate.py)
    suppress_boilerplate_frames: bool = True
    # SIFT + RANSAC same-footage check on the top candidates (survives crop/border/mirror/regrade).
    geometric_verification: bool = True
    geometric_top_k: int = 3
    geometric_matcher: str = "sift"          # "sift" | "disk_lightglue" (kornia); see scripts/bench_geometric.py
    geometric_overlay_masks: bool = False    # mask static logos/tickers before matching (roadmap step 4)
    # Copy-detection descriptor for "same footage?" (src/features/copy_descriptor.py).
    # Default: sscd -- best on our benchmark (reports/copy_bench), but its weights are CC BY-NC
    # (non-commercial research use only). For any commercial/public deployment switch to
    # dinov2_b (Apache-2.0, weaker) or a self-trained descriptor (roadmap step 8).
    copy_descriptor: str = "sscd"
    copy_search_enabled: bool = True     # silently off when copy_index_<backend>.faiss is absent
    # Sub-region search for picture-in-picture / vertical reposts (reports/copy_bench_regions):
    # "off" | "fallback" (only when the whole-frame search finds nothing above threshold) | "always".
    # A match found only through a region counts as identity evidence only if SIFT confirms it
    # (region crops alone produced ~1% false matches on the frozen test split).
    copy_search_regions: str = "fallback"
    copy_candidates: int = 10            # top copy-search videos added to the candidate list
    # Normalised copy score that counts as same-footage evidence, per backend. Calibrated on the
    # frozen DEV split by scripts/calibrate_copy_threshold.py (no dev impostor/negative reaches
    # it). Whole-frame search; re-calibrate if copy_search_regions is turned on.
    # Keys are "<backend>:<scoring>". Whole-frame scoring is the Temporal Network alignment
    # ("tn", roadmap step 3) when calibrated for the backend, else the mean of the 3 best frames.
    copy_identity_thresholds: dict[str, float] = {"sscd:tn": 0.256, "sscd:top3": 0.374, "dinov2_b:top3": 0.247}
    copy_region_thresholds: dict[str, float] = {"sscd": 0.393}  # scores that include region crops
    # Structure channel (roadmap step 7): SSCD on edge maps (copy_index_sscd_edges.faiss). On the
    # frozen set it ranks the true source of cartoon/paint-restyled clips first ~78% of the time but
    # cannot PROVE it (impostors reach 0.41; SIFT fails on restyled frames 0/12). So it is a HINT
    # for human review only: it adds a warning when no proof was found and NEVER changes the label.
    # The hint fires only when TWO channels name the same archived video: the edge-map channel
    # (score >= threshold, calibrated on DEV negatives: max 0.126 + 0.01) and the restyle-trained
    # adapter (copy_hint_agree_backend, roadmap step 8). Frozen TEST: right on 15/40 restyled clips,
    # never names a wrong video, fires on 0/7 test negatives (edge channel alone: 2/7).
    copy_structure_backend: str = "sscd_edges"
    copy_structure_hint_threshold: float | None = 0.136
    copy_hint_agree_backend: str | None = "sscd_adapt"
    # Restyle PROOF (roadmap steps 4+7): when the two-channel hint names a video, try to prove it with
    # DISK+LightGlue keypoints (survives cartoon/paint restyles where SIFT fails), requiring two
    # time-consistent frame pairs with motion on BOTH sides (a fixed camera cannot pass).
    restyle_proof_enabled: bool = True
    # Audio fingerprints (roadmap step 6): confirmation only. A candidate whose soundtrack shares
    # >= audio_match_threshold time-aligned landmark hashes with the query (negatives: max 22;
    # true re-uploads: median ~320) counts as same footage IF its visual copy score is at least
    # audio_confirm_visual_fraction x the copy threshold. Audio never vetoes a match.
    audio_search_enabled: bool = True
    audio_match_threshold: int = 40
    audio_confirm_visual_fraction: float = 0.75

    @property
    def copy_whole_frame_scoring(self) -> str:
        return "tn" if f"{self.copy_descriptor}:tn" in self.copy_identity_thresholds else "top3"

    @property
    def copy_identity_threshold(self) -> float:
        key = f"{self.copy_descriptor}:{self.copy_whole_frame_scoring}"
        return self.copy_identity_thresholds.get(key, 1.0)  # uncalibrated: never fires

    @property
    def copy_region_threshold(self) -> float:
        return self.copy_region_thresholds.get(self.copy_descriptor, 1.0)

    # --- API ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # --- Device ---
    torch_device: str = "auto"  # 'auto' resolves to mps/cuda/cpu at runtime

    # --- Remote storage (Google Drive via rclone) ---
    # Bulky media (raw video, normalised copy, audio, keyframes) is archived here and
    # deleted locally after each video finishes processing; Postgres + the FAISS index
    # always stay local. See src/storage/remote.py and README "Remote storage" section.
    use_remote_storage: bool = True
    rclone_remote: str = "gdrive"
    rclone_remote_root: str = "EvidenceProject"


settings = Settings()

for _dir in (
    settings.raw_videos_dir,
    settings.audio_dir,
    settings.keyframes_dir,
    settings.ocr_frames_dir,
    settings.transcripts_dir,
    settings.ocr_dir,
    settings.embeddings_dir,
    settings.faiss_index_dir,
    settings.query_uploads_dir,
    settings.models_dir,
):
    _dir.mkdir(parents=True, exist_ok=True)
