#!/usr/bin/env python
"""Draft incident groups + footage-lineage pairs for the approved repository (read-only).

Writes (never touches the DB, FAISS index or reviewer sheets):
  data/incident_groups_draft.csv   one row per approved video with a DRAFT incident_id
  data/footage_lineage_pairs.csv   video pairs that share footage (visual evidence), for the
                                   videos whose keyframe vectors are in the local FAISS index

Incident groups come from metadata only (matched_event + location + disaster_type + date),
so they are a starting point for human review, not ground truth.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

DATA = Path(__file__).resolve().parent.parent / "data"


def load_approved() -> pd.DataFrame:
    m = pd.read_excel(DATA / "candidate_videos_merged.xlsx")
    a = m[(m.approved_status == "true") & (m.verified_status == "true")].copy()
    a["pub"] = pd.to_datetime(a.published_at, errors="coerce", utc=True).dt.tz_localize(None)
    a["ev"] = pd.to_datetime(a.event_date, errors="coerce", utc=True).dt.tz_localize(None)
    a["when"] = a.ev.fillna(a.pub)  # best available date for the incident
    return a.reset_index(drop=True)


def clean(s) -> str:
    return re.sub(r"\(.*?\)|[^a-z0-9ऀ-ॿ ]+", " ", str(s).lower()) if pd.notna(s) else ""


def cluster_incidents(a: pd.DataFrame, thr: float = 0.85) -> pd.Series:
    text = (a.matched_event.map(clean) + " " + a.matched_event.map(clean) + " "
            + a.location.map(clean) + " " + a.disaster_type.fillna("").astype(str))
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit_transform(text).toarray()
    labels = AgglomerativeClustering(n_clusters=None, distance_threshold=thr, metric="cosine",
                                     linkage="average").fit_predict(X)
    # Same place/type in different years is a different incident: split on event year
    # (parsed event_date, else a 4-digit year in event_date / matched_event text, else publish year).
    def year(i: int) -> int:
        if pd.notna(a.loc[i, "ev"]):
            return int(a.loc[i, "ev"].year)
        for t in (a.loc[i, "event_date"], a.loc[i, "matched_event"]):
            m = re.search(r"(20[12]\d)", str(t))
            if m:
                return int(m.group(1))
        return int(a.loc[i, "pub"].year) if pd.notna(a.loc[i, "pub"]) else 0

    labels = pd.factorize(pd.Series([f"{labels[i]}_{year(i)}" for i in range(len(a))]))[0]
    # Split a text cluster into separate incidents only where *event_date* gaps exceed 45 days
    # (same place/type in different years = different incident). Publication dates are not used
    # to split: explainers and reposts are published weeks/months after the event.
    out, nxt = np.zeros(len(a), dtype=int), 0
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        dated = [i for i in idx if pd.notna(a.loc[i, "ev"])]
        sub: dict[int, int] = {}
        starts: list[tuple[pd.Timestamp, int]] = []
        last = None
        for i in sorted(dated, key=lambda i: a.loc[i, "ev"]):
            d = a.loc[i, "ev"]
            if last is None or (d - last).days > 45:
                nxt += 1
                starts.append((d, nxt))
            last = d
            sub[i] = nxt
        if not starts:
            nxt += 1
            starts.append((pd.Timestamp.max, nxt))
        for i in idx:
            if i not in sub:  # undated: join the sub-incident whose start is nearest before its publish date
                p = a.loc[i, "pub"]
                cand = [sid for st, sid in starts if pd.notna(p) and st <= p] or [starts[0][1]]
                sub[i] = cand[-1]
            out[i] = sub[i]
    return pd.Series(out, index=a.index)


_FAMILY = {"flood": "water_mass", "landslide": "water_mass", "fire": "fire", "earthquake": "quake"}


def merge_clusters(a: pd.DataFrame, incident: pd.Series, max_days: int = 45) -> tuple[pd.Series, pd.Series]:
    """Merge draft incidents that share a Nepal district, hazard family and event year and whose
    median dates are within ``max_days``. Returns (new_incident, was_merged)."""
    from src.verification.claim_extraction import extract_canonical_locations

    info = {}
    for c, idx in a.groupby(incident).groups.items():
        sub = a.loc[idx]
        locs: set[str] = set()
        for _, r in sub.iterrows():
            locs |= extract_canonical_locations(f"{r.location} {r.matched_event} {r.video_title}")
        dates = sub.when.dropna()
        info[c] = {"locs": locs, "fam": {_FAMILY.get(str(t), str(t)) for t in sub.disaster_type},
                   "date": dates.median() if len(dates) else pd.NaT, "year": dates.median().year if len(dates) else None}
    # Attach each small group (<=3 videos) to ONE best-matching group; large groups never chain together.
    size = incident.value_counts()
    target = {c: c for c in info}
    for c, A in info.items():
        if size[c] > 3 or not A["locs"] or pd.isna(A["date"]):
            continue
        best, best_key = None, None
        for d, B in info.items():
            if d == c or not (A["locs"] & B["locs"] and A["fam"] & B["fam"] and A["year"] == B["year"]
                              and pd.notna(B["date"]) and abs((A["date"] - B["date"]).days) <= max_days):
                continue
            key = (len(A["locs"] & B["locs"]), size[d], -abs((A["date"] - B["date"]).days))
            if best_key is None or key > best_key:
                best, best_key = d, key
        if best is not None:
            target[c] = best
    find = lambda x: target[x]  # noqa: E731  (single hop by construction)
    new = incident.map(find)
    merged = new != incident  # True only for videos whose small group was attached elsewhere
    return new, merged


def lineage_pairs(sim_thr: float = 0.93, min_frac: float = 0.25) -> pd.DataFrame:
    import faiss
    from sqlalchemy import select
    from src.db.models import Keyframe, Video
    from src.db.session import SessionLocal
    from src.indexing.faiss_index import INDEX_PATH, reconstruct_vectors

    index = faiss.read_index(str(INDEX_PATH))
    with SessionLocal() as db:
        rows = db.execute(select(Keyframe.faiss_vector_id, Keyframe.video_id, Video.source_url)
                          .join(Video, Video.video_id == Keyframe.video_id)
                          .where(Keyframe.faiss_vector_id.is_not(None))).all()
    vecs = reconstruct_vectors(index, [r[0] for r in rows])
    per: dict[str, list[np.ndarray]] = {}
    url: dict[str, str] = {}
    for vid_id, v_id, u in rows:
        if vid_id in vecs:
            per.setdefault(str(v_id), []).append(vecs[vid_id])
            url[str(v_id)] = u
    print(f"{len(rows)} keyframes in DB, {sum(len(v) for v in per.values())} reconstructable, "
          f"{len(per)} videos with vectors")
    ids = list(per)
    mats = {k: np.vstack(v) for k, v in per.items()}
    res = []
    for i, ka in enumerate(ids):
        for kb in ids[i + 1:]:
            s = mats[ka] @ mats[kb].T
            fa = float((s.max(axis=1) >= sim_thr).mean())
            fb = float((s.max(axis=0) >= sim_thr).mean())
            if max(fa, fb) >= min_frac:
                res.append({"url_a": url[ka], "url_b": url[kb], "frac_a_in_b": round(fa, 3),
                            "frac_b_in_a": round(fb, 3), "max_sim": round(float(s.max()), 4)})
    return pd.DataFrame(res).sort_values("max_sim", ascending=False) if res else pd.DataFrame(
        columns=["url_a", "url_b", "frac_a_in_b", "frac_b_in_a", "max_sim"])


def main() -> None:
    a = load_approved()
    base = cluster_incidents(a)
    a["incident_cluster"], a["auto_merged"] = merge_clusters(a, base)
    g = a.groupby("incident_cluster")
    a["incident_size"] = g.video_url.transform("size")
    a["incident_label"] = g.matched_event.transform(lambda s: s.value_counts().index[0])
    a["incident_id"] = a.incident_cluster.map(lambda c: f"INC{c:03d}")
    cols = ["incident_id", "incident_size", "incident_label", "video_url", "video_title", "channel_name",
            "disaster_type", "location", "event_date", "published_at", "matched_event", "auto_merged"]
    a.sort_values(["incident_size", "incident_id"], ascending=[False, True])[cols].to_csv(
        DATA / "incident_groups_draft.csv", index=False)
    sizes = g.size()
    print(f"{len(a)} approved videos -> {len(sizes)} draft incidents; singletons={int((sizes == 1).sum())}, "
          f"largest={int(sizes.max())}, >=3 videos={int((sizes >= 3).sum())}")
    pairs = lineage_pairs()
    pairs.to_csv(DATA / "footage_lineage_pairs.csv", index=False)
    print(f"{len(pairs)} video pairs share footage -> data/footage_lineage_pairs.csv")


if __name__ == "__main__":
    main()
