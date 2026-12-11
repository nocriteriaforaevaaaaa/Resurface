PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS events (
 id TEXT PRIMARY KEY, disaster_type TEXT NOT NULL, place TEXT, start_date TEXT, end_date TEXT,
 verification_url TEXT, country TEXT, province TEXT, district TEXT, municipality TEXT
);
CREATE TABLE IF NOT EXISTS assets (
 id TEXT PRIMARY KEY, source_url TEXT NOT NULL UNIQUE, capture_url TEXT, local_path TEXT,
 sha256 TEXT, duration_seconds REAL, width INTEGER, height INTEGER, codec TEXT, file_bytes INTEGER,
 capture_method TEXT, captured_at TEXT, research_permission TEXT DEFAULT 'unknown',
 redistribution_permission TEXT DEFAULT 'unknown', license TEXT, media_status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS posts (
 id TEXT PRIMARY KEY, canonical_url TEXT UNIQUE NOT NULL, original_url TEXT NOT NULL,
 platform TEXT NOT NULL, original_post_date TEXT, timestamp_source TEXT, archived_url TEXT, asset_id TEXT REFERENCES assets,
 caption TEXT, language TEXT, metadata_json TEXT
);
CREATE TABLE IF NOT EXISTS investigations (
 url TEXT PRIMARY KEY, publisher TEXT, publication_date TEXT
);
CREATE TABLE IF NOT EXISTS claims (
 sample_id TEXT PRIMARY KEY, post_id TEXT NOT NULL REFERENCES posts, normalized_claim TEXT NOT NULL,
 claimed_event TEXT REFERENCES events, claimed_location TEXT, claimed_date TEXT, claimed_cause TEXT,
 family_id TEXT NOT NULL, split TEXT NOT NULL, pool TEXT NOT NULL, is_synthetic INTEGER NOT NULL DEFAULT 0,
 source_record TEXT, schema_version INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS reference_assets (
 id TEXT PRIMARY KEY REFERENCES assets, event_id TEXT REFERENCES events, location TEXT, publication_date TEXT,
 provenance_url TEXT NOT NULL, source_dataset TEXT NOT NULL, archive_status TEXT, verified_subset INTEGER
);
CREATE TABLE IF NOT EXISTS evidence (
 sample_id TEXT NOT NULL REFERENCES claims, investigation TEXT NOT NULL REFERENCES investigations,
 reference_id TEXT REFERENCES reference_assets, relation TEXT NOT NULL, query_span TEXT, reference_span TEXT,
 PRIMARY KEY(sample_id, investigation)
);
CREATE TABLE IF NOT EXISTS annotations (
 sample_id TEXT NOT NULL REFERENCES claims, origin TEXT NOT NULL, annotator_id TEXT NOT NULL,
 verdict TEXT NOT NULL, subtypes TEXT NOT NULL, rationale TEXT, adjudication_status TEXT,
 PRIMARY KEY(sample_id,origin,annotator_id)
);
CREATE TABLE IF NOT EXISTS acquisition_attempts (
 id TEXT PRIMARY KEY, url TEXT NOT NULL, route TEXT NOT NULL, attempted_at TEXT, result TEXT NOT NULL,
 duration_seconds REAL, error TEXT
);
CREATE TABLE IF NOT EXISTS machine_features (
 asset_id TEXT NOT NULL REFERENCES assets, extractor TEXT NOT NULL, version TEXT NOT NULL,
 value_json TEXT, extraction_status TEXT NOT NULL, PRIMARY KEY(asset_id,extractor,version)
);
CREATE TABLE IF NOT EXISTS human_reviews (
 sample_id TEXT NOT NULL REFERENCES claims, reviewer_code TEXT NOT NULL, round TEXT NOT NULL,
 claim_span TEXT, verdict TEXT NOT NULL, subtype TEXT, reference_url TEXT, evidence_note TEXT,
 query_start REAL, query_end REAL, reference_start REAL, reference_end REAL, created_at TEXT NOT NULL,
 PRIMARY KEY(sample_id,reviewer_code,round)
);
CREATE TABLE IF NOT EXISTS field_observations (
 entity_type TEXT NOT NULL, entity_id TEXT NOT NULL, field TEXT NOT NULL, value_json TEXT,
 state TEXT NOT NULL CHECK(state IN ('observed','unknown','not_applicable','extraction_failed')),
 origin TEXT NOT NULL, source_url TEXT, observed_at TEXT,
 PRIMARY KEY(entity_type,entity_id,field,origin)
);
CREATE TABLE IF NOT EXISTS footage_events (
 family_id TEXT PRIMARY KEY, event_id TEXT NOT NULL REFERENCES events
);
