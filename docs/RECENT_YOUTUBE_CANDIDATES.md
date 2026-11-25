# Recent Nepal disaster video collector

`scripts/collect_recent_nepal_disaster_videos.py` uses YouTube Data API v3 to
find public videos uploaded within the rolling three-year window. It searches
Nepal earthquake, flood, landslide, wildfire, avalanche, and severe-weather
coverage, then adds unique candidates to
`data/candidate_videos_recent.xlsx` → `recent_youtube_candidates`.

The collector reads `data/candidate_videos_merged.xlsx` only to exclude video
IDs already present. It does not write to that workbook. It also remembers IDs
already in the recent-candidates workbook, so rerunning it does not add the same
YouTube video twice. It uses the official API and does not download video files.

## Setup and run

1. In Google Cloud Console, select or create a project, enable **YouTube Data
   API v3**, and create an API key. Restrict the key to YouTube Data API v3.
   Google documents the setup in its [YouTube Data API getting started guide](https://developers.google.com/youtube/data/getting-started).
2. Add the key to the existing project `.env` file (never commit or share it):

   ```text
   YOUTUBE_DATA_API_KEY=your_key_here
   ```

3. From the project folder, run:

   ```powershell
   .venv\Scripts\python.exe scripts\collect_recent_nepal_disaster_videos.py
   ```

The first run creates the empty workbook if needed. Later runs add new results.
Search is limited to 50 results per query; the API supports `publishedAfter`
and a maximum of 50 results per page. See the [search API reference](https://developers.google.com/youtube/data/reference/rest/v3/search/list).

## Reviewer guidance

`verified_real`, `approved_for_dataset`, and `reviewer_notes` are left blank for
human review. `verified_status` and `approved_status` are formulas in each
candidate row and update when the corresponding reviewer flag is set to TRUE or
FALSE. Confirm that the clip actually depicts the named Nepal event, check the
date and location against reliable reporting, and reject compilations or
miscontextualized footage. API search relevance and metadata are discovery
signals only; they do not establish authenticity. Channel reliability, event
date, and impact scale are left blank rather than guessed.
