# Acquisition pilot · 10–11 December 2026
The purposive sample contains 71 distinct supported post URLs. It combines fact-check-linked items, reference posts and a limited set of pre-existing archive records. Facebook and YouTube reached the requested 30. The frozen source manifest yielded fewer TikTok links. A post can remain available even when a preview fails.

- **Facebook** — 30/30 provider responses supplied an embed (100.0%); 0 supplied a nonempty title. Median request time was 0.56 seconds. Response categories: {'preview_only': 30}.
- **TikTok** — 11/11 provider responses supplied an embed (100.0%); 0 supplied a nonempty title. Median request time was 0.35 seconds. Response categories: {'preview_only': 11}.
- **YouTube** — 27/30 provider responses supplied an embed (90.0%); 27 supplied a nonempty title. Median request time was 0.37 seconds. Response categories: {'preview_only': 27, 'provider_not_found': 2, 'authentication_required': 1}.

Every preview attempt produced zero playable files and zero original timestamps. A title is not a verified verbatim caption. The preserved data do not measure exact-caption accuracy or confirmed deletion. No user credentials or signed media URLs were used.

Offline dispatch using yt-dlp 2026.10.26 selected a dedicated extractor on 54/71 URLs. Facebook share links account for the unmatched forms in this sample. This test performed no platform downloads. A separate live simulation on the Guwahati Times publisher MP4 returned `generic mp4`. Run `.venv/bin/yt-dlp --ignore-config --simulate --no-playlist --socket-timeout 10 --retries 0 --print '%(extractor)s %(ext)s' https://nepalfactcheck.org/wp-content/uploads/2026/05/The-Guwahati-Times.mp4` to repeat it.

Publisher discovery selected 35 article URLs. 33 article pages were read, 20 listed MP4s and 29 distinct MP4 links were identified. After reading the surrounding text, 18 publisher captures were explicitly assigned a role in this dataset. Four had already been recovered in the earlier disaster pilot. Of the 25 subsequent transfer attempts, 14 completed a full video-stream decode and 11 failed. Attempts include retries. See publisher_transfers.csv for elapsed time and transport error; the pre-existing four have no comparable attempt history.

Production selection: use a documented publisher recording or an authorized private import for pixels, the official preview for an unseen link, and an attributed review when evidence for the exact post exists. The Guwahati reference timed out on one route but decoded after an HTTPS request through the publisher’s other public CDN address. Do not classify transport timeouts as deleted posts. First-party hydration success in this curated subset does not estimate platform-wide download success.

Reproduction commands, public preview replay and institution-specific access details are in the [dataset card](../release/README.md) and [acquisition methods](../DATA_ACQUISITION_METHODS.md). The raw route results preserve URL, time, client version, response status and each measured field.

Within the same frozen URL sample, 11 links mapped to a separately decoded publisher recording, and 2 to a decoded legacy archive asset. See acquisition_overlap.csv for the per-link join.
