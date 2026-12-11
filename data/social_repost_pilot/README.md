# Nepal social-video research pilot

The `media/` folder holds six complete MP4 files, one circulating post capture and one historical reference capture for each of three investigations. See `media_inventory.csv` for the case ID, role, local path, publisher URL, duration, byte count and SHA-256 checksum of each file. The six recordings total 193,498,117 bytes.

`pilot_cases.csv` lists five investigations. Each row links the social post, an earlier publication and the investigation that connects them. Three rows also have a pair of MP4 URLs on Nepal Fact Check's own website. These files are the publisher's screen recordings. Document any browser chrome, overlays, audio changes or cuts before using them as inputs. The English claim summary is a paraphrase for discovery. Transcribe the circulating caption before testing the claim verifier.

`discovery.csv` is a search index for finding more cases. Its 371 rows come from the 949-row public NepFakeV2 CSV retrieved on 10 December 2026. Of the 371 articles, 348 cite at least one Facebook video-shaped URL, 98 cite at least one TikTok video-shaped URL and 75 cite both. A linked video may be the circulating claim, an earlier source, or evidence for a different kind of fact-check. The review date is the fact-checker's publication date. Social posting dates must be recovered separately.

The selection uses the external evidence links from each row. It retains Facebook reel, video, watch and video-share paths, and TikTok account/video/ID paths. Profile-only links, short TikTok links, and cases visible only in article embeds can be missed. Tracking parameters were removed, while Facebook watch IDs were retained. The pilot is a purposive sample. It does not estimate prevalence on either platform.

Metadata attribution: [Nandan007, NepFakeV2](https://huggingface.co/datasets/Nandan007/NepFakeV2), CC BY 4.0 for the dataset structure, labels and metadata. Source CSV SHA-256: `aaab230be747610574c91cc6be51e64bc4513d80f22f52ab1e0f2d45ebea926c`. The investigations and published captures are credited at the individual case links. Track permission for research, public demos and redistribution for each recording individually. Local MP4s are excluded from Git.

## Find recordings in another investigation

Open a Nepal Fact Check article, save its HTML, then run this from the Resurface project root. The script reads the saved page and lists MP4s linked or embedded by the publisher. Read the text surrounding each video to decide its role. A screenshot or a thumbnail cannot stand in for a video.

```bash
python scripts/find_factcheck_recordings.py saved-article.html
```

For a publisher-hosted file you may process, the same command works in a terminal or a Colab shell. This example fetches the TikTok earthquake recording. It resumes an interrupted partial transfer. A complete transfer precedes the full decode check.

```bash
curl --fail --location --retry 3 --continue-at - \
  --output earthquake-query.mp4.part \
  'https://nepalfactcheck.org/wp-content/uploads/2026/11/Gopal-Video.mp4' &&
ffmpeg -nostdin -v error -xerror -i earthquake-query.mp4.part -enc_time_base:v 1:90000 -f null - &&
mv earthquake-query.mp4.part earthquake-query.mp4
```

## Admit a case to evaluation

1. Record the post ID, exact caption or on-screen claim, the original calendar and time zone when available, the publication time, the collection time, the earlier source and its date. Preserve unknowns.
2. Obtain both recordings and independently decode them. Have two reviewers identify matching time intervals and record separate findings for footage identity and claimed date, location or event. Exclude fact-checker narration and verdict graphics from model inputs; retain the original social captions.
3. Record the reference inclusion policy. The parliamentary speech is a Nepal-to-Nepal in-window example. The Rasuwa claim points to Indian reference footage. The TikTok building collapse points to a 2015 reference, outside the proposal's three-year archive. Test the last case as an abstention if the fixed index contains no eligible earlier copy. Report any expanded-archive experiment separately.
4. Put all reposts and edits of a recording in the same evaluation group. Include accurate historical captions, same-incident independent recordings and new footage. Freeze the archive as of each query, with only references that could have been known then. Keep the fact-check article available to the reviewers only.
5. Report all attempted links, recovered post-and-caption combinations, fully reviewable pairs, and distinct footage groups. For those cases report retrieval Recall@K, verdict counts and abstentions. Evaluate previously reviewed URL lookups separately from model performance on unseen posts.
