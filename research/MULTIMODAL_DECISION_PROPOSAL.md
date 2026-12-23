# How should Resurface combine keyframes, OCR and speech?

**Research proposal · 23 December 2026 · Nepal disaster videos**

Use **score-level late fusion** to find a reused recording, then verify the **specific claim about the matched scene**. Start with the existing visual verifier and explicit evidence rules. Compare it against L2-regularized logistic regression once independent recording pairs have labels. Keep majority voting as a baseline. The proposed model has no fitted weights or validated accuracy yet.

## The supervisor’s example

Assume a post dated 23 December 2026. The following are hypothetical measurements for one archive candidate.

- **Keyframe coverage of 80%** means that 16 of 20 sampled query times belong to geometrically verified, time-aligned matches. Four samples remain unmatched.
- **OCR similarity of 20/100** means low similarity between extracted on-screen texts. An added headline could change this score while the underlying scene stays identical.
- **Transcript similarity of 70/100** means similar recognized speech. A familiar news introduction can recur over unrelated footage. This score does not measure transcription accuracy or waveform identity.

With an illustrative cutoff of 50, two signals vote for reuse. At 75, only one does. Neither cutoff has been validated. The mean of 56.7 has no interpretation as a probability of misinformation. More fundamentally, **any deterministic classifier given only those three numbers must give the same answer to different captions on the same video.** One of those captions can be accurate and another misleading.

Suppose the matched scene was verifiably public in June 2021. Independent evidence also identifies the June 2021 Melamchi flood. Keep the video fixed and change only the caption.

1. **“आज मेलम्चीमा आएको बाढीको दृश्य हो।”** The writer identifies the scene as today’s flood. The dated copy predates the claim. Flag **potentially misleading — old footage presented as new**. A separate flood today remains possible.
2. **“Today we remember the June 2021 Melamchi flood. These are scenes from that flood.”** Today dates the remembrance. The identified scene, event, time and place agree. Return **supported — historical footage**.
3. **“Look at this flood footage.”** No date is asserted. Report **reuse detected, recency unclaimed**. Leave the old-as-new question unresolved.
4. **“People say this is today’s flood. It isn’t. This clip is older.”** The author denies the quoted allegation. The earlier copy supports the correction. Avoid attributing the quote to the author.
5. **“These are scenes from the June 2024 Melamchi flood.”** The clip was already public in 2021. Report **potentially misleading — wrong historical year**. Keep this separate from claims of a current event.

Remove the independent event identification and keep only the dated 2021 copy. Case 1 still fails the date check. Case 2 now needs review because the earlier upload alone cannot establish the event or place. With only a later copy, the date comparison by itself resolves neither case.

## 1. Measure reuse for each candidate and segment

Retrieve plausible references with the existing visual index. Align local matches in time, allowing separate runs for edits, and verify geometry and motion. Compare the **same intervals** across modalities. A compilation can have several sources, each requiring its own match and evidence. Segment-level copy detection is the precedent for this choice. [He et al., VCSL, CVPR 2022](https://arxiv.org/abs/2203.02654)

- **Visual coverage** = 100 × distinct matched query sample times / all eligible query sample times. Fix the sampling schedule and eligibility rules before searching. Count each time once, even if several references match. For a duration claim, report the length of the union of verified query intervals divided by the full duration. Gaps must stay excluded. Coverage is descriptive. A short copied insert can matter even at low coverage.
- **OCR and speech** each get a separate score. For a reproducible baseline, use 100 × the existing [text similarity function](../src/retrieval/text_similarity.py) on aligned, usable text. It measures normalized query-token containment with safeguards and a character fallback. Label these as similarity scores. Show the excerpts, language, aligned times and amount of usable text. Suppress persistent logos for matching while retaining new headlines for claim extraction. Compare a character n-gram TF-IDF cosine baseline on the same splits.
- **Audio fingerprints** can supply a separate audio-copy score when available. A translated voice-over or new soundtrack can lower speech or fingerprint agreement despite an exact visual copy. Report OCR character error rate and ASR word error rate separately against human transcriptions.
- **Unavailable evidence** includes silent clips, unrun transcription, unreliable OCR and unsupported language pairs. Give a reason and display “not measured”. Distinguish an observed zero from missing data.

The [geometry verifier](../src/verification/geometric.py) can stop after selected pairs pass. Two passing pairs out of two inspected do not imply 100% coverage. To report coverage, check the predefined sample grid against the best verified reference. If the pass is incomplete, report the inspected counts only. The [fast link checker](../src/benchmark/verify.py) can use a few OCR frames for a missing caption and does not guarantee a full pairwise OCR or transcript measurement. Cache reference features and limit detailed comparisons to shortlisted intervals. Measure latency before promising a 100-second response.

## 2. Combine the evidence without inventing weights

**Current baseline.** Use the [existing reranker](../src/retrieval/reranking.py) for ranking, require independent confirmation of the visual sequence, and retain missing signals as unavailable. High text agreement alone must never establish that two videos show the same recording.

**Proposed learned baseline.** Label a candidate interval pair 1 when it is the same underlying recording and 0 otherwise. Include different camera angles of the same disaster, unrelated floods with the same channel watermark or narration, and hard negatives retrieved by the index. Include positives with crops, new captions, dubbing and short inserts.

Fit a regularized logistic regression to the scores. A compact first version is

```text
z = b + wV·V + wT·T + wO·O + wS·S + wMO·MO + wMS·MS
reuse_score = 1 / (1 + exp(−z))
```

V is sampled visual coverage. T measures temporal coherence of the aligned matches. O and S are OCR and transcript similarity. MO and MS flag missing text channels. Standardize observed scores using training data only and fill missing standardized values with zero alongside the flags. Add audio fingerprints as a separately tested feature. Check that captions embedded as subtitles and repeated in speech do not inflate performance through double counting.

Learn the weights on training families, choose a threshold on validation families for the required precision and evaluate calibration on untouched families. If a component was trained on these same data, use out-of-fold scores to train the fusion model. Treat the output as a **reuse score** until calibration is demonstrated. The score ranks candidates. The visual sequence check remains necessary before attaching a source to a scene.

This adapts logistic score fusion with missing-modality indicators from multimedia event detection. Our input features and target differ from the original experiment. [Van Hout et al., ICASSP 2014, §3.2](https://isis-data.science.uva.nl/cgmsnoek/pub/hout-fusion-calibration-icassp2014.pdf)

**Where voting fits.** A majority vote is meaningful when each classifier predicts the same target on the same unit. A YouTube misinformation study tried voting across five classifiers trained on feature representations. It did not vote directly across three raw similarities. Compare a vote based on independently validated channel thresholds against visual-only matching, the current reranker and learned fusion. Treat missing channels as absent votes and resolve ties by abstaining. [Gahona-Castillejos et al., §3.6](https://www.rcs.cic.ipn.mx/2024_153_10/Multimodal%20Misinformation%20Detection%20from%20YouTube%20Videos%20Employing%20on%20Early%20and%20Late%20Fusion.pdf)

## 3. Verify the claim in its own context

Keep the post caption, added overlay, new narration, inherited text and inherited speech separate. Extract who asserts what about which segment. For each claim, record the exact words, speaker, stance, depicted event, place, time interval and evidence source. Start with explicit rules and compare a supervised classifier for whether a time expression describes the scene, sharing, remembrance, reporting, a quoted allegation or an uncertain claim.

Anchor “today”, “आज” or “aaja” in the author’s post to its verified local posting date. Resolve Nepal dates with the correct time zone and [calendar conversion](../src/verification/calendar_dates.py). Keep year-only claims as intervals. Inherited speech saying “today” belongs to the original report. If its anchor is unknown, leave it unresolved. Treat a report about current flood warnings using clearly marked archival footage as two claims.

For each matched segment, store the earliest **verified publication** separately from the independently established **event interval**. A publication provides an upper bound on when the scene existed. Neither a same-day upload nor a later repost proves when it was filmed.

```text
If the scene match, attribution or evidence source is unreliable → review
If the author makes no relevant assertion → report reuse only
If credible sources conflict about the same material fact → review
If a verified copy predates the start of the asserted scene interval
    → contradict that date, marking old-as-new only for a current-scene claim
If independent evidence contradicts a material event or place claim
    → identify that specific contradiction
If independent evidence supports every material assertion → supported
Otherwise → insufficient evidence
```

Show the supporting quote, matched time range, reference link, relevant dates and unresolved details. A supported historical description does not authenticate every second of the video. A contradiction concerns the claim, without inferring the poster’s intent.

## 4. What the research adds

- **Similarity can be misleading.** MUSE evaluated decision trees, random forests and neural classifiers on similarity features. Its analysis shows that performance can come from superficial cues. Test caption-only and style-only baselines. [Papadopoulos et al., Similarity over Factuality](https://arxiv.org/abs/2407.13488)
- **Separate the sources of a claim.** COVID-VTS examines inconsistencies among short-video content, speech and accompanying text. Keep their origins visible when they disagree. [Liu et al., EACL 2023](https://aclanthology.org/2023.eacl-main.14/)
- **Recover context first.** COVE predicts the original image context before assessing a caption. Adapt this ordering to each verified video segment. [Tonglet et al., NAACL 2025](https://aclanthology.org/2025.naacl-long.102/)
- **Compare dates on a shared timeline.** Temporal fact-checking research models both document publication dates and time expressions inside text. Resurface also needs to identify which action each expression modifies. [Allein et al., Findings of EACL 2023](https://aclanthology.org/2023.findings-eacl.13/)
- **More complex fusion is possible.** NVKE-CEI separately analyzes video content and external evidence before combining text features and verdict scores. Use it as a future comparison when data and latency permit. [Luo et al., Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.313/)
- **Check for Nepal-specific shortcuts.** A Nepali-English image-caption preprint reports that punctuation and caption length can separate many labels. Match writing style across paired captions and test natural posts separately. [NepOOC-M preprint](https://arxiv.org/abs/2608.19212)

## 5. What we can demonstrate today

I reran the [existing scope experiment’s inference](nlp/scope.py) on its [60 authored test captions](nlp/scope_pairs.jsonl) in English, Nepali and Romanized Nepali. The test asks whether the writer dates the depicted scene to today. Each of 30 pairs has one affirmative and one other reading. The keyword baseline resolved both members correctly in **0/30** pairs, the existing parser in **2/30**, and the paired character n-gram logistic model in **10/30**. The model made 13 false positives and 8 false negatives. These are synthetic language results only. [Stored metrics](nlp/scope_results.json)

I also called [compare and claim_outcome](../src/benchmark/consistency.py) directly with a hypothetical publisher date of 16 June 2021 and a post dated 23 December 2026. The current logic contradicted “This video shows a flood today.” It left the English remembrance example and “यो २०७८ सालको मेलम्ची बाढीको पुरानो दृश्य हो।” unresolved. Substituting a publication date of 23 December 2026 made the English current-scene claim return supported with no event date. These are isolated rule checks. The proposed date rule would withhold that last verdict.

The [published pilot snapshot](RESULTS.md) has 40 claim records, six playable query–reference pairs across five target families and zero decided claims among 22 in the blind test. It cannot justify numerical fusion weights for real posts. The [local evidence audit](nlp/README.md) describes missing original captions and dates.

**Next experiment.** Have independent reviewers mark source intervals, claim spans, speaker, stance and dates. Group all related edits, translations, captions and sources by recording and disaster across train, validation and test. Keep investigation text and retrospective discoveries out of as-of evaluation. Test the same matched clip with an accurate throwback, a false current attribution, a correction, an ambiguous caption and a wrong historical date. Then hold the caption fixed and remove earlier evidence.

Report copy precision and recall, temporal overlap, claim-level precision and recall, macro-F1, abstention rate, and the fraction of correctly labelled historical reposts wrongly flagged as new. Report how often **both** members of each contrast pair are correct. Remove OCR, speech and time reasoning one at a time. Compare the same cases, including missing inputs, and record median and 95th-percentile latency. Promote learned fusion only if it improves held-out evidence quality without increasing false accusations on historical reposts.
