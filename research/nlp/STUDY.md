# Proposed study · Linking Nepali time expressions to reused video segments

**Research question.** Given a post, the original time it appeared and an identified video segment, does learning which event the author dates reduce unsupported accusations of recentness on previously unseen incidents?

**Primary hypothesis.** At comparable coverage, explicit supervision of assertion status, time attachment and segment identity reduces false temporal contradictions on accurately described archival footage relative to the existing rules and a direct caption–evidence classifier. A model that merely abstains more has not established the hypothesis.

**Suggested paper title**  
*What Does “Today” Describe? Evidence-Grounded Temporal Attribution in Nepali Video Reposts*

The [audit and experiments](README.md) explain the starting point. Everything below is proposed work. Sample sizes and milestones are planning estimates, not established requirements for publication.

## 1. What is original and what is reused

Use the existing retrieval stack to find candidate segments. Preserve paired frame times, confidence provenance and the option to abstain. The proposed intellectual contribution has three parts.

1. A corpus where a reviewer explicitly links an endorsed caption span to a depicted event, a particular interval of footage or another action such as sharing. Keep observed posts separate from authored contrasts.
2. A supervised model learning those links and their consistency with admissible evidence. The team owns the task definition, annotation, trained heads, fine-tuning and evaluation. Attribute every pretrained encoder and external dataset.
3. A test in which the caption, evidence or segment changes independently. A model relying on the word “today”, a publisher logo or a high copy score should fail at least one intervention.

For a short NLP project, restrict the main result to **time attachment and assertion status**. Geography can be a second task. Leave synthetic-media detection, general news truth and intent outside the primary endpoint. Keep cross-border examples as hard cases. Keep the map and media acquisition system as supporting infrastructure.

## 2. A collection and annotation plan the team can start now

**Start with the pilot and the workbook's Review sheet.** Deduplicate the 40 review leads against the 40 existing pilot posts by canonical platform ID and footage, including aliases. Triage the 10 entries marked Repost, the 28 marked Check post and the two marked Check context. Recheck the three prior-review repost leads separately. A reviewer note is a lead. A discovered title, generated paraphrase or the fact-checker's narration must never fill the original-caption field. Record dead links in the acquisition denominator.

**Source controls prospectively.** Sample by incident and platform before reading the verdict. For every suspected false repost, seek a contemporary report, a truthful “remembering” repost and an unrelated lookalike from the same hazard type. Search the same outlets for both classes. Where possible, collect genuinely circulating opposite captions on the same footage. Count a source family once for independence. Do not publish identifying footage of disaster victims without an appropriate basis.

**Pilot the instructions.** Have two Nepali-capable reviewers independently annotate the same first 30–50 posts without article verdicts, model predictions, filenames or each other's responses. Preserve disagreement. Resolve unclear instructions, freeze a revision, then relabel calibration cases before using them. A third reviewer adjudicates. Separate a first pass over language alone from a second pass with evidence. Report raw agreement, class-specific counts and kappa or Krippendorff's alpha for categorical decisions, token overlap for spans and temporal intersection-over-union for matched segments. Low agreement is a reason to narrow or redefine the task.

**Scale with measured yield.** A reasonable first collection target is 300–500 usable original post–claim records across at least 50 independent groups, plus separately counted authored contrasts. Begin with a 100-link acquisition sample. If 25% yield an original caption, post date and usable footage, obtaining 300 such cases would take about 1,200 leads before evidence and consent losses. Re-estimate after the first batch. A few hundred examples may support a useful diagnostic study. Establish the final sample size from group-level uncertainty, class balance and the smallest useful error reduction, using pilot data only.

### Annotation record

Use the existing [private import and independent review workflow](../release/README.md) and [handbook](../release/ANNOTATION_HANDBOOK.md). The current [form](../release/annotation_form.csv) supports a claim span, verdict and footage intervals. Add the fields below to a versioned private sidecar keyed by sample, claim, reviewer and round. The current importer will not consume the extensions automatically.

- **Identity and origin.** Save post ID, exact caption version, platform, source language and script, independent reviewer code, capture method, access conditions, permission record, source checksum and split group. Mark natural, translated, human contrast or machine-generated explicitly. Keep a derivative's parent ID.
- **Language.** Store original caption, OCR and ASR in distinct channels. Preserve speaker role, on-screen interval and extraction quality. Use half-open Unicode code-point spans into the original string, saving the literal substring to verify offsets. Annotate event trigger, time cue, place and their links. Distinguish asserted, quoted without endorsement, questioned, denied, hypothetical and ambiguous. Separate the author from any speaker in an old recording.
- **Time target.** Mark depicted event, recording, publication, sharing, background event or unresolved. Record the original post timestamp, timezone and precision. Preserve BS or AD, normalization rule, date interval and uncertainty. Convert timezone-aware relative references to Nepal time. Leave “today” unanchored without an original post day. A year stays a year.
- **Footage.** Mark same recording, independent view of same incident, similar incident, unrelated or uncertain. Record both intervals in seconds, multiple source links for montages, and whether a clause refers to this interval, another interval, the entire item or nothing identifiable.
- **Evidence.** Give event date, recording date if known, earliest documented publication, date the corroborating information became available and investigation date separate fields and field-level citations. Mark an upload proxy explicitly. Track corroboration derived from the same syndicated source.
- **Labels.** For each material facet, record supported, contradicted, insufficient evidence or not asserted. Preserve the publisher verdict separately. Distinguish a missing input, unknown evidence and a model choosing to abstain. An authentic throwback can be supported when independently corroborated. A question does not become a supported claim merely because it was asked sincerely.

**A worked synthetic annotation.** The string `I shared this flood video today.` has a sharing trigger `shared` at [2,8) and cue `today` at [26,31). A reviewer links the cue to sharing. There is no claim of same-day capture. A 2024 upload alone, when this is posted in 2026, supplies no temporal contradiction. In `I filmed this flood video today.` the same offsets link the cue to recording. Given the same verified segment and a documented earlier publication, the recording claim is contradicted. A translated caption or a reviewer rewrite remains a derivative.

### Prevent leakage by construction

Build a graph linking canonical posts, source checksums, near-duplicate footage, all constituent videos, claimed events, verified source events, aliases, translations, caption rewrites and overlapping investigations. Put each connected component in exactly one split. Generate composites only after partitioning, drawing every input from the same partition. Review unexpectedly large components for actual connections. Never split a real family just to balance counts.

Reserve a new prospective collection for the final test. The current public pilot, frozen edit results and authored probe have been inspected and should serve development. If groups are scarce, use grouped cross-validation for model selection and report uncertainty instead of spending a tiny holdout. Also run a later-event stress test and, if enough data exist, a held-out outlet or platform test. Freeze an immutable gallery manifest with content hashes, timestamps, labels and versions. An exact source may belong in the searchable gallery while being ineligible for training.

Separate three information regimes.

1. **Oracle evidence** gives a verified source segment and contemporaneous metadata to the language model. It isolates assertion understanding from retrieval failures.
2. **As-of retrieval** admits only material verifiably available before the post, including the context fields used. At day precision, require a strictly earlier date. For the original three-year task, use the calendar interval from post day minus three years up to but excluding the post day. Report older evidence in a distinct all-history condition. Unknown post times remain in the coverage denominator.
3. **Retrospective assistance** allows later research and labels its sources and dates. An investigation after publication can establish retrospective gold. It cannot be a live input at the earlier date.

## 3. The model to train

Use XLM-R base as a reproducible multilingual starting point and compare NepBERTa for Devanagari. Begin with linear probes on frozen representations, then compare top-layer fine-tuning or low-rank adaptation with the same sample and compute budget. Do not pretrain a transformer on the current pilot. Benchmark Romanized input as written and with transliteration, preserving raw offsets. [XLM-R](https://aclanthology.org/2020.acl-main.747/) · [NepBERTa](https://aclanthology.org/2022.aacl-short.34/) · [Romanized Nepali transliteration](https://arxiv.org/abs/2611.41692)

**Inputs.** Encode a caption with source markers, the original posting interval and a sanitized evidence passage. Supply separately marked OCR and ASR spans only for the relevant segment. Remove review conclusions, annotation fields, platform IDs, discovery labels and result-revealing filenames. Never infer an uploader's claim from words already embedded in the archive. If no trustworthy source passage exists, mark evidence missing.

**Trainable outputs.**

- A token head tags event triggers, time and location spans. A relation head scores each cue against candidate triggers, including a null target. Another head predicts assertion status. This is where “filmed today” separates from “shared today”.
- A segment scorer links each assertive clause to one or more candidate intervals, with a no-link option. Combine the text representation with the interval's OCR/ASR and existing visual alignment features. Locate the segment before checking its facts. Keep a text-only oracle version for cases without usable segment features.
- A claim–evidence cross-encoder predicts per-facet relations for linked assertions, using explicit masks for missing dates and uncertain origins. Normalize dates deterministically. Learn argument attachment and evidence relevance. Enforce logical limits on the final verdict.

One starting objective is a sum of token cross-entropy, cue-to-trigger and assertion classification losses, segment ranking loss and facet classification loss. Average each over its labelled examples only. For a pair of captions with opposite gold temporal relations against one segment, add a pairwise logistic loss rewarding a higher contradiction score for the incompatible member. Reverse the experiment with one caption and two evidence records. Apply the pair term only when a reviewer confirms that the target relation flips. Report performance without each term. Use development groups to select loss weights and thresholds, record the choices and repeat with at least three seeds.

**Inference contract.** An earlier public copy bounds the recording from above. If the verified segment was public before the earliest claimed capture time and the author asserts that timing, temporal contradiction is licensed. If all that is known is an upload inside the claimed interval, the capture date remains unresolved. Independent corroboration of event time and location can license support. Distinguish contradictions of place from contradictions of recency. Escalate missing proof, conflicting evidence, questions and ambiguous links. Never turn low visual similarity into “recent”.

**Where to put it.** Keep training in `research/nlp/`. In a later implementation, expose structured spans and relations beside `extract_caption_context` in [claim extraction](../../src/verification/claim_extraction.py). Use one shared facet comparison contract for [social checks](../../src/benchmark/consistency.py) and [upload decisions](../../src/verification/decision_logic.py). Log rule and model outputs side by side before allowing a model to influence the UI. Store model version, calibration version, evidence IDs, rejection reason and segment times. The included experiments do not modify those routes.

## 4. Evaluation that could support the paper

**Primary endpoint.** Compare false temporal contradictions on adjudicated truthful reuse at matched coverage. Choose the threshold on development data, report actual test coverage, and plot risk against coverage. Also report recall for genuinely misleading temporal claims. Define false accusation rate as the number of accurate control posts called misleading divided by all accurate controls. Report it separately for throwbacks, anniversaries, news reports using archival B-roll, denials and posts with missing evidence. Do not hide errors on uncovered posts by reporting only answered cases.

**Necessary comparisons.** Run the same test examples with majority, cue and style baselines, the existing parser, character logistic regression, a fine-tuned caption-only encoder, evidence-only and visual-only classifiers, a direct caption–evidence classifier, the proposed structured model and its full retrieved-evidence version. Keep SSCD fixed for the central comparison. A separate ablation can vary the retriever. Shuffle references within hazard type, remove timestamps, swap the source segment, mask OCR/ASR and remove pairwise training. Drop investigation and URL lookup for every blind run.

**Break the task into measurable steps.**

- Acquisition coverage uses every sampled URL. Report availability of original text, dates, media, proof and admissible evidence separately.
- Retrieval uses rank 1/5 and reciprocal rank on queries with a known target. Also report target absence, wrong-source acceptance and same-incident different-camera errors on an open gallery. Score both query and reference interval overlap.
- Language uses span F1, cue attachment accuracy, assertion macro-F1, calendar normalization at stated precision and per-language results. Report error on independently transcribed captions versus OCR or ASR to separate extraction loss.
- Joint verification requires a correct verdict, the right evidence source, an overlapping interval and a supporting claim span. Report per-class precision, recall, macro-F1, confusion including abstentions, and complete-pair accuracy. Keep true unknown as an annotated evidence state separate from model refusal. Score primary real posts and controlled contrasts separately.
- Use paired cluster resampling over connected components. Show numbers of groups and cases, disclose large groups and publish per-group sensitivity. With zero observed false accusations in 59 independent controls, the one-sided exact 95% upper bound is still about 4.95%, from `1 − 0.05^(1/59)`. Repeated derivatives are not independent controls. Do not promise a safe error rate from this pilot.

**What would invalidate the claim?** If a style-only model matches the structured model, collect better-balanced controls. If shuffling relevant evidence leaves performance unchanged, report evidence insensitivity. If oracle evidence helps but real retrieval fails, invest in archive availability and coverage. If neither helps, publish the task and failure analysis if the annotation quality and release are strong enough. Do not describe a failed comparison as an architectural advance.

## 5. Execution order and pitch

**First two weeks.** Version the split and gallery, repair the evaluation's missing supported branch, separate upload and event dates, and pilot the annotation guide. A successful first milestone is a set of independently annotated same-footage examples with different assertions and a reproducible input-availability report.

**Weeks 3–5.** Acquire original posts and accurate controls prospectively. Verify and time-align sources. Track attrition, language mix, dates, agreement and graph components weekly. Reduce the task to scope extraction if usable evidence pairs remain too rare.

**Weeks 6–8.** Train the encoder and heads. Compare simple models, oracle evidence and retrieved evidence. Lock the test, thresholds and exclusions. Record dependencies, seeds, model revisions, training IDs, calibration and checkpoint digests.

**Weeks 9–10, conditional on sufficient independent cases.** Evaluate once on the prospective set, audit false accusations with reviewers, release permitted metadata and reproduction scripts, and prepare a demo that shows uncertain cases. If collection takes longer, defer performance claims.

**Pitch that is accurate today**

> Resurface finds previously published footage and investigates what a new post claims about it. Our pilot shows why a visual match is insufficient. We trained an initial model to separate statements about recording time from statements about sharing time, and a second model to link related news titles. We are testing whether explicit links between Nepali claims, video segments and dated evidence can reduce false accusations on honest reuse.

Reserve “validated on unseen social posts” for the independent study. A dataset and evaluation paper is a credible outcome if the key contribution is rigorous annotation and a useful benchmark. A method paper additionally needs a robust advantage under the controls above.
