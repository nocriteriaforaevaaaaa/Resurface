const fs = require("fs");
const html = fs.readFileSync("src/api/static/index.html", "utf8");
const start = html.indexOf("    function displaySocial(report) {");
const end = html.indexOf("\n    let tabClip;");
const fnSrc = html.slice(start, end);

class El {
  constructor(tag) {
    this.tagName = tag.toUpperCase(); this.children = []; this.style = {};
    this.dataset = {}; this.attrs = {}; this._text = "";
    this.classList = { add() {}, remove() {}, toggle() {} };
  }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(" "); }
  append(...kids) { for (const k of kids) this.children.push(k); }
  replaceChildren() { this.children = []; this._text = ""; }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener() {}
  collectText() { return this.textContent; }
}
function walk(el, out = []) { out.push(el); for (const c of el.children || []) walk(c, out); return out; }

let host;
const els = { "social-result": null, "social-evidence": new El("details"), "social-capture": new El("div") };
global.$ = (id) => els[id];
global.document = {
  createElement: (t) => new El(t),
};
global.navigator = {};
global.window = global;
global.appendOriginalEventLocation = async () => {};
// displaySocial references bare `appendOriginalEventLocation` and `$`
eval(fnSrc + "\nglobal.__displaySocial = displaySocial;");

const base = {
  platform: "TikTok", canonical_url: "https://www.tiktok.com/@x/video/1",
  mode: "footage and claim comparison", acquisition: "tiktok_download",
  media_tie: "downloaded_from_submitted_url",
  claim: "Flooding in Rasuwa today", claim_source: "user",
  post_date: "2026-01-01", reference_date: "2021-07-01",
  reference_location: "Rasuwa, Nepal", subtypes: [],
  viewing_notes: [], references: [], frames: [], search_scope: null,
  repository_search: null, preview_frame: null,
};
const cases = [
  ["misleading", { ...base, verdict: "misleading", claim_assessment: "contradicted",
    footage_identity: "verified footage match", visual_status: "time-aligned repository match",
    reason: "Matching footage was public by 2021-07-01, before the claimed period starting 2026-01-01.",
    match: { url: "https://www.youtube.com/watch?v=abcdefghijk", query_ts: 18, reference_ts: 64,
      query_span: [18, 22], reference_span: [64, 68], method: "sift" },
    frames: ["data:image/jpeg;base64,AAA", "data:image/jpeg;base64,BBB"] }],
  ["supported", { ...base, verdict: "supported", claim_assessment: "supported",
    footage_identity: "verified footage match", visual_status: "time-aligned repository match",
    reason: "Matching footage found, and the claimed period matches the reference date.",
    match: { url: "https://www.youtube.com/watch?v=abcdefghijk", query_ts: 2, reference_ts: 9 },
    frames: ["data:image/jpeg;base64,AAA", "data:image/jpeg;base64,BBB"] }],
  ["matched-unresolved", { ...base, verdict: "insufficient_evidence", claim_assessment: "unknown",
    footage_identity: "verified footage match", visual_status: "time-aligned repository match",
    reason: "Matching footage found but claim accuracy is not established.",
    match: { url: "https://www.youtube.com/watch?v=abcdefghijk", query_ts: 2, reference_ts: 9 },
    frames: ["data:image/jpeg;base64,AAA", "data:image/jpeg;base64,BBB"] }],
  ["reviewed-only", { ...base, verdict: "misleading", mode: "published investigation",
    footage_identity: "not compared", visual_status: "not_compared",
    review_url: "https://example.org/factcheck", claim_source: "investigation paraphrase",
    reason: "The linked investigation assessed this version of the post.",
    preview_frame: "data:image/jpeg;base64,CCC" }],
  ["no-frames", { ...base, verdict: "insufficient_evidence", footage_identity: "not compared",
    visual_status: "not_compared", reason: "Video could not be retrieved; no frames were compared." }],
  ["no-match", { ...base, verdict: "insufficient_evidence", footage_identity: "no verified match",
    visual_status: "searched", reason: "Searched; no time-aligned footage match passed." }],
  ["partial", { ...base, platform: "Facebook", acquisition: "facebook_download",
    verdict: "insufficient_evidence", footage_identity: "no verified match", visual_status: "searched",
    repository_search: {status: "searched", uncheckable_candidates: 7, candidates:
      Array.from({length: 8}, (_, i) => ({url: "https://example.org/" + i, title: "Archive source " + i,
        proof_status: i ? "uncheckable_index_only" : "checked"}))} }],
];

let fail = 0;
for (const [name, report] of cases) {
  host = new El("section"); els["social-result"] = host;
  global.__displaySocial(report);
  const all = walk(host);
  const h2 = all.find(e => e.tagName === "H2");
  const text = host.collectText();
  const imgs = all.filter(e => e.tagName === "IMG").map(e => e.alt);
  console.log(name, "| H2:", h2 && h2._text, "| dataset:", host.dataset.verdict, "| imgs:", JSON.stringify(imgs));
  const check = (cond, msg) => { if (!cond) { console.log("  FAIL", msg); fail++; } };
  check(h2 && h2._text.length > 0, "headline present");
  if (name === "misleading") {
    check(h2._text === "Caption is wrong", "plain misleading headline");
    check(imgs.length === 2 && imgs[0].startsWith("Your video"), "your frame role");
    check(imgs[1].startsWith("Earlier video"), "earlier frame role");
    check(text.includes("typed by you"), "user claim attribution");
    check(text.includes("Watch the earlier video"), "source button");
  }
  if (name === "supported") check(h2._text === "Caption looks right", "plain supported headline");
  if (name === "matched-unresolved") {
    check(h2._text.includes("found this clip before"), "matched visible");
    check(imgs.length === 2, "paired frames visible despite unresolved claim");
  }
  if (name === "reviewed-only") {
    check(h2._text.includes("Fact-check says"), "fact-check headline");
    check(text.includes("already checked this post"), "publisher attribution");
    check(imgs.length === 1 && imgs[0].includes("preview only"), "single thumbnail labeled preview only");
  }
  if (name === "no-frames") check(h2._text === "We could not play this video" && imgs.length === 0, "no frames state");
  if (name === "no-match") check(h2._text === "We did not find this clip", "plain no-match headline");
  if (name === "partial") {
    check(h2._text === "We could not check everything", "partial search is distinct from no match");
    check(all.filter(e => e.tagName === "DETAILS").every(el => !el.open), "details start collapsed");
    check(all.filter(e => e.tagName === "SUMMARY").length <= 2, "at most one extra folded section (Facebook preview)");
  }
}
console.log(fail ? `FAILURES=${fail}` : "ALL_RENDER_CHECKS_PASSED");
process.exitCode = fail ? 1 : 0;
