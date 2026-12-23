from pathlib import Path
import os
import shutil
import subprocess

import pytest


def test_verification_result_disclosures_in_browser(tmp_path):
    """Exercise both production renderers against current and sparse reports."""
    browser = next((path for path in (
        os.environ.get("CHROME_BIN"), shutil.which("chromium"),
        shutil.which("google-chrome"), shutil.which("chromium-browser"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ) if path and Path(path).is_file()), None)
    if not browser:
        pytest.skip("Set CHROME_BIN to run the Chromium DOM test")

    html = Path("src/api/static/index.html").read_text(encoding="utf8")
    html = html.replace("<head>", """<head><meta http-equiv="Content-Security-Policy" content="frame-src 'none'; img-src data:; connect-src 'none'">""")
    checks = """
    <script>
    try {
      function check(value, message) { if (!value) throw Error(message); }
      const matched = {
        verdict: "supported", footage_identity: "verified footage match",
        media_tie: "unverified_supplied_clip", claim_assessment: "supported",
        event_title: "Documented event", event_start: "2020-01-01",
        frames: ["data:image/png;base64,AA==", "data:image/png;base64,AQ=="],
        match: {query_ts: 0, reference_ts: 71, url: "https://example.org/archive"}
      };
      displaySocial(matched);
      const host = $("social-result");
      const why = host.querySelector("details");
      check(!why.open && why.firstElementChild.textContent === "See why", "URL disclosure");
      check(host.innerText.includes("Caption looks right") && host.innerText.includes("clip you sent"), "URL verdict and caveat");
      check(host.innerText.includes("Documented event") && !why.querySelector("figure"), "main event and frames");
      const figures = host.querySelectorAll(".proof-grid figure");
      check(figures.length === 2, "paired frames");
      ["Submitted clip · 0:00", "Archive video · 1:11"].forEach((label, i) => {
        check(figures[i].querySelector("figcaption").textContent === label && figures[i].querySelector("img").src === matched.frames[i], label);
      });
      check(host.querySelector(".matched-video-source").href === matched.match.url && !host.querySelector("iframe"), "archive link fallback");
      for (const report of [{...matched, frames: matched.frames.slice(0, 1)},
                            {...matched, footage_identity: "unknown"}, {}]) {
        displaySocial(report);
        check(!host.querySelector(".proof-grid figure") && host.innerText.includes("No visual comparison"), "false comparison");
      }

      displaySocial({...matched, verdict: "insufficient_evidence", post_date: "2026-08-28", reference_date: "2026-09-04"});
      check(host.innerText.includes("We found matching footage") && host.innerText.includes("published after this post"), "later archive publication");
      const youtube = "https://youtu.be/abcdefghijk";
      displaySocial({...matched, footage_identity: "unknown", repository_search: {uncheckable_candidates: 1}, match: {url: youtube}});
      check(!host.innerText.includes("Matching archive video") && host.innerText.includes("partial search"), "partial match");
      displaySocial({...matched, canonical_url: "https://www.facebook.com/reel/12345", match: {url: youtube}});
      const players = host.querySelectorAll(".matched-video-play");
      check(players.length === 2 && !host.querySelector("iframe"), "opt-in post and archive players");
      players.forEach(button => button.click());
      check(host.querySelectorAll("iframe")[0].src.startsWith("https://www.facebook.com/plugins/video.php?"), "Facebook embed");
      check(host.querySelectorAll("iframe")[1].src === "https://www.youtube-nocookie.com/embed/abcdefghijk", "archive embed");
      for (const url of ["javascript:alert(1)", "https://youtube.com.example.org/watch?v=abcdefghijk", "https://youtube.com/redirect?v=abcdefghijk"]) {
        displaySocial({...matched, match: {url}});
        check(!host.querySelector("button, iframe, a[href^='javascript:']"), "unsupported provider");
      }

      renderReport({label: "recent_or_correctly_contextualised", matched_video_id: "abc",
        claim_assessment: {location: {status: "unknown"}}, warnings: ["Location uncertain"],
        matched_title: "Archive title", matched_source_url: youtube,
        diagnostics: {caption_text: "Submitted text"}, confidence_score: 0.831}, new Blob(["video"]));
      const details = $("advanced-details");
      check(!details.open && $("result").innerText.includes("caption context not fully established"), "upload verdict");
      check($("result").innerText.includes("Location uncertain") && !$("result").innerText.includes("0.831"), "upload caveat and score");
      for (const id of ["compare-grid", "confidence", "rank-tbody", "diag-grid"])
        check(details.contains($(id)), id);
      check(!details.contains($("original-location-slot")) && $("result").innerText.includes("Timing was not established"), "main timing and map");
      check($("direct-media").querySelector("video[controls]") && $("direct-media").querySelector("button") && $("result").innerText.includes("Archive title"), "submitted and archive playback");
      check($("compare-grid").textContent.includes("Submitted text"), "extracted evidence");
      check(details.textContent.includes("Timing was not established") && details.textContent.includes("Archive location is not documented"), "missing evidence");
      check(!$("original-location-slot").childElementCount, "unsupported map");
      renderReport({matched_source_url: youtube});
      check(!$("direct-media").querySelector("video, button, a") && $("direct-media").textContent.includes("unavailable"), "no file or accepted match");
      check($("result-title").textContent.includes("No verified archive match"), "older upload");
      document.body.dataset.testResult = "passed";
    } catch (error) { document.body.dataset.testResult = String(error); }
    </script>
    """
    page = tmp_path / "result.html"
    page.write_text(html.replace("</body>", checks + "</body>"), encoding="utf8")
    result = subprocess.run(
        [browser, "--headless", "--disable-gpu", "--no-first-run",
         f"--user-data-dir={tmp_path / 'profile'}", "--dump-dom", page.as_uri()],
        capture_output=True, encoding="utf8", errors="replace", timeout=45, check=True,
    )
    assert 'data-test-result="passed"' in result.stdout, result.stdout.partition("<body")[2][:250]
