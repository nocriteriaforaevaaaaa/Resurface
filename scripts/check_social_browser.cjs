// Run against the local application with Playwright and Chromium installed.
const { chromium } = require("playwright");
const fs = require("node:fs");

async function main() {
  const port = Number(process.env.RESURFACE_TEST_PORT || 8096);
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error("Invalid port");
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH || undefined,
  });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.goto("http://127.0.0.1:" + port + "/");
    const records = fs.readFileSync("research/release/claims.jsonl", "utf8").trim().split("\n").map(JSON.parse);
    const results = [];
    for (const id of ["RS0003", "RS0030"]) {
      const record = records.find(r => r.sample_id === id);
      await page.fill("#social-url", record.post_url);
      await page.click("#social-submit");
      await page.waitForFunction(
        () => !document.getElementById("social-result").hidden && !document.getElementById("social-submit").disabled,
        undefined, { timeout: 300000 }
      );
      const panel = page.locator("#social-result");
      const verdict = await panel.locator("h2").textContent();
      const dataVerdict = await panel.getAttribute("data-verdict");
      const investigation = await panel.getByRole("link", {name: "Read the investigation"}).getAttribute("href");
      const expectedHeading = record.verdict === "misleading" ? "Misleading as captioned"
        : record.verdict === "supported" ? "Supported as captioned" : record.verdict;
      if (!(verdict.includes(expectedHeading) || dataVerdict === record.verdict) || investigation !== record.investigation) {
        throw new Error("Incorrect result or investigation for " + id + ": heading=" + verdict + " data-verdict=" + dataVerdict);
      }
      const frames = await panel.locator("img").evaluateAll(images => images.filter(img => img.naturalWidth > 0).length);
      results.push({ sample: id, verdict, data_verdict: dataVerdict, frames, source_links: await panel.locator("a").count() });
    }
    if (errors.length) throw new Error(errors.join("\n"));
    fs.writeFileSync("research/experiments/browser_checks.json",
      JSON.stringify({results, page_errors: errors.length}, null, 2) + "\n");
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
