"use strict";

const $ = (id) => document.getElementById(id);
const fmt = (n) => n.toLocaleString("en-US", { maximumFractionDigits: 2 });
const readable = (name) => name.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
const months = Array.from(
  { length: 12 },
  (_, i) => new Intl.DateTimeFormat("en", { month: "long", timeZone: "UTC" }).format(Date.UTC(2024, i, 1)),
);
const colors = ["#e3e8db", "#c8dbc5", "#a2c8ac", "#70ab91", "#418772", "#1b6155"];
const rainColors = ["#d4b179", "#a6b280", "#69aaa0", "#347f94", "#334c7b"];
const config = {
  impact: {
    source: "BIPAD · Verified and approved incidents",
    year: "Incident year",
    measures: { deaths: "Reported deaths", incidents: "Reported incidents" },
  },
  archive: {
    source: "Resurface · Verified footage",
    year: "Archive year",
    measures: { events: "Archived events", videos: "Source videos" },
  },
  claims: {
    source: "Resurface · Published fact-checks",
    year: "Review year",
    measures: { all: "All verdicts", misleading: "Misleading", supported: "Supported" },
  },
  climate: {
    source: "DHM · June–September station observations",
    year: "Monsoon year",
    measures: { rain: "Seasonal rainfall" },
  },
};
const state = { layer: "impact", province: "", year: "", metric: "deaths", hazard: "", limit: 6 };
let atlas, map, provinces, districtProvince, archive, events, videos, claims;
let terrain, terrainLoad, terrainData;
let wantsTerrain = false, pinnedGauge = "";
const rainColor = (n) => rainColors[[500, 1000, 2000, 3000].filter((cut) => n >= cut).length];

function node(tag, text, cls) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
function link(title, url) {
  const a = node("a", title);
  try {
    const parsed = new URL(url, location.origin);
    if (["https:", "http:"].includes(parsed.protocol)) a.href = parsed.href;
  } catch { /* A source with no valid URL remains plain text. */ }
  return a;
}
function options(id, items, value) {
  $(id).replaceChildren(...items.map(([key, label]) => new Option(label, key)));
  $(id).value = value;
}
function group(rows, name, weight = () => 1) {
  const groups = new Map();
  for (const row of rows) {
    const k = name(row);
    groups.set(k, (groups.get(k) || 0) + weight(row));
  }
  return [...groups].sort((a, b) => b[1] - a[1] || String(a[0]).localeCompare(String(b[0])));
}
const sum = (rows, weight) => rows.reduce((n, r) => n + weight(r), 0);
const belongs = (r, p) => !p || (r.provinces ? r.provinces.includes(p) : r.province === p);
const units = () =>
  state.layer === "claims" ? "reviewed posts" : config[state.layer].measures[state.metric].toLowerCase();
const weight = (r) => state.layer === "impact" ? r[state.metric] : 1;
const hazardName = (k) => k ? readable(k) : "Unspecified";
function dataset() {
  switch (state.layer) {
    case "archive":
      return state.metric === "videos" ? videos : events;
    case "claims":
      return claims;
    case "climate":
      return atlas.stations;
    default:
      return atlas.impact;
  }
}
function yearKey(row) {
  return String(row.year || "undated");
}
function years(rows) {
  const all = [...new Set(rows.map(yearKey))];
  return all.sort((a, b) => a === "undated" ? 1 : b === "undated" ? -1 : Number(b) - Number(a));
}
function configure(raw = {}) {
  state.layer = Object.hasOwn(config, raw.layer) ? raw.layer : "impact";
  const layer = config[state.layer];
  state.metric = Object.hasOwn(layer.measures, raw.metric) ? raw.metric : Object.keys(layer.measures)[0];
  state.province = provinces.includes(raw.province) ? raw.province : "";
  const rows = dataset();
  const availableYears = years(rows);
  state.year = availableYears.includes(raw.year)
    ? raw.year
    : (state.layer === "climate" ? availableYears[0] : "");
  const hazards = [...new Set(rows.map((r) => r.hazard).filter(Boolean))].sort();
  state.hazard = hazards.includes(raw.hazard) ? raw.hazard : "";
  state.limit = 6;
  document.querySelectorAll("[data-layer]").forEach((el) =>
    el.setAttribute("aria-pressed", String(el.dataset.layer === state.layer))
  );
  options("province", [
    ["", state.layer === "claims" ? "Full collection" : "All provinces"],
    ...provinces.map((p) => [p, p]),
  ], state.province);
  const allYears = state.layer === "climate"
    ? []
    : [["", state.layer === "impact" ? "2023–2025" : "All years"]];
  options(
    "year",
    [...allYears, ...availableYears.map((y) => [y, y === "undated" ? "Undated" : y])],
    state.year,
  );
  options("metric", Object.entries(layer.measures), state.metric);
  options("hazard", [["", "All hazards"], ...hazards.map((h) => [h, hazardName(h)])], state.hazard);
  $("year-label").textContent = layer.year;
  $("metric-label").textContent = state.layer === "claims" ? "Publisher verdict" : "Measure";
  $("metric-field").hidden = state.layer === "climate";
  $("hazard-field").hidden = state.layer === "climate";
}
function syncUrl() {
  const q = new URLSearchParams();
  for (const k of ["layer", "province", "year", "metric", "hazard"]) if (state[k]) q.set(k, state[k]);
  if (wantsTerrain) q.set("view", "terrain");
  history.replaceState(null, "", location.pathname + "?" + q + location.hash);
}
function selectProvince(name) {
  state.province = state.province === name ? "" : name;
  $("province").value = state.province;
  state.limit = 6;
  render();
}
function amount(rows) {
  if (state.layer === "climate") return rows.filter((r) => r.rain_mm !== null).length;
  return sum(rows, weight);
}
function makeLegend(labels, palette, dot = false) {
  $("legend").replaceChildren(...labels.map((label, i) => {
    const item = node("span");
    const swatch = node("i", undefined, "swatch" + (dot ? " point" : ""));
    swatch.style.background = palette[i];
    item.append(swatch, document.createTextNode(label));
    return item;
  }));
}
function drawMap(filtered) {
  const climate = state.layer === "climate";
  const counts = new Map(provinces.map((p) => [p, amount(filtered.filter((r) => belongs(r, p)))]));
  const max = Math.max(0, ...counts.values());
  // Rounded intervals adapt to widely different counts, from single posts to thousands of incidents.
  const step = Math.max(1, Math.ceil(max / (colors.length - 1)));
  const bins = [0];
  for (let i = 1; i < colors.length && (i - 1) * step < max; i++) bins.push(i * step);
  const labels = bins.map((v, i) => !i ? "0" : step === 1 ? fmt(v) : fmt(bins[i - 1] + 1) + "–" + fmt(v));
  const color = (n) => colors[Math.max(0, Math.ceil(n / step))];
  const noun = climate ? "reporting stations" : units();
  const unitTitle = state.layer === "claims" && state.metric !== "all"
    ? readable(state.metric) + " posts"
    : readable(noun);
  $("map-source").textContent = config[state.layer].source;
  $("map-title").textContent = climate ? "Monsoon rainfall at weather stations" : unitTitle + " by province";
  $("atlas-map").setAttribute("preserveAspectRatio", "xMidYMid slice");
  const active = document.activeElement;
  const mapHadFocus = $("atlas-map").contains(active) && active.classList.contains("map-region-hit");
  const oldLabel = mapHadFocus && active.getAttribute("aria-label").split(" Province")[0];
  map.render({
    level: "province",
    selectedProvince: state.province,
    countForProvince: (p) => counts.get(p),
    provinceFill: (_, n) => climate ? "#e1e6d7" : color(n),
    provinceLabel: (p, n) => climate ? p : p + " · " + fmt(n),
    onSelectProvince: selectProvince,
    titleForProvince: (p, n) => p + " Province · " + fmt(n) + " " + noun,
    tooltipForProvince: (p, n) => ({ title: p + " Province", count: fmt(n), noun, types: [] }),
    ariaLabel: climate
      ? "Nepal monsoon rain gauges. Select a province to explore its station observations."
      : unitTitle + " across Nepal’s seven provinces. Select a province for details.",
  });
  if (mapHadFocus) {
    const next = [...$("atlas-map").querySelectorAll(".map-region-hit")].find((el) =>
      el.getAttribute("aria-label").startsWith(oldLabel + " Province")
    );
    next?.focus({ preventScroll: true });
  }
  if (climate) {
    const ns = "http://www.w3.org/2000/svg";
    const marks = document.createElementNS(ns, "g");
    marks.setAttribute("aria-hidden", "true");
    filtered.filter((r) => r.rain_mm !== null).forEach((r) => {
      const [x, y] = map.project([r.longitude, r.latitude]);
      const c = document.createElementNS(ns, "circle");
      c.setAttribute("cx", x);
      c.setAttribute("cy", y);
      c.setAttribute("r", "4.1");
      c.setAttribute("fill", rainColor(r.rain_mm));
      c.setAttribute("stroke", "#fff");
      c.setAttribute("stroke-width", ".8");
      c.setAttribute("opacity", belongs(r, state.province) ? ".95" : ".3");
      const title = document.createElementNS(ns, "title");
      title.textContent = r.station + " · " + fmt(r.rain_mm) + " mm";
      c.append(title);
      c.addEventListener("click", () => {
        if ($("pan").getAttribute("aria-pressed") !== "true") selectProvince(r.province);
      });
      marks.append(c);
    });
    $("atlas-map").querySelector(".province-label-layer").before(marks);
    makeLegend(["<500 mm", "500–<1,000", "1,000–<2,000", "2,000–<3,000", "≥3,000 mm"], rainColors, true);
    $("map-foot").textContent =
      "Each dot is a station with a rainfall total. Select a province to see the readings.";
  } else {
    makeLegend(labels, colors);
    $("map-foot").textContent = state.layer === "claims"
      ? "Mapped by the place named in the claim. The full collection also includes posts without a single Nepal province."
      : state.layer === "archive"
      ? "Multi-province records count in every province they touch. National totals count each record once."
      : "Select a province for local figures. Colours show counts within the selected period and hazard.";
  }
  terrainData = {
    selected: state.province,
    climate,
    noun,
    counts: Object.fromEntries(counts),
    colors: Object.fromEntries([...counts].map(([name, count]) => [name, color(count)])),
    stations: climate
      ? filtered.filter((s) => s.rain_mm !== null).map((s) => ({ ...s, color: rainColor(s.rain_mm) }))
      : [],
  };
  if (terrain && wantsTerrain) updateTerrain();
}
function inspectGauge(name) {
  pinnedGauge = name;
  $("terrain-gauge").value = name;
  terrain.locate(name);
  const station = terrainData.stations.find((s) => s.station === name);
  const height = terrain.stationElevation();
  $("gauge-reading").textContent = station
    ? station.station + " · " + fmt(station.rain_mm) + " mm rainfall in " + state.year +
      (Number.isFinite(height) ? " · approximately " + fmt(Math.round(height)) + " m elevation" : "")
    : "";
}
function updateTerrain() {
  terrain.update(terrainData);
  const available = terrainData.stations.filter((s) => belongs(s, state.province)).sort((a, b) =>
    a.station.localeCompare(b.station)
  );
  $("gauge-field").hidden = !terrainData.climate;
  if (!available.some((s) => s.station === pinnedGauge)) pinnedGauge = "";
  options(
    "terrain-gauge",
    [["", "Inspect a station"], ...available.map((s) => [s.station, s.station])],
    pinnedGauge,
  );
  inspectGauge(pinnedGauge);
}
function displayView(active) {
  $("terrain-stage").hidden = !active;
  $("flat-stage").hidden = active;
  $("terrain-tools").hidden = !active;
  $("pan").hidden = active;
  $("turn-left").hidden = !active;
  $("turn-right").hidden = !active;
  $("terrain-view").setAttribute("aria-pressed", String(wantsTerrain));
  $("flat-view").setAttribute("aria-pressed", String(!wantsTerrain));
}
function terrainFallback() {
  wantsTerrain = false;
  terrain?.dispose();
  terrain = null;
  terrainLoad = null;
  displayView(false);
  $("terrain-status").hidden = false;
  $("terrain-status").textContent =
    "3D terrain is unavailable in this browser session. The 2D map and evidence filters are available.";
  syncUrl();
}
async function switchView(on) {
  wantsTerrain = on;
  syncUrl();
  displayView(on && Boolean(terrain));
  $("terrain-status").hidden = true;
  if (!on) return;
  if (!terrain) {
    $("terrain-status").hidden = false;
    $("terrain-status").textContent = "Loading Nepal’s terrain…";
    terrainLoad ??= import("/atlas-assets/terrain/viewer.js")
      .then((module) =>
        module.createTerrain($("terrain-stage"), selectProvince, inspectGauge, terrainFallback)
      );
    try {
      terrain = await terrainLoad;
    } catch {
      terrainLoad = null;
      if (wantsTerrain) terrainFallback();
      return;
    }
  }
  if (!wantsTerrain) return;
  $("terrain-status").hidden = true;
  displayView(true);
  updateTerrain();
}
function fact(value, description) {
  const f = node("div", undefined, "fact");
  f.append(node("strong", value), node("span", description));
  $("facts").append(f);
}
function annual(rows) {
  return group(rows, yearKey, weight);
}
function peak(entries) {
  if (!entries.length) return null;
  const max = Math.max(...entries.map((e) => e[1]));
  if (!max) return null;
  return { label: entries.filter((e) => e[1] === max).map((e) => e[0]).join(" / "), max };
}
function chart(title, caption, entries, valueFmt = fmt) {
  const box = node("section", undefined, "chart");
  box.append(node("h3", title), node("p", caption));
  if (!entries.length) box.append(node("p", "No observations for this selection."));
  else {
    const list = node("ul", undefined, "bars");
    const top = Math.max(1, ...entries.map((e) => e[1]));
    entries.forEach(([label, value]) => {
      const row = node("li"), track = node("span", undefined, "track"), fill = node("i");
      fill.style.width = (100 * value / top) + "%";
      track.setAttribute("aria-hidden", "true");
      track.append(fill);
      row.append(node("span", label), track, node("b", valueFmt(value)));
      list.append(row);
    });
    box.append(list);
  }
  $("charts").append(box);
}
function record(title, meta, detail, links = []) {
  const item = node("article", undefined, "record");
  item.append(node("strong", title), node("small", meta));
  if (detail) item.append(node("span", detail));
  if (links.length) {
    const line = node("div");
    for (const [i, a] of links.entries()) {
      if (i) line.append(document.createTextNode(" · "));
      line.append(link(a[0], a[1]));
    }
    item.append(line);
  }
  return item;
}
function recordSection(title, note, linkText, url, items, makeItem) {
  $("records-title").textContent = title;
  $("records-note").textContent = note;
  $("records-link").textContent = linkText;
  $("records-link").href = url;
  $("records").replaceChildren(...items.slice(0, state.limit).map(makeItem));
  if (!items.length) $("records").append(node("p", "No records match these filters."));
  $("more").hidden = items.length <= state.limit;
  $("more").textContent = "Show more (" + fmt(Math.max(0, items.length - state.limit)) + " remaining)";
}
function renderImpact(local, acrossYears) {
  const n = sum(local, (r) => r.incidents), deaths = sum(local, (r) => r.deaths);
  const yrPeak = peak(annual(acrossYears));
  fact(
    state.metric === "deaths" ? fmt(n) : fmt(deaths),
    state.metric === "deaths"
      ? "verified and approved incident reports"
      : "reported deaths in those incidents",
  );
  if (yrPeak) {
    fact(
      yrPeak.label,
      fmt(yrPeak.max) + " " + units() + " · highest year in 2023–2025 for this area and hazard",
    );
  }
  const frequent = peak(group(local, (r) => r.hazard, (r) => r.incidents));
  if (frequent) {
    fact(
      frequent.label,
      fmt(frequent.max) + " incidents · most frequently recorded hazard in this selection",
    );
  }
  const hazards = group(local, (r) => r.hazard, weight);
  chart(
    "Hazards with the highest counts",
    readable(units()) + " · selected area and period · up to six hazards",
    hazards.slice(0, 6),
  );
  const yearTotals = new Map(annual(acrossYears));
  chart(
    "Year-by-year comparison",
    readable(units()) + " · selected area and hazard · all three years",
    [2023, 2024, 2025].map((y) => [y, yearTotals.get(String(y)) || 0]),
  );
  const byMonth = new Map();
  for (const r of local) {
    const total = byMonth.get(r.month) || { month: r.month, incidents: 0, deaths: 0 };
    total.incidents += r.incidents;
    total.deaths += r.deaths;
    byMonth.set(r.month, total);
  }
  const monsoon = sum(local.filter((r) => r.month >= 6 && r.month <= 9), (r) => r.incidents);
  recordSection(
    "When incidents were reported",
    fmt(monsoon) + " of " + fmt(n) + " incidents occurred from June through September. " +
      fmt(sum(local, (r) => r.with_death_count)) +
      " records include a death count. BIPAD snapshot retrieved " + atlas.retrieved + ".",
    "Download impact CSV",
    "/about/impact.csv",
    [...byMonth.values()].sort((a, b) => b[state.metric] - a[state.metric] || a.month - b.month),
    (r) =>
      record(
        months[r.month - 1],
        fmt(r.incidents) + " reported incidents · " + fmt(r.deaths) + " reported deaths",
      ),
  );
}
function archiveLink() {
  const params = new URLSearchParams({
    level: state.province ? "province" : "district",
    year: state.year || "all",
  });
  if (state.province) {
    params.set(
      "district",
      archive.districts.find((d) => d.province === state.province).name,
    );
  }
  if (state.hazard) params.set("type", state.hazard);
  return "/map?" + params;
}
function renderArchive(local, acrossYears) {
  const offMap = local.filter((r) => !r.provinces.length).length;
  fact(fmt(offMap), "records without a district placement in this selection");
  fact(
    fmt(local.filter((r) => r.date_source === "published_at").length),
    "records dated using a publication year",
  );
  chart(
    "Archive by hazard",
    readable(units()) + " in this selection",
    group(local, (r) => hazardName(r.hazard)),
  );
  chart(
    "Archive by year",
    "Selected area and hazard · all available years",
    annual(acrossYears).sort((a, b) => String(a[0]).localeCompare(String(b[0]))),
  );
  const sorted = [...local].sort((a, b) => (b.year || 0) - (a.year || 0) || a.title.localeCompare(b.title));
  recordSection(
    "Footage behind the map",
    "Records include the recorded place, date basis and available source footage.",
    "Open district archive ↗",
    archiveLink(),
    sorted,
    (r) => {
      const footage = state.metric === "videos"
        ? [r]
        : videos.filter((v) => v.event_id === r.event_id && belongs(v, state.province));
      const links = footage.filter((v) => v.video_url).map((v) => [v.channel || v.title, v.video_url]);
      const meta = [
        r.year || "Undated",
        r.date_source === "published_at" ? "publication-year fallback" : "",
        hazardName(r.hazard),
      ].filter(Boolean).join(" · ");
      return record(r.title, meta, r.districts.join(", ") || "District unspecified", links);
    },
  );
}
function renderClaims(local, baseLocal) {
  const misleading = baseLocal.filter((r) => r.verdict === "misleading").length;
  fact(
    fmt(misleading) + " of " + fmt(baseLocal.length),
    "posts labelled misleading across both verdicts in this area, year and hazard",
  );
  fact(
    fmt(new Set(local.map((r) => r.url)).size),
    "distinct published investigations behind the selected posts",
  );
  const descriptions = {
    geographical: "Wrong location",
    temporal: "Wrong time",
    recycled: "Reused footage",
    compilation: "Compilation",
    edited_audio: "Edited audio",
    cause: "Wrong cause",
    ai_generated: "AI-generated",
    ai_generated_reported: "Reported AI generation",
    out_of_context: "Out of context",
  };
  const tags = group(local.flatMap((r) => r.tags), (t) => descriptions[t] || readable(t));
  const reused = local.filter((r) => r.tags.includes("recycled") || r.tags.includes("temporal")).length;
  fact(fmt(reused), "selected posts tagged for reused footage or a wrong time");
  chart(
    "What fact-checkers identified",
    "Posts can carry more than one label. Supported posts carry no misinformation label.",
    tags,
  );
  chart(
    "Platforms in the collection",
    "Reviewed posts in the current selection",
    group(local, (r) => r.platform),
  );
  const off = group(local.filter((r) => !r.province), (r) => r.offMap).map(([k, n]) =>
    fmt(n) + " " + k.toLowerCase()
  ).join(", ");
  const known = local.filter((r) => r.postDate).length;
  const note = fmt(known) + " of " + fmt(local.length) + " posts have a documented original post date." +
    (off ? " Off the province map: " + off + "." : "");
  recordSection(
    "Claims and their evidence",
    note,
    "Check a video ↗",
    "/",
    [...local].sort((a, b) => b.date.localeCompare(a.date) || a.id.localeCompare(b.id)),
    (r) => {
      const links = [["Read investigation ↗", r.url]];
      if (r.reference) links.push(["Reference footage ↗", r.reference]);
      return record(
        r.title,
        [readable(r.verdict), r.platform, r.publisher, r.date].join(" · "),
        "Claimed place: " + r.location + ". " +
          (r.originLocation
            ? "Investigated footage location: " + r.originLocation + "."
            : "Footage location unresolved."),
        links,
      );
    },
  );
}
function renderClimate(local) {
  const reporting = local.filter((r) => r.rain_mm !== null).sort((a, b) => b.rain_mm - a.rain_mm);
  const highest = reporting[0], lowest = reporting.at(-1);
  $("main-value").textContent = highest ? fmt(highest.rain_mm) : "—";
  $("unit").textContent = "mm · wettest reporting station";
  if (highest) fact(highest.station, "highest seasonal total in the selected area");
  if (lowest) fact(fmt(lowest.rain_mm) + " mm", lowest.station + " · lowest reporting station");
  chart(
    "Wettest reporting stations",
    "June–September rainfall in millimetres · up to six stations",
    reporting.slice(0, 6).map((r) => [r.station, r.rain_mm]),
  );
  const norm = reporting.filter((r) => r.percent_normal !== null);
  chart(
    "Rainfall relative to normal",
    fmt(norm.length) + " stations with a published percentage · DHM thresholds",
    [
      ["Below 90%", norm.filter((r) => r.percent_normal < 90).length],
      ["90–110%", norm.filter((r) => r.percent_normal >= 90 && r.percent_normal <= 110).length],
      ["Above 110%", norm.filter((r) => r.percent_normal > 110).length],
    ],
  );
  recordSection(
    "Station observations",
    fmt(reporting.length) + " of " + fmt(local.length) +
      " listed stations reported a seasonal rainfall total for this selection.",
    "Download station CSV",
    "/about/rainfall.csv",
    [...reporting, ...local.filter((r) => r.rain_mm === null)],
    (r) =>
      record(
        r.station + " · " + r.province,
        r.rain_mm === null
          ? "Seasonal rainfall unavailable"
          : fmt(r.rain_mm) + " mm · June–September " + r.year,
        r.percent_normal === null
          ? "Station normal unavailable."
          : fmt(r.percent_normal) + "% of normal rainfall.",
      ),
  );
}
function render() {
  const byHazard = dataset().filter((r) => !state.hazard || r.hazard === state.hazard);
  const byVerdict = byHazard.filter((r) =>
    state.layer !== "claims" || state.metric === "all" || r.verdict === state.metric
  );
  const filtered = byVerdict.filter((r) => !state.year || yearKey(r) === state.year);
  const local = filtered.filter((r) => belongs(r, state.province));
  const acrossYears = byVerdict.filter((r) => belongs(r, state.province));
  drawMap(filtered);
  $("scope").textContent = (state.province || (state.layer === "claims" ? "Full collection" : "Nepal")) +
    " · " + (state.year ? readable(state.year) : state.layer === "impact" ? "2023–2025" : "All years");
  $("main-value").textContent = fmt(amount(local));
  $("unit").textContent = units();
  $("facts").replaceChildren();
  $("charts").replaceChildren();
  if (state.layer === "impact") renderImpact(local, acrossYears);
  else if (state.layer === "archive") renderArchive(local, acrossYears);
  else if (state.layer === "claims") {
    renderClaims(
      local,
      byHazard.filter((r) => belongs(r, state.province) && (!state.year || yearKey(r) === state.year)),
    );
  } else renderClimate(local);
  syncUrl();
}
function renderCoverage() {
  const hazard = $("coverage-hazard").value;
  const inWindow = (row) => row.year >= 2023 && row.year <= 2025;
  const reports = atlas.impact.filter((r) => r.hazard === readable(hazard) && inWindow(r));
  const dated = events.filter((r) => r.hazard === hazard && r.date_source === "event_date" && inWindow(r));
  const reviews = claims.filter((r) => r.hazard === hazard && inWindow(r));
  const areas = provinces.map((name) => ({
    name,
    incidents: sum(reports.filter((r) => belongs(r, name)), (r) => r.incidents),
    archived: dated.filter((r) => belongs(r, name)).length,
    reviewed: reviews.filter((r) => belongs(r, name)).length,
  })).sort((a, b) => b.incidents - a.incidents || a.name.localeCompare(b.name));
  const gaps = areas.filter((p) => p.incidents && !p.archived);
  $("coverage-finding").textContent = gaps.length
    ? gaps[0].name + " has " + fmt(gaps[0].incidents) + " reported " + hazard +
      " incidents in 2023–2025. Our archive has no " + hazard +
      " event placed there with a documented event date in those years."
    : "Every province with reported " + hazard +
      " incidents has a dated event in the archive for this period.";
  $("coverage-body").replaceChildren(...areas.map((p) => {
    const row = node("tr"), name = node("th", p.name);
    name.scope = "row";
    row.append(name, node("td", fmt(p.incidents)), node("td", fmt(p.archived)), node("td", fmt(p.reviewed)));
    return row;
  }));
}
async function init() {
  const [assets, response] = await Promise.all([window.DisasterMap.loadAssets(), fetch("/about/data")]);
  if (!response.ok) throw new Error("Atlas evidence unavailable");
  atlas = await response.json();
  archive = assets.data;
  districtProvince = new Map(archive.districts.map((d) => [d.name, d.province]));
  provinces = [...new Set(districtProvince.values())];
  const locations = (r) => [...new Set(r.districts.map((d) => districtProvince.get(d)).filter(Boolean))];
  events = archive.events.map((r) => ({ ...r, hazard: r.type, provinces: locations(r) }));
  const eventType = new Map(events.map((r) => [r.event_id, r.hazard]));
  videos = archive.videos.map((r) => ({
    ...r,
    title: r.video_title || r.raw_event_label,
    hazard: eventType.get(r.event_id),
    provinces: locations(r),
  }));
  claims = atlas.claims.map((r) => ({ ...r, year: r.date?.slice(0, 4) }));
  $("video-total").textContent = fmt(videos.length);
  $("event-total").textContent = fmt(events.length);
  $("claim-total").textContent = fmt(claims.length);
  $("workbench").hidden = false;
  $("load-state").hidden = true;
  map = window.DisasterMap.createMap($("atlas-map"), assets);
  $("terrain-view").addEventListener("click", () => switchView(true));
  $("flat-view").addEventListener("click", () => switchView(false));
  $("terrain-gauge").addEventListener("change", (e) => inspectGauge(e.target.value));
  $("turn-left").addEventListener("click", () => terrain.rotate(-Math.PI / 8));
  $("turn-right").addEventListener("click", () => terrain.rotate(Math.PI / 8));
  $("zoom-in").addEventListener("click", () => terrain && wantsTerrain ? terrain.zoom(1.25) : map.zoomIn());
  $("zoom-out").addEventListener("click", () => terrain && wantsTerrain ? terrain.zoom(.8) : map.zoomOut());
  $("pan").addEventListener("click", () => {
    const enabled = $("pan").getAttribute("aria-pressed") !== "true";
    $("pan").setAttribute("aria-pressed", String(enabled));
    map.setPanMode(enabled);
  });
  $("fit").addEventListener("click", () => {
    if (terrain && wantsTerrain) {
      terrain.fit();
      return;
    }
    map.resetZoom();
    map.setPanMode(false);
    $("pan").setAttribute("aria-pressed", "false");
  });
  const initial = Object.fromEntries(new URLSearchParams(location.search));
  configure(initial);
  render();
  if (initial.view === "terrain") switchView(true);
  $("coverage").hidden = false;
  renderCoverage();
  $("coverage-hazard").addEventListener("change", renderCoverage);
  $("layers").addEventListener("click", (e) => {
    const layer = e.target.closest("button")?.dataset.layer;
    if (!layer || layer === state.layer) return;
    configure({ layer, province: state.province });
    render();
  });
  for (const k of ["province", "year", "metric", "hazard"]) {
    $(k).addEventListener("change", () => {
      configure({ ...state, [k]: $(k).value });
      render();
    });
  }
  $("reset").addEventListener("click", () => {
    configure({ layer: state.layer });
    render();
  });
  $("more").addEventListener("click", () => {
    state.limit += 10;
    render();
  });
}
init().catch(() => {
  $("workbench").hidden = true;
  $("load-state").hidden = false;
  $("load-state").textContent = "The atlas could not load its local data.";
  const retry = node("button", "Retry");
  retry.addEventListener("click", () => location.reload());
  $("load-state").append(retry);
});
