(() => {
  const SVG_NS = "http://www.w3.org/2000/svg";
  const WIDTH = 860;
  const HEIGHT = 620;
  const PADDING = 18;
  const TYPE_VISUALS = {
    flood: { label: "Flood", short: "FL", color: "var(--type-flood)" },
    landslide: { label: "Landslide", short: "LS", color: "var(--type-landslide)" },
    fire: { label: "Fire", short: "FI", color: "var(--type-fire)" },
    earthquake: { label: "Earthquake", short: "EQ", color: "var(--type-earthquake)" },
    avalanche: { label: "Avalanche", short: "AV", color: "var(--type-avalanche)" },
    other: { label: "Other", short: "OT", color: "var(--type-other)" }
  };
  const SELECTION_STYLES = `
    .selection-overlay { fill: none; pointer-events: none; }
    .selection-halo, .selection-accent { fill: none; stroke-linejoin: round; stroke-linecap: round; vector-effect: non-scaling-stroke; pointer-events: none; }
    .selection-halo { stroke: var(--selection-halo); stroke-width: 3.5; }
    .selection-accent { stroke: var(--selection-accent); stroke-width: 2; }
  `;
  let mapSequence = 0;
  let locatorSequence = 0;
  let assetsPromise;

  const fetchJson = async (url) => {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Could not load ${url} (${response.status}).`);
    return response.json();
  };

  const loadAssets = () => {
    if (!assetsPromise) {
      assetsPromise = Promise.all([
        fetchJson("/disaster-map/data"),
        fetchJson("/disaster-map/boundaries?detail=display"),
        fetchJson("/disaster-map/name-mappings")
      ]).then(([data, geojson, nameMappings]) => ({ data, geojson, nameMappings }))
        .catch((error) => {
          assetsPromise = null;
          throw error;
        });
    }
    return assetsPromise;
  };

  const resolveDistricts = async (locationText, { allowProvince = false } = {}) => {
    if (typeof locationText !== "string" || !locationText.trim()) return null;
    const query = new URLSearchParams({ location: locationText });
    if (allowProvince) query.set("province", "true");
    return fetchJson(`/disaster-map/resolve?${query}`);
  };

  const formatDistrictProvinceLabel = (districts) => {
    const byProvince = new Map();
    (districts || []).forEach((district) => {
      if (!district?.name) return;
      const province = district.province || "Unknown";
      if (!byProvince.has(province)) byProvince.set(province, []);
      const names = byProvince.get(province);
      if (!names.includes(district.name)) names.push(district.name);
    });
    return Array.from(byProvince.entries())
      .map(([province, names]) => `${names.join(", ")} · ${String(province).endsWith("Province") ? province : `${province} Province`}`)
      .join(" · ");
  };

  const createSvg = (name, attributes = {}) => {
    const element = document.createElementNS(SVG_NS, name);
    Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, value));
    return element;
  };

  const polygonsFor = (geometry) => {
    if (geometry.type === "Polygon") return [geometry.coordinates];
    if (geometry.type === "MultiPolygon") return geometry.coordinates;
    return [];
  };

  const setupProjection = (features) => {
    const bounds = [Infinity, Infinity, -Infinity, -Infinity];
    features.forEach((feature) => {
      polygonsFor(feature.geometry).forEach((polygon) => {
        polygon.forEach((ring) => {
          ring.forEach(([longitude, latitude]) => {
            bounds[0] = Math.min(bounds[0], longitude);
            bounds[1] = Math.min(bounds[1], latitude);
            bounds[2] = Math.max(bounds[2], longitude);
            bounds[3] = Math.max(bounds[3], latitude);
          });
        });
      });
    });

    const [minLongitude, minLatitude, maxLongitude, maxLatitude] = bounds;
    const centerLatitude = (minLatitude + maxLatitude) / 2 * Math.PI / 180;
    const raw = ([longitude, latitude]) => [longitude * Math.cos(centerLatitude), -latitude];
    const first = raw([minLongitude, minLatitude]);
    const last = raw([maxLongitude, maxLatitude]);
    const minX = Math.min(first[0], last[0]);
    const maxX = Math.max(first[0], last[0]);
    const minY = Math.min(first[1], last[1]);
    const maxY = Math.max(first[1], last[1]);
    const scale = Math.min(
      (WIDTH - PADDING * 2) / (maxX - minX),
      (HEIGHT - PADDING * 2) / (maxY - minY)
    );
    const offsetX = (WIDTH - (maxX - minX) * scale) / 2;
    const offsetY = (HEIGHT - (maxY - minY) * scale) / 2;

    return ([longitude, latitude]) => {
      const [x, y] = raw([longitude, latitude]);
      return [offsetX + (x - minX) * scale, offsetY + (y - minY) * scale];
    };
  };

  const geometryPath = (geometry, project) => polygonsFor(geometry).map((polygon) =>
    polygon.map((ring) => ring.map((point, index) => {
      const [x, y] = project(point);
      return `${index ? "L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`;
    }).join(" ") + " Z").join(" ")
  ).join(" ");

  const geometryCenter = (geometry, project) => {
    const exterior = polygonsFor(geometry)
      .map((polygon) => polygon[0])
      .sort((a, b) => b.length - a.length)[0];
    const points = exterior.slice(0, -1);
    const center = points.reduce(
      (sum, point) => [sum[0] + point[0], sum[1] + point[1]],
      [0, 0]
    ).map((coordinate) => coordinate / points.length);
    return project(center);
  };

  const colorForCount = (count) => {
    if (count === 0) return "var(--map-count-0)";
    if (count === 1) return "var(--map-count-1)";
    if (count === 2) return "var(--map-count-2)";
    if (count <= 4) return "var(--map-count-3)";
    if (count <= 9) return "var(--map-count-4)";
    return "var(--map-count-5)";
  };

  const createMap = (svg, assets) => {
    const { data, geojson, nameMappings } = assets;
    if (data.districts.length !== 77 || geojson.features.length !== 77) {
      throw new Error(`Expected 77 districts; got ${data.districts.length} records and ${geojson.features.length} boundaries.`);
    }
    const geoToDataName = Object.fromEntries(
      Object.entries(nameMappings).map(([dataName, geoName]) => [geoName, dataName])
    );
    const project = setupProjection(geojson.features);
    const districts = geojson.features.map((feature) => {
      const name = geoToDataName[feature.properties.adm2_name] || feature.properties.adm2_name;
      const district = data.district_stats[name];
      if (!district) throw new Error(`No map data for boundary district "${feature.properties.adm2_name}".`);
      return {
        name,
        province: district.province,
        geometry: feature.geometry,
        path: geometryPath(feature.geometry, project),
        center: geometryCenter(feature.geometry, project)
      };
    });
    const provinceAreas = new Map();
    const provinceEdges = new Map();
    data.districts.forEach(({ name, province }) => {
      if (!provinceAreas.has(province)) {
        provinceAreas.set(province, { districts: [], path: "", borderPath: "", center: [0, 0] });
        provinceEdges.set(province, new Map());
      }
    });
    districts.forEach((district) => {
      const area = provinceAreas.get(district.province);
      area.districts.push(district);
      area.center[0] += district.center[0];
      area.center[1] += district.center[1];
      const edges = provinceEdges.get(district.province);
      polygonsFor(district.geometry).forEach((polygon) => {
        polygon.forEach((ring) => {
          for (let index = 0; index < ring.length - 1; index += 1) {
            const start = ring[index];
            const end = ring[index + 1];
            const startKey = JSON.stringify(start);
            const endKey = JSON.stringify(end);
            const key = startKey < endKey
              ? `${startKey}|${endKey}`
              : `${endKey}|${startKey}`;
            const edge = edges.get(key);
            if (edge) edge.count += 1;
            else edges.set(key, { start, end, count: 1 });
          }
        });
      });
    });
    provinceAreas.forEach((area, province) => {
      area.path = area.districts.map((district) => district.path).join(" ");
      area.center = area.center.map((coordinate) => coordinate / area.districts.length);
      area.borderPath = Array.from(provinceEdges.get(province).values())
        .filter((edge) => edge.count === 1)
        .map((edge) => {
          const [startX, startY] = project(edge.start);
          const [endX, endY] = project(edge.end);
          return `M${startX.toFixed(2)},${startY.toFixed(2)}L${endX.toFixed(2)},${endY.toFixed(2)}`;
        })
        .join(" ");
    });
    const mapId = `nepal-map-${++mapSequence}`;
    const baseView = { x: 0, y: 0, width: WIDTH, height: HEIGHT };
    let view = { ...baseView };
    let panMode = false;
    let activePointer = null;

    const updateView = (nextView) => {
      view = { ...nextView };
      view.width = Math.min(WIDTH, Math.max(WIDTH / 8, view.width));
      view.height = Math.min(HEIGHT, Math.max(HEIGHT / 8, view.height));
      view.x = Math.min(WIDTH - view.width, Math.max(0, view.x));
      view.y = Math.min(HEIGHT - view.height, Math.max(0, view.y));
      svg.setAttribute("viewBox", `${view.x} ${view.y} ${view.width} ${view.height}`);
      svg.classList.toggle("zoomed-in", WIDTH / view.width > 1.45);
    };

    const zoomBy = (factor) => {
      const width = view.width / factor;
      const height = view.height / factor;
      updateView({
        x: view.x + (view.width - width) / 2,
        y: view.y + (view.height - height) / 2,
        width,
        height
      });
    };

    const panBy = (horizontal, vertical) => {
      updateView({
        ...view,
        x: view.x + horizontal * view.width,
        y: view.y + vertical * view.height
      });
    };

    const typeFill = (type) => {
      const visual = TYPE_VISUALS[type];
      return visual ? `url(#${mapId}-type-${type})` : "url(#no-data-pattern)";
    };
    const fillForRegion = (count, type, viewMode, compact) => {
      if (compact) return "var(--map-compact-land)";
      if (viewMode === "type" && count > 0 && type) return typeFill(type);
      if (viewMode === "type" && count > 0) return "url(#no-data-pattern)";
      return colorForCount(count);
    };
    const mapTooltip = svg.closest(".map-wrap")?.querySelector(".map-tooltip");
    const hideMapTooltip = () => {
      if (!mapTooltip) return;
      mapTooltip.hidden = true;
      mapTooltip.setAttribute("aria-hidden", "true");
    };
    const appendClippedSelection = (defs, layer, strokeGeometry, clipGeometry, clipId) => {
      const clipPath = createSvg("clipPath", {
        id: clipId,
        clipPathUnits: "userSpaceOnUse"
      });
      clipPath.append(createSvg("path", { d: clipGeometry }));
      defs.append(clipPath);
      const overlay = createSvg("g", {
        class: "selection-overlay",
        "clip-path": `url(#${clipId})`
      });
      overlay.append(
        createSvg("path", { d: strokeGeometry, class: "selection-halo" }),
        createSvg("path", { d: strokeGeometry, class: "selection-accent" })
      );
      layer.append(overlay);
    };

    svg.setAttribute("tabindex", "0");
    svg.addEventListener("keydown", (event) => {
      const step = 0.12;
      if (event.key === "ArrowLeft") panBy(-step, 0);
      else if (event.key === "ArrowRight") panBy(step, 0);
      else if (event.key === "ArrowUp") panBy(0, -step);
      else if (event.key === "ArrowDown") panBy(0, step);
      else if (event.key === "+" || event.key === "=") zoomBy(1.5);
      else if (event.key === "-") zoomBy(1 / 1.5);
      else if (event.key === "0") updateView(baseView);
      else return;
      event.preventDefault();
    });
    svg.addEventListener("pointerdown", (event) => {
      if (!panMode || event.button !== 0) return;
      event.preventDefault();
      activePointer = {
        id: event.pointerId,
        x: event.clientX,
        y: event.clientY,
        view: { ...view }
      };
      svg.setPointerCapture(event.pointerId);
    });
    svg.addEventListener("pointermove", (event) => {
      if (!activePointer || activePointer.id !== event.pointerId) return;
      const bounds = svg.getBoundingClientRect();
      const deltaX = (event.clientX - activePointer.x) * activePointer.view.width / bounds.width;
      const deltaY = (event.clientY - activePointer.y) * activePointer.view.height / bounds.height;
      updateView({
        ...activePointer.view,
        x: activePointer.view.x - deltaX,
        y: activePointer.view.y - deltaY
      });
    });
    const stopPanning = (event) => {
      if (!activePointer || activePointer.id !== event.pointerId) return;
      activePointer = null;
      if (svg.hasPointerCapture(event.pointerId)) svg.releasePointerCapture(event.pointerId);
    };
    svg.addEventListener("pointerup", stopPanning);
    svg.addEventListener("pointercancel", stopPanning);

    const render = ({
        countFor = () => 0,
        typeFor = () => null,
        countForProvince = () => 0,
        typeForProvince = () => null,
        provinceFill,
        provinceLabel = (name, count) => `${name} · ${count}`,
        selectedDistricts = [],
        selectedProvince = null,
        viewMode = "count",
        level = "district",
        interactive = true,
        compact = false,
        onSelect = () => {},
        onSelectProvince = () => {},
        tooltipForDistrict = () => null,
        tooltipForProvince = () => null,
        titleForDistrict = (name, count) => `${name}: ${count} ${count === 1 ? "event" : "events"}`,
        titleForProvince = (name, count) => `${name} Province: ${count} events`,
        ariaLabel = "Interactive map of Nepal’s 77 districts."
      } = {}) => {
        hideMapTooltip();
        svg.replaceChildren();
        updateView(view);
        let selectionSequence = 0;
        const mapWidth = svg.getBoundingClientRect().width || WIDTH;
        const provinceLabelSize = Math.min(24, Math.max(10, 9 * WIDTH / mapWidth));
        svg.setAttribute("role", compact ? "img" : "group");
        svg.setAttribute("aria-label", ariaLabel);

        const description = createSvg("desc");
        description.textContent = ariaLabel;
        const defs = createSvg("defs");
        const noData = createSvg("pattern", {
          id: "no-data-pattern",
          width: "7",
          height: "7",
          patternUnits: "userSpaceOnUse",
          patternTransform: "rotate(135)"
        });
        noData.append(createSvg("rect", { width: "7", height: "7", fill: "var(--map-no-data)" }));
        noData.append(createSvg("line", {
          x1: "0", y1: "0", x2: "0", y2: "7", stroke: "var(--map-no-data-stripe)", "stroke-width": "1.5"
        }));
        defs.append(noData);
        Object.entries(TYPE_VISUALS).forEach(([type, visual]) => {
          const pattern = createSvg("pattern", {
            id: `${mapId}-type-${type}`,
            width: "8",
            height: "8",
            patternUnits: "userSpaceOnUse"
          });
          pattern.append(createSvg("rect", { width: "8", height: "8", fill: visual.color }));
          const mark = type === "flood"
            ? createSvg("path", { d: "M0 2 Q2 0 4 2 T8 2 M0 6 Q2 4 4 6 T8 6", fill: "none", stroke: "var(--map-type-pattern-mark)", "stroke-width": "1" })
            : type === "landslide"
              ? createSvg("path", { d: "M-2 8 L8 -2 M2 10 L10 2", fill: "none", stroke: "var(--map-type-pattern-mark)", "stroke-width": "1.3" })
              : type === "fire"
                ? createSvg("path", { d: "M0 0 L8 8 M8 0 L0 8", fill: "none", stroke: "var(--map-type-pattern-mark)", "stroke-width": "1" })
                : type === "earthquake"
                  ? createSvg("circle", { cx: "2", cy: "2", r: "1.2", fill: "var(--map-type-pattern-mark)" })
                  : type === "avalanche"
                    ? createSvg("path", { d: "M0 2 H8 M0 6 H8", fill: "none", stroke: "var(--map-type-pattern-mark)", "stroke-width": "1" })
                    : createSvg("path", { d: "M4 1 L7 4 L4 7 L1 4 Z", fill: "none", stroke: "var(--map-type-pattern-mark)", "stroke-width": "1" });
          pattern.append(mark);
          defs.append(pattern);
        });
        const style = createSvg("style");
        style.textContent = `
          .district-shape, .province-shape { stroke: none; transition: fill 200ms ease, opacity 200ms ease; }
          .district-shape.dimmed, .province-shape.dimmed { opacity: .55; }
          .country-backdrop { filter: drop-shadow(0 1.5px 3px var(--map-country-shadow)); pointer-events: none; }
          .country-backdrop-shape { fill: var(--map-background); stroke: none; }
          .district-border { fill: none; stroke: var(--map-district-border); stroke-width: .65; stroke-linejoin: round; vector-effect: non-scaling-stroke; pointer-events: none; }
          .map-hover-group { pointer-events: none; }
          .map-hover-line { visibility: hidden; opacity: 0; fill: none; stroke-linejoin: round; stroke-linecap: round; vector-effect: non-scaling-stroke; pointer-events: none; transition: opacity 180ms ease; }
          .map-hover-halo { stroke: var(--map-hover-halo); stroke-width: 3.5; }
          .map-hover-accent { stroke: var(--map-hover-accent); stroke-width: 1.5; }
          .map-region-hit { fill: transparent; stroke: none; pointer-events: all; cursor: ${panMode ? "grab" : interactive ? "pointer" : "default"}; }
          .map-hover-group:hover .map-hover-line, .map-hover-group:focus-within .map-hover-line { visibility: visible; opacity: 1; }
          ${SELECTION_STYLES}
          .province-outline { fill: none; stroke: var(--map-province-outline); stroke-width: 1.7; stroke-linejoin: round; stroke-linecap: round; vector-effect: non-scaling-stroke; pointer-events: none; }
          .province-label { fill: var(--map-province-label, var(--map-label)); font: 500 11px/1 ui-sans-serif, system-ui, sans-serif; letter-spacing: 1.1px; opacity: .72; text-anchor: middle; text-transform: uppercase; paint-order: stroke; stroke: var(--map-background); stroke-width: 3.5px; stroke-linejoin: round; pointer-events: none; transition: opacity 180ms ease; }
          .zoomed-in .province-label { opacity: 0; }
          .pan-active { cursor: grabbing; touch-action: none; }
          .pan-active .map-region-hit { cursor: grabbing; }
          .district-label { pointer-events: none; fill: var(--map-label); font: 650 10px/1 ui-sans-serif, system-ui, sans-serif; text-anchor: middle; dominant-baseline: central; paint-order: stroke; stroke: var(--map-label-halo); stroke-width: 2.6px; stroke-linejoin: round; }
          .district-label.dark { fill: var(--map-label-on-dark); stroke: var(--map-label-dark-halo); }
          .district-label.type-view { fill: var(--map-label-type); stroke: var(--map-label-dark-halo); }
          .map-region-hit:focus-visible { outline: none; }
        `;
        const countryBackdropLayer = createSvg("g", { class: "country-backdrop", "aria-hidden": "true" });
        const districtFillLayer = createSvg("g", { class: "district-fill-layer" });
        const districtBorderLayer = createSvg("g", { class: "district-border-layer" });
        const hoverLayer = createSvg("g", { class: "map-hover-layer" });
        const selectionLayer = createSvg("g", { class: "selection-layer", "aria-hidden": "true" });
        const provinceOutlineLayer = createSvg("g", { class: "province-outline-layer" });
        const districtLabelLayer = createSvg("g", { class: "district-label-layer" });
        const provinceLabelLayer = createSvg("g", { class: "province-label-layer" });
        svg.append(
          description,
          defs,
          style,
          countryBackdropLayer,
          districtFillLayer,
          districtBorderLayer,
          hoverLayer,
          selectionLayer,
          provinceOutlineLayer,
          districtLabelLayer,
          provinceLabelLayer
        );
        countryBackdropLayer.append(createSvg("path", {
          d: districts.map((district) => district.path).join(" "),
          class: "country-backdrop-shape"
        }));

        const selected = new Set(selectedDistricts);
        const addClipPath = (clipGeometry) => {
          const id = `${mapId}-clip-${selectionSequence++}`;
          const clipPath = createSvg("clipPath", {
            id,
            clipPathUnits: "userSpaceOnUse"
          });
          clipPath.append(createSvg("path", { d: clipGeometry }));
          defs.append(clipPath);
          return id;
        };
        const setTooltipContent = (content) => {
          if (!mapTooltip || !content) return;
          mapTooltip.replaceChildren();
          const title = document.createElement("strong");
          title.className = "tooltip-title";
          title.textContent = content.title;
          const count = document.createElement("span");
          count.className = "tooltip-count";
          count.textContent = `${content.count} ${content.noun}`;
          mapTooltip.append(title, count);
          if (content.types.length) {
            const stack = document.createElement("span");
            stack.className = "tooltip-stack";
            stack.setAttribute("aria-hidden", "true");
            const labels = document.createElement("div");
            labels.className = "tooltip-types";
            content.types.forEach((item) => {
              const segment = document.createElement("span");
              segment.className = "tooltip-segment";
              segment.style.flexGrow = String(item.count);
              segment.style.backgroundColor = `var(--type-${item.type})`;
              stack.append(segment);
              const label = document.createElement("span");
              label.className = "tooltip-type";
              const dot = document.createElement("span");
              dot.className = "tooltip-type-dot";
              dot.style.backgroundColor = `var(--type-${item.type})`;
              dot.setAttribute("aria-hidden", "true");
              label.append(dot, document.createTextNode(`${item.label} ${item.count}`));
              labels.append(label);
            });
            mapTooltip.append(stack, labels);
          }
          mapTooltip.hidden = false;
          mapTooltip.setAttribute("aria-hidden", "false");
        };
        const positionTooltip = (hit, event) => {
          if (!mapTooltip || mapTooltip.hidden) return;
          const bounds = mapTooltip.parentElement.getBoundingClientRect();
          const hitBounds = hit.getBoundingClientRect();
          const x = event ? event.clientX - bounds.left : hitBounds.left + hitBounds.width / 2 - bounds.left;
          const y = event ? event.clientY - bounds.top : hitBounds.top + hitBounds.height / 2 - bounds.top;
          const width = mapTooltip.offsetWidth;
          const height = mapTooltip.offsetHeight;
          const showBelow = y < height + 18;
          const left = Math.min(Math.max(8, x - width / 2), bounds.width - width - 8);
          const top = showBelow
            ? Math.min(bounds.height - height - 8, y + 14)
            : Math.max(8, y - height - 14);
          mapTooltip.dataset.side = showBelow ? "bottom" : "top";
          mapTooltip.style.left = `${left}px`;
          mapTooltip.style.top = `${top}px`;
        };
        const addTooltipListeners = (hit, content) => {
          if (!mapTooltip || !content) return;
          hit.addEventListener("pointerenter", (event) => {
            setTooltipContent(content);
            positionTooltip(hit, event);
          });
          hit.addEventListener("pointermove", (event) => positionTooltip(hit, event));
          hit.addEventListener("pointerleave", () => {
            if (document.activeElement !== hit) hideMapTooltip();
          });
          hit.addEventListener("focus", () => {
            setTooltipContent(content);
            hit.setAttribute("aria-describedby", mapTooltip.id);
            positionTooltip(hit, null);
          });
          hit.addEventListener("blur", () => {
            hit.removeAttribute("aria-describedby");
            hideMapTooltip();
          });
        };
        const addHoverGroup = (strokeGeometry, clipGeometry, label, isSelected, onClick, onKeydown, tooltipContent) => {
          const clipId = addClipPath(clipGeometry);
          const group = createSvg("g", { class: "map-hover-group" });
          group.append(
            createSvg("path", {
              d: strokeGeometry,
              class: "map-hover-line map-hover-halo",
              "clip-path": `url(#${clipId})`
            }),
            createSvg("path", {
              d: strokeGeometry,
              class: "map-hover-line map-hover-accent",
              "clip-path": `url(#${clipId})`
            })
          );
          const hit = createSvg("path", {
            d: clipGeometry,
            class: "map-region-hit",
            fill: "transparent",
            "pointer-events": "all",
            tabindex: interactive ? "0" : "-1",
            role: interactive ? "button" : "presentation",
            "aria-label": label
          });
          if (interactive) {
            hit.setAttribute("aria-pressed", String(isSelected));
            hit.addEventListener("click", onClick);
            hit.addEventListener("keydown", onKeydown);
            addTooltipListeners(hit, tooltipContent);
          } else {
            hit.removeAttribute("tabindex");
            hit.removeAttribute("role");
            hit.removeAttribute("aria-label");
          }
          group.append(hit);
          hoverLayer.append(group);
        };
        const addSelectionOverlay = (strokeGeometry, clipGeometry) =>
          appendClippedSelection(
            defs,
            selectionLayer,
            strokeGeometry,
            clipGeometry,
            `${mapId}-clip-${selectionSequence++}`
          );
        if (level === "province") {
          provinceAreas.forEach((area, province) => {
            const count = Math.max(0, Number(countForProvince(province)) || 0);
            const type = typeForProvince(province);
            const isSelected = selectedProvince === province;
            const hasSelection = Boolean(selectedProvince);
            const path = createSvg("path", {
              d: area.path,
              fill: provinceFill ? provinceFill(province, count) : fillForRegion(count, type, viewMode, compact),
              class: `province-shape${hasSelection && !isSelected ? " dimmed" : ""}`,
              "data-province": province
            });
            districtFillLayer.append(path);
            if (interactive) {
              const label = titleForProvince(province, count, type);
              addHoverGroup(
                area.borderPath,
                area.path,
                label,
                isSelected,
                () => {
                  if (!panMode) onSelectProvince(province);
                },
                (event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    if (!panMode) onSelectProvince(province);
                  }
                },
                tooltipForProvince(province, count, type)
              );
            }
            if (isSelected) addSelectionOverlay(area.borderPath, area.path);
          });
        } else {
          districts.forEach((district) => {
            const count = Math.max(0, Number(countFor(district.name)) || 0);
            const type = typeFor(district.name);
            const isSelected = selected.has(district.name);
            const hasSelection = selected.size > 0;
            const path = createSvg("path", {
              d: district.path,
              fill: fillForRegion(count, type, viewMode, compact),
              class: `district-shape${hasSelection && !isSelected ? " dimmed" : ""}`,
              "data-district": district.name,
              "data-province": district.province
            });
            districtFillLayer.append(path);
            districtBorderLayer.append(createSvg("path", {
              d: district.path,
              class: "district-border"
            }));
            if (interactive) {
              addHoverGroup(
                district.path,
                district.path,
                titleForDistrict(district.name, count, type, district.province),
                isSelected,
                () => {
                  if (!panMode) onSelect(district.name);
                },
                (event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    if (!panMode) onSelect(district.name);
                  }
                },
                tooltipForDistrict(district.name, count, type, district.province)
              );
            }
            if (isSelected) addSelectionOverlay(district.path, district.path);

            if (!compact) {
              const [x, y] = district.center;
              const label = createSvg("text", {
                x: x.toFixed(1),
                y: y.toFixed(1),
                class: `district-label${viewMode === "type" ? " type-view" : count >= 5 ? " dark" : ""}`,
                "aria-hidden": "true"
              });
              label.textContent = String(count);
              districtLabelLayer.append(label);
            }
          });
        }

        provinceAreas.forEach((area, province) => {
          provinceOutlineLayer.append(createSvg("path", {
            d: area.borderPath,
            class: "province-outline",
            "data-province-outline": province
          }));
          if (!compact) {
            const label = createSvg("text", {
              x: area.center[0].toFixed(1),
              y: (area.center[1] - 8).toFixed(1),
              class: "province-label",
              "aria-hidden": "true"
            });
            label.style.fontSize = `${provinceLabelSize}px`;
            label.textContent = level === "province"
              ? provinceLabel(province, Math.max(0, Number(countForProvince(province)) || 0))
              : province;
            provinceLabelLayer.append(label);
          }
        });
    };

    const createLocator = ({ districtNames, confidence = "high" } = {}) => {
      const selectedNames = Array.from(new Set(districtNames || []));
      const targets = selectedNames
        .map((name) => districts.find((district) => district.name === name))
        .filter(Boolean);
      if (!targets.length || targets.length !== selectedNames.length) {
        throw new Error("The locator requires one or more known district names.");
      }

      const locatorId = `${mapId}-locator-${++locatorSequence}`;
      const safeConfidence = ["high", "medium", "low"].includes(confidence) ? confidence : "low";
      const lowConfidence = safeConfidence === "low";
      const root = document.createElement("div");
      root.className = "locator-visual";
      root.setAttribute("role", "group");
      root.setAttribute("aria-label", `Nepal locator map highlighting ${formatDistrictProvinceLabel(targets)}.`);

      const overviewPanel = document.createElement("div");
      overviewPanel.className = "locator-panel locator-overview-panel";
      const overviewHeading = document.createElement("span");
      overviewHeading.className = "locator-panel-heading";
      overviewHeading.textContent = "Nepal overview";
      const overview = createSvg("svg", {
        class: "original-location-map locator-map locator-overview",
        viewBox: `0 0 ${WIDTH} ${HEIGHT}`,
        role: "img",
        "aria-label": `Overview of Nepal. Highlighted: ${formatDistrictProvinceLabel(targets)}.`
      });
      overviewPanel.append(overviewHeading, overview);

      const overviewCaption = document.createElement("p");
      overviewCaption.className = "locator-overview-caption";
      overviewCaption.textContent = formatDistrictProvinceLabel(targets);
      overviewPanel.append(overviewCaption);

      const renderLocatorMap = (mapSvg) => {
        const defs = createSvg("defs");
        const style = createSvg("style");
        style.textContent = `
          .locator-district { fill: var(--map-locator-context, var(--map-compact-land)); stroke: none; }
          .locator-district.context { opacity: .38; filter: saturate(.25); }
          .locator-district.target { fill: var(--map-locator-target, #fff0a8); opacity: 1; filter: none; }
          .locator-district-border { fill: none; stroke: var(--map-district-border); stroke-width: .7; vector-effect: non-scaling-stroke; pointer-events: none; }
          .locator-glow { fill: none; stroke: var(--selection-accent); stroke-width: 6; opacity: .38; vector-effect: non-scaling-stroke; pointer-events: none; }
          .locator-glow.low-confidence { opacity: .16; }
          .locator-pulse { fill: none; stroke: var(--selection-accent); stroke-width: 2; opacity: .7; vector-effect: non-scaling-stroke; pointer-events: none; animation: locator-pulse 1.1s ease-out 2 both; }
          @keyframes locator-pulse { 0% { opacity: .68; stroke-width: 1.5; } 100% { opacity: 0; stroke-width: 6; } }
          .locator-province-outline { fill: none; stroke: var(--map-province-outline); stroke-width: 1.5; stroke-linejoin: round; stroke-linecap: round; opacity: .48; vector-effect: non-scaling-stroke; pointer-events: none; }
          .locator-district-label { fill: var(--map-locator-label, var(--map-label)); font: 750 22px/1 ui-sans-serif, system-ui, sans-serif; text-anchor: middle; dominant-baseline: central; paint-order: stroke; stroke: var(--map-locator-halo, var(--map-background)); stroke-width: 4px; stroke-linejoin: round; pointer-events: none; }
          @media (prefers-reduced-motion: reduce) { .locator-pulse { animation: none; display: none; } }
          ${SELECTION_STYLES}
        `;
        const fills = createSvg("g", { class: "locator-fill-layer" });
        const borders = createSvg("g", { class: "locator-district-border-layer" });
        const glows = createSvg("g", { class: "locator-glow-layer", "aria-hidden": "true" });
        const pulses = createSvg("g", { class: "locator-pulse-layer", "aria-hidden": "true" });
        const selections = createSvg("g", { class: "locator-selection-layer", "aria-hidden": "true" });
        const outlines = createSvg("g", { class: "locator-province-outline-layer" });
        const labels = createSvg("g", { class: "locator-label-layer", "aria-hidden": "true" });
        const description = createSvg("desc");
        description.textContent = mapSvg.getAttribute("aria-label") || "";
        mapSvg.replaceChildren(description, defs, style, fills, borders, glows, pulses, selections, outlines, labels);

        districts.forEach((district) => {
          const isTarget = selectedNames.includes(district.name);
          fills.append(createSvg("path", {
            d: district.path,
            class: `locator-district ${isTarget ? "target" : "context"}`,
            "data-district": district.name
          }));
          borders.append(createSvg("path", {
            d: district.path,
            class: "locator-district-border"
          }));
          if (isTarget) {
            const clipId = `${locatorId}-overview-clip-${district.name.replace(/[^a-z0-9]+/gi, "-")}`;
            const glowId = `${clipId}-glow`;
            const filter = createSvg("filter", {
              id: glowId,
              x: "-35%",
              y: "-35%",
              width: "170%",
              height: "170%"
            });
            filter.append(createSvg("feGaussianBlur", { stdDeviation: lowConfidence ? "1.5" : "3.5" }));
            defs.append(filter);
            glows.append(createSvg("path", {
              d: district.path,
              class: `locator-glow${lowConfidence ? " low-confidence" : ""}`,
              filter: `url(#${glowId})`,
              "clip-path": `url(#${clipId})`
            }));
            const clipPath = createSvg("clipPath", { id: clipId, clipPathUnits: "userSpaceOnUse" });
            clipPath.append(createSvg("path", { d: district.path }));
            defs.append(clipPath);
            if (!lowConfidence) {
              pulses.append(createSvg("path", {
                d: district.path,
                class: "locator-pulse",
                "clip-path": `url(#${clipId})`
              }));
            }
            appendClippedSelection(
              defs,
              selections,
              district.path,
              district.path,
              `${clipId}-selection`
            );
            if (targets.length === 1) {
              const label = createSvg("text", {
                x: district.center[0].toFixed(1),
                y: district.center[1].toFixed(1),
                class: "locator-district-label"
              });
              label.textContent = district.name;
              labels.append(label);
            }
          }
        });

        provinceAreas.forEach((area) => {
          outlines.append(createSvg("path", {
            d: area.borderPath,
            class: "locator-province-outline"
          }));
        });
      };

      renderLocatorMap(overview);
      root.append(overviewPanel);
      return root;
    };

    // Claimed place vs. where the footage is really from, on one map of Nepal.
    const createComparisonLocator = ({
      footageNames = [],
      claimedNames = [],
      footageLabel = "Footage is from",
      claimedLabel = "Caption says",
      claimedSummary = null,
      footageSummary = null,
      contradicted = false
    } = {}) => {
      const known = (names) => Array.from(new Set(names || []))
        .map((name) => districts.find((district) => district.name === name))
        .filter(Boolean);
      const footage = known(footageNames);
      const claimed = known(claimedNames);
      if (!footage.length && !claimed.length) {
        throw new Error("The comparison map needs at least one known district.");
      }
      const footageSet = new Set(footage.map((district) => district.name));
      const claimedSet = new Set(claimed.map((district) => district.name));
      const id = `${mapId}-compare-${++locatorSequence}`;

      // Fit the viewBox to Nepal itself so the country fills the panel.
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      districts.forEach((district) => {
        polygonsFor(district.geometry).forEach((polygon) => polygon.forEach((ring) => ring.forEach((point) => {
          const [x, y] = project(point);
          minX = Math.min(minX, x); maxX = Math.max(maxX, x);
          minY = Math.min(minY, y); maxY = Math.max(maxY, y);
        })));
      });
      const pad = 14;
      const view = [minX - pad, minY - pad, maxX - minX + pad * 2, maxY - minY + pad * 2];

      const root = document.createElement("div");
      root.className = "compare-map";
      const svg = createSvg("svg", {
        class: "compare-map-svg",
        viewBox: view.map((value) => value.toFixed(1)).join(" "),
        role: "img",
        "aria-label": [
          claimed.length ? `${claimedLabel}: ${formatDistrictProvinceLabel(claimed)}.` : "",
          footage.length ? `${footageLabel}: ${formatDistrictProvinceLabel(footage)}.` : ""
        ].filter(Boolean).join(" ")
      });
      const defs = createSvg("defs");
      const hatch = createSvg("pattern", {
        id: `${id}-hatch`, patternUnits: "userSpaceOnUse", width: "7", height: "7",
        patternTransform: "rotate(45)"
      });
      hatch.append(createSvg("rect", { width: "7", height: "7", class: "compare-hatch-bg" }));
      hatch.append(createSvg("line", { x1: "0", y1: "0", x2: "0", y2: "7", class: "compare-hatch-line" }));
      defs.append(hatch);
      const style = createSvg("style");
      style.textContent = `
        .compare-district { stroke: var(--compare-district-border, #fff); stroke-width: .6; vector-effect: non-scaling-stroke; }
        .compare-district.context { fill: var(--compare-land, #e9ece8); }
        .compare-district.footage { fill: var(--compare-footage, #1f7a66); }
        .compare-district.claimed { fill: url(#${id}-hatch); }
        .compare-hatch-bg { fill: var(--compare-claimed-bg, #f6d9d3); }
        .compare-hatch-line { stroke: var(--compare-claimed, #b3382c); stroke-width: 3; }
        .compare-outline { fill: none; stroke-width: 2.2; vector-effect: non-scaling-stroke; stroke-linejoin: round; }
        .compare-outline.footage { stroke: var(--compare-footage-edge, #0f4f41); }
        .compare-outline.claimed { stroke: var(--compare-claimed, #b3382c); stroke-dasharray: 5 3; }
        .compare-province { fill: none; stroke: var(--compare-province, #7d8a86); stroke-width: 1.1; vector-effect: non-scaling-stroke; opacity: .75; }
        .compare-province-label { fill: var(--compare-province-label, #6d7975); font: 650 17px/1 ui-sans-serif, system-ui, sans-serif; letter-spacing: .06em; text-transform: uppercase; text-anchor: middle; paint-order: stroke; stroke: var(--compare-halo, rgba(255,255,255,.85)); stroke-width: 4px; }
        .compare-tag rect { rx: 5; }
        .compare-tag text { font: 700 23px/1 ui-sans-serif, system-ui, sans-serif; fill: #fff; dominant-baseline: central; }
        .compare-tag.footage rect { fill: var(--compare-footage-edge, #0f4f41); }
        .compare-tag.claimed rect { fill: var(--compare-claimed, #b3382c); }
        .compare-tag line { stroke-width: 2.4; }
        .compare-tag.footage line { stroke: var(--compare-footage-edge, #0f4f41); }
        .compare-tag.claimed line { stroke: var(--compare-claimed, #b3382c); }
      `;
      const fills = createSvg("g");
      const provinces = createSvg("g");
      const outlines = createSvg("g");
      const labels = createSvg("g", { "aria-hidden": "true" });
      svg.append(defs, style, fills, provinces, outlines, labels);

      districts.forEach((district) => {
        const kind = footageSet.has(district.name) ? "footage" : claimedSet.has(district.name) ? "claimed" : "context";
        fills.append(createSvg("path", { d: district.path, class: `compare-district ${kind}`, "data-district": district.name }));
        // A district in both sets keeps the footage fill and gains the claimed hatch outline.
      });
      provinceAreas.forEach((area, province) => {
        provinces.append(createSvg("path", { d: area.borderPath, class: "compare-province" }));
        const label = createSvg("text", {
          x: area.center[0].toFixed(1), y: area.center[1].toFixed(1), class: "compare-province-label"
        });
        label.textContent = province;
        labels.append(label);
      });
      claimed.forEach((district) => outlines.append(createSvg("path", { d: district.path, class: "compare-outline claimed" })));
      footage.forEach((district) => outlines.append(createSvg("path", { d: district.path, class: "compare-outline footage" })));

      // A labelled tag above each highlighted area, with a short leader line.
      const centroid = (items) => [
        items.reduce((sum, item) => sum + item.center[0], 0) / items.length,
        items.reduce((sum, item) => sum + item.center[1], 0) / items.length
      ];
      const tags = [];
      if (claimed.length) tags.push({ kind: "claimed", text: claimedLabel, at: centroid(claimed) });
      if (footage.length) tags.push({ kind: "footage", text: footageLabel, at: centroid(footage) });
      const tagHeight = 36;
      const placed = [];
      tags.forEach((tag) => {
        const width = tag.text.length * 13 + 26;
        let x = Math.min(Math.max(tag.at[0] - width / 2, view[0] + 4), view[0] + view[2] - width - 4);
        let y = Math.max(tag.at[1] - 80, view[1] + 4);
        // Keep the two tags from overlapping.
        placed.forEach((other) => {
          if (x < other.x + other.width && other.x < x + width && Math.abs(y - other.y) < tagHeight + 6) {
            y = other.y + tagHeight + 8;
          }
        });
        placed.push({ x, y, width });
        const group = createSvg("g", { class: `compare-tag ${tag.kind}` });
        group.append(createSvg("line", {
          x1: tag.at[0].toFixed(1), y1: tag.at[1].toFixed(1),
          x2: (x + width / 2).toFixed(1), y2: (y + tagHeight).toFixed(1)
        }));
        group.append(createSvg("rect", { x: x.toFixed(1), y: y.toFixed(1), width: width.toFixed(1), height: tagHeight }));
        const text = createSvg("text", { x: (x + 13).toFixed(1), y: (y + tagHeight / 2).toFixed(1) });
        text.textContent = tag.text;
        group.append(text);
        labels.append(group);
      });

      root.append(svg);
      const legend = document.createElement("ul");
      legend.className = "compare-legend";
      const legendItem = (kind, label, places) => {
        const item = document.createElement("li");
        const swatch = document.createElement("span");
        swatch.className = `compare-swatch ${kind}`;
        const text = document.createElement("span");
        const strong = document.createElement("strong");
        strong.textContent = label;
        text.append(strong, document.createTextNode(` ${places}`));
        item.append(swatch, text);
        legend.append(item);
      };
      if (claimed.length) legendItem("claimed", `${claimedLabel}:`, claimedSummary || formatDistrictProvinceLabel(claimed));
      if (footage.length) legendItem("footage", `${footageLabel}:`, footageSummary || formatDistrictProvinceLabel(footage));
      root.append(legend);
      if (contradicted) root.dataset.contradicted = "true";
      return root;
    };

    return {
      render,
      createLocator,
      createComparisonLocator,
      project,
      zoomIn: () => zoomBy(1.5),
      zoomOut: () => zoomBy(1 / 1.5),
      resetZoom: () => updateView(baseView),
      setPanMode: (enabled) => {
        panMode = Boolean(enabled);
        svg.classList.toggle("pan-active", panMode);
      }
    };
  };

  window.DisasterMap = {
    loadAssets,
    resolveDistricts,
    formatDistrictProvinceLabel,
    createMap,
    createLocator: (assets, options) => {
      const emptySvg = createSvg("svg");
      return createMap(emptySvg, assets).createLocator(options);
    },
    createComparisonLocator: (assets, options) => {
      const emptySvg = createSvg("svg");
      return createMap(emptySvg, assets).createComparisonLocator(options);
    },
    typeVisuals: TYPE_VISUALS
  };
})();
