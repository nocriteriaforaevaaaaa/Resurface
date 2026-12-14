// Python owns statue placement, pathfinding and first-touch accounting.
// This adapter gives the map convenient objects for interpolation and playback.
const Courtyard = (() => {
  const model = typeof module !== "undefined" ? require("./route-data.js") : templeWalkData;
  const { X, Y, runs, total } = model;
  function build(facing = "outer") {
    const { route, markers } = model.plans[facing];
    const cells = new Map();
    function cell(c, r) {
      const key = c + "," + r;
      if (!cells.has(key)) cells.set(key, { c, r, faces: [false, false, false, false] });
      return cells.get(key);
    }
    const stones = markers.map(marker => {
      const bank = cell(marker.c, marker.r);
      bank.faces[marker.face] = true;
      return { ...marker, cell: bank };
    });
    const touches = stones.slice().sort((a, b) => a.first - b.first);
    const leftTotals = [0];
    for (const touch of touches) leftTotals.push(leftTotals.at(-1) + Number(touch.hand === "left"));

    const points = route.map(([x, y]) => ({ x, y }));
    const path = [];
    let distance = 0;
    for (let i = 1; i < points.length; i++) {
      const a = points[i - 1], b = points[i];
      const midX = (a.x + b.x) / 2, midY = (a.y + b.y) / 2;
      const c = X.findIndex((x, col) => x <= midX && midX < X[col + 1]);
      const r = Y.findIndex((y, row) => y <= midY && midY < Y[row + 1]);
      const end = distance + Math.abs(b.x - a.x) + Math.abs(b.y - a.y);
      path.push({ a, b, start: distance, end, edge: { cell: cell(c, r) } });
      distance = end;
    }
    return { cells, stones, touches, leftTotals, path, distance, entry: points[0], exit: points.at(-1), facing };
  }
  function upperBound(items, value, key) {
    let lo = 0,
      hi = items.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (items[mid][key] <= value) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }
  function position(plan, at) {
    const s = plan.path[Math.min(plan.path.length - 1, upperBound(plan.path, at, "end"))];
    const t = Math.max(0, Math.min(1, (at - s.start) / (s.end - s.start)));
    const dx = (s.b.x - s.a.x) / (s.end - s.start),
      dy = (s.b.y - s.a.y) / (s.end - s.start);
    return { x: s.a.x + (s.b.x - s.a.x) * t, y: s.a.y + (s.b.y - s.a.y) * t, dx, dy, cell: s.edge.cell };
  }
  return { X, Y, runs, total, build, position, upperBound };
})();
if (typeof module !== "undefined" && module.exports) module.exports = Courtyard;
