const assert = require("node:assert/strict");
const { X, Y, runs, build } = require("./plan.js");
const equal = (a, b) => Math.abs(a - b) < 1e-7;
for (const facing of ["outer", "inner"]) {
  const p = build(facing);
  const walls = runs.map(([c, r, ec, er]) => [X[c], Y[r], X[ec], Y[er]]);
  walls.push([82, 299, 1438, 299], [1438, 299, 1438, 1541], [60, 1541, 1438, 1541]);
  const first = new Map();
  const bothHands = new Map();
  let prev = p.entry;
  for (const s of p.path) {
    assert.equal(s.a, prev);
    prev = s.b;
    const a = s.a,
      b = s.b,
      horizontal = equal(a.y, b.y);
    assert(horizontal !== equal(a.x, b.x));
    assert(a.x >= 65 && a.x < 1438 && a.y > 299 && a.y < 1541);
    for (const [x1, y1, x2, y2] of walls) {
      if (horizontal && x1 === x2 && a.y >= y1 && a.y <= y2)
        assert(x1 < Math.min(a.x, b.x) || x1 > Math.max(a.x, b.x), "walk crossed a vertical wall");
      if (!horizontal && y1 === y2 && a.x >= x1 && a.x <= x2)
        assert(y1 < Math.min(a.y, b.y) || y1 > Math.max(a.y, b.y), "walk crossed a horizontal wall");
    }
    // Reconstruct reachable statues from their physical coordinates, independently
    // of the planner's edge-contact assignments.
    for (const stone of p.stones) {
      if (first.has(stone.id)) continue;
      const faceHorizontal = stone.face === 0 || stone.face === 2;
      if (faceHorizontal !== horizontal) continue;
      const cx = horizontal ? stone.x : a.x,
        cy = horizontal ? a.y : stone.y;
      if (
        cx < Math.min(a.x, b.x) ||
        cx > Math.max(a.x, b.x) ||
        cy < Math.min(a.y, b.y) ||
        cy > Math.max(a.y, b.y)
      )
        continue;
      if (
        !(
          cx >= X[stone.cell.c] &&
          cx <= X[stone.cell.c + 1] &&
          cy >= Y[stone.cell.r] &&
          cy <= Y[stone.cell.r + 1]
        )
      )
        continue;
      const dx = stone.x - cx,
        dy = stone.y - cy;
      assert(Math.hypot(dx, dy) <= 54 && Math.hypot(dx, dy) > 0);
      assert(Math.abs(stone.x - 652) > 28 || Math.abs(stone.y - 886) > 28);
      const at = s.start + Math.hypot(cx - a.x, cy - a.y);
      const hand = (b.x - a.x) * dy - (b.y - a.y) * dx < 0 ? "left" : "right";
      assert(equal(stone.first, at), "incorrect first touch at " + stone.id);
      assert.equal(hand, stone.hand);
      first.set(stone.id, at);
      const t = at.toFixed(6);
      if (!bothHands.has(t)) bothHands.set(t, new Set());
      bothHands.get(t).add(hand);
    }
  }
  assert.equal(p.stones.length, 108);
  assert.equal(new Set(p.stones.map(s => s.id)).size, 108);
  assert.equal(first.size, 108);
  assert.equal(p.leftTotals.at(-1), p.stones.filter(s => s.hand === "left").length);
  assert.equal(p.exit, prev);
  assert.equal(p.entry.x, 65);
  assert.equal(p.entry.y, 1011);
  assert.equal(p.exit.x, 65);
  assert.equal(p.exit.y, 1484.5);
  assert(!p.path.slice(0, -1).some((s) => s.b === p.exit));
  assert(Math.max(...first.values()) < p.distance);
  const foundPairs = [...bothHands.values()].filter((s) => s.size === 2).length;
  assert(foundPairs > 0);
  console.log(
    facing +
      " perimeter: all " +
      first.size +
      " statue contacts independently verified; " +
      foundPairs +
      " simultaneous left/right first touches; " +
      p.path.length +
      " connected, wall-clear segments.",
  );
}
