// Draw in sketch coordinates so the route, walls, hands and statues always share a scale.
function courtyardMap(canvas, plan, distance, follow, trail) {
  const ctx = canvas.getContext("2d");
  const w = canvas.clientWidth,
    h = canvas.clientHeight;
  if (!w || !h) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const p = Courtyard.position(plan, distance);
  const full = Math.min(w / 1580, h / 1350),
    scale = full * (follow ? 2.85 : 1);
  const clamp = (v, min, max) => Math.max(min, Math.min(max, v));
  const cx = follow ? clamp(p.x, -70 + w / (2 * scale), 1510 - w / (2 * scale)) : 720;
  const cy = follow ? clamp(p.y, 244 + h / (2 * scale), 1594 - h / (2 * scale)) : 919;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#fcfaef";
  ctx.fillRect(0, 0, w, h);
  ctx.translate(w / 2, h / 2);
  ctx.scale(scale, scale);
  ctx.translate(-cx, -cy);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  const { X, Y, runs } = Courtyard;
  function stroke(points, color, width, dash = []) {
    ctx.beginPath();
    ctx.moveTo(points[0][0], points[0][1]);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i][0], points[i][1]);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  function circle(x, y, r, fill) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
  }

  // A survey-style dotted ground gives scale while keeping the passages legible.
  ctx.fillStyle = "#e4decd";
  for (let x = 0; x < 1500; x += 32) for (let y = 250; y < 1580; y += 32) ctx.fillRect(x, y, 1.7, 1.7);
  stroke(
    [
      [82, 299],
      [1438, 299],
      [1438, 1541],
      [60, 1541],
    ],
    "#ad5140",
    8,
  );
  for (const [c, r, e, s] of runs)
    stroke(
      [
        [X[c], Y[r]],
        [X[e], Y[s]],
      ],
      "#4e4a40",
      5.5,
    );

  if (trail && distance > 0) {
    ctx.beginPath();
    ctx.moveTo(plan.entry.x, plan.entry.y);
    for (const s of plan.path) {
      if (s.end > distance) break;
      ctx.lineTo(s.b.x, s.b.y);
    }
    ctx.lineTo(p.x, p.y);
    ctx.strokeStyle = "#56978b";
    ctx.lineWidth = 4.8;
    ctx.stroke();
  }
  // Draw filled touched stones over pale, outlined untouched stones.
  for (const touched of [false, true]) {
    ctx.beginPath();
    for (const s of plan.stones) {
      if (s.first <= distance !== touched) continue;
      const r = touched ? 5.4 : 4.3;
      ctx.moveTo(s.x + r, s.y);
      ctx.arc(s.x, s.y, r, 0, 2 * Math.PI);
    }
    ctx.fillStyle = touched ? "#be7521" : "#ded8c7";
    ctx.fill();
    ctx.strokeStyle = touched ? "#94540c" : "#524d41";
    ctx.lineWidth = touched ? 1.05 : 1.8;
    ctx.stroke();
  }

  if (follow) {
    // A central oval on its base makes each small lingam readable up close.
    for (const s of plan.stones) {
      ctx.beginPath();
      ctx.ellipse(s.x, s.y - 0.5, 1.9, 2.6, 0, 0, Math.PI * 2);
      ctx.fillStyle = s.first <= distance ? "#94540c" : "#524d41";
      ctx.fill();
    }
  }

  // Temple symbol sits on the central row junction, as in the source drawing.
  ctx.save();
  ctx.translate(652, 886);
  ctx.fillStyle = "#f4e7c2";
  ctx.fillRect(-28, -28, 56, 56);
  ctx.strokeStyle = "#986b2e";
  ctx.lineWidth = 2;
  ctx.strokeRect(-28, -28, 56, 56);
  for (const [width, top, base] of [
    [42, -3, 8],
    [30, -14, -5],
    [15, -22, -15],
  ]) {
    ctx.beginPath();
    ctx.moveTo(-width / 2, base);
    ctx.quadraticCurveTo(-5, base - 3, 0, top);
    ctx.quadraticCurveTo(5, base - 3, width / 2, base);
    ctx.closePath();
    ctx.fillStyle = "#9b622a";
    ctx.fill();
    ctx.fillRect(-width * 0.26, base, width * 0.52, 4);
  }
  stroke(
    [
      [-14, 18],
      [14, 18],
    ],
    "#9b622a",
    2.6,
  );
  stroke(
    [
      [0, -22],
      [0, -26],
    ],
    "#9b622a",
    2,
  );
  ctx.restore();

  const fontSize = Math.max(follow ? 11 : 10, Math.min(14, full * 26)) / scale;
  function label(word, x, y, align, color) {
    ctx.font = "600 " + fontSize + "px system-ui,sans-serif";
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.lineWidth = 4 / scale;
    ctx.strokeStyle = "#fcfaef";
    ctx.strokeText(word, x, y);
    ctx.fillStyle = color;
    ctx.fillText(word, x, y);
  }
  label("Temple", 694, 860, "left", "#805822");
  if (w < 480 && !follow) {
    label("Entry", 64, plan.entry.y - 54, "left", "#235e54");
    label("Exit", 91, plan.exit.y - 6, "left", "#8c4635");
  } else {
    label("Entry", 40, plan.entry.y, "right", "#235e54");
    label("Exit", 40, plan.exit.y, "right", "#8c4635");
  }
  stroke(
    [
      [72, plan.exit.y],
      [50, plan.exit.y],
      [59, plan.exit.y - 7],
    ],
    "#98503e",
    3,
  );
  stroke(
    [
      [50, plan.exit.y],
      [59, plan.exit.y + 7],
    ],
    "#98503e",
    3,
  );

  // Left/right are relative to travel direction. Arms extend only toward an
  // equipped wall face in this cell, and end on the actual statue line.
  for (const side of [-1, 1]) {
    const nx = -p.dy * side,
      ny = p.dx * side;
    const d = nx > 0 ? 1 : nx < 0 ? 3 : ny > 0 ? 2 : 0;
    if (!p.cell.faces[d]) continue;
    const reach = nx ? (X[p.cell.c + 1] - X[p.cell.c]) / 2 - 6 : (Y[p.cell.r + 1] - Y[p.cell.r]) / 2 - 6;
    const tx = p.x + nx * reach,
      ty = p.y + ny * reach;
    if (Math.abs(tx - 652) < 29 && Math.abs(ty - 886) < 29) continue;
    stroke(
      [
        [p.x, p.y],
        [tx, ty],
      ],
      "#286a60",
      3.8,
    );
    circle(tx, ty, 4.8, "#286a60");
  }
  const count = Courtyard.upperBound(plan.touches, distance, "first");
  for (let i = count - 1; i >= 0 && distance - plan.touches[i].first < 18; i--) {
    const s = plan.touches[i];
    ctx.beginPath();
    ctx.arc(s.x, s.y, 8.3, 0, 2 * Math.PI);
    ctx.strokeStyle = "#b76e14";
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  ctx.save();
  ctx.translate(p.x, p.y);
  ctx.rotate(Math.atan2(p.dy, p.dx));
  const radius = Math.max(8, 4.8 / scale);
  circle(0, 0, radius + 6, "#d0e4d8");
  circle(0, 0, radius + 1, "#165d53");
  circle(0, 0, radius - 2, "#fffaf0");
  ctx.beginPath();
  ctx.moveTo(radius * 0.8, 0);
  ctx.lineTo(-radius * 0.45, -radius * 0.56);
  ctx.lineTo(-radius * 0.25, 0);
  ctx.lineTo(-radius * 0.45, radius * 0.56);
  ctx.closePath();
  ctx.fillStyle = "#165d53";
  ctx.fill();
  ctx.restore();
}
