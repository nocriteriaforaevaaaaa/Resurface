(() => {
  const app = document.getElementById("temple-walk");
  const el = (id) => app.querySelector("#" + id);
  const canvas = el("plan-map");
  let plan = Courtyard.build(),
    at = 0,
    playing = false,
    follow = false,
    frame = 0,
    previous = null;
  const speed = el("speed"),
    scrub = el("scrub"),
    play = el("play"),
    step = el("step");
  function draw() {
    courtyardMap(canvas, plan, at, follow, el("trail").checked);
    const count = Courtyard.upperBound(plan.touches, at, "first"),
      left = plan.leftTotals[count];
    const complete = at >= plan.distance,
      all = count === plan.stones.length;
    const put = (id, str) => {
      const n = el(id);
      if (n.textContent !== String(str)) n.textContent = String(str);
    };
    put("count", count.toLocaleString("en-US"));
    put("total", plan.stones.length);
    el("coverage-progress").setAttribute("aria-valuemax", plan.stones.length);
    put("percent", Math.floor((100 * count) / plan.stones.length) + "%");
    put("left-total", left);
    put("right-total", count - left);
    el("bar").style.width = (100 * count) / plan.stones.length + "%";
    el("coverage-progress").setAttribute("aria-valuenow", count);
    scrub.value = Math.round((10000 * at) / plan.distance);
    const position = Math.floor((100 * at) / plan.distance) + "%";
    put("route-percent", position);
    scrub.setAttribute("aria-valuetext", position + " of route, " + count + " Shivlingas touched");
    put(
      "status",
      complete
        ? "At the exit · All Shivlingas touched"
        : at === 0 && !playing
          ? "At the entry"
          : all
            ? "All Shivlingas touched · To the exit"
            : playing
              ? "Walking the courtyard"
              : "Walk paused",
    );
    const action = playing
      ? "Pause walk"
      : complete
        ? "Replay walk"
        : at === 0
          ? "Start walk"
          : "Resume walk";
    if (play.lastElementChild.textContent !== action) play.lastElementChild.textContent = action;
    play.classList.toggle("playing", playing);
    step.disabled = complete;
    const stepText = all && !complete ? "To the exit" : "Next touch";
    if (step.firstChild.textContent.trim() !== stepText) step.firstChild.textContent = stepText + " ";
    el("overview").setAttribute("aria-pressed", !follow);
    el("follow").setAttribute("aria-pressed", follow);
  }
  function pause() {
    playing = false;
    cancelAnimationFrame(frame);
    previous = null;
  }
  function advance(now) {
    if (!playing) return;
    if (previous !== null)
      at = Math.min(plan.distance, at + Math.min(now - previous, 100) * 0.26 * Number(speed.value));
    previous = now;
    if (at >= plan.distance) pause();
    draw();
    if (playing) frame = requestAnimationFrame(advance);
  }
  play.addEventListener("click", () => {
    if (playing) pause();
    else {
      if (at >= plan.distance) at = 0;
      playing = true;
      previous = null;
      frame = requestAnimationFrame(advance);
    }
    draw();
  });
  step.addEventListener("click", () => {
    pause();
    const i = Courtyard.upperBound(plan.touches, at, "first");
    at = i < plan.touches.length ? plan.touches[i].first : plan.distance;
    draw();
  });
  el("reset").addEventListener("click", () => {
    pause();
    at = 0;
    draw();
  });
  scrub.addEventListener("input", () => {
    pause();
    at = plan.distance * (Number(scrub.value) / 10000);
    draw();
  });
  el("overview").addEventListener("click", () => {
    follow = false;
    draw();
  });
  el("follow").addEventListener("click", () => {
    follow = true;
    draw();
  });
  el("trail").addEventListener("change", draw);
  el("perimeter").addEventListener("change", (event) => {
    pause();
    plan = Courtyard.build(event.target.value);
    at = 0;
    draw();
  });
  const dialog = el("reference-dialog");
  if (dialog) {
    el("references").addEventListener("click", () => {
      pause();
      draw();
      dialog.showModal();
    });
    el("close-dialog").addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", (event) => {
      if (event.target === dialog) dialog.close();
    });
  }
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && playing) {
      pause();
      draw();
    }
  });
  new ResizeObserver(draw).observe(canvas);
  draw();
})();
