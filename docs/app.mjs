import { example, parse, metrics, csv } from "./model.mjs";
let rows = example(),
  column = 1,
  source = "Synthetic sample";
const el = (id) => document.getElementById(id);
const amount = (n) =>
  (n / 100).toLocaleString("en-US", { maximumFractionDigits: 2 });
const node = (tag, text) => {
  const n = document.createElement(tag);
  n.textContent = text;
  return n;
};
function chart() {
  const plot = el("plot");
  plot.replaceChildren();
  const visible = rows.slice(0, 300);
  const max = Math.max(1, ...visible.flat());
  const x = (n) => 48 + (338 * n) / max,
    y = (n) => 175 - (160 * n) / max;
  function draw(tag, attrs, text = "") {
    const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    n.textContent = text;
    plot.append(n);
  }
  const compact = new Intl.NumberFormat("en", {
    notation: "compact",
    maximumFractionDigits: 1,
  });
  for (const step of [0, 0.25, 0.5, 0.75, 1]) {
    const n = max * step;
    draw("path", {
      d: "M48 " + y(n) + "H386 M" + x(n) + " 15V175",
      stroke: "#dce5f4",
    });
    if (step !== 1)
      draw(
        "text",
        { x: x(n), y: 193, "text-anchor": "middle" },
        compact.format(n / 100),
      );
    if (step)
      draw(
        "text",
        { x: 42, y: y(n) + 4, "text-anchor": "end" },
        compact.format(n / 100),
      );
  }
  draw("text", { x: 390, y: 193, "text-anchor": "end" }, "Actual →");
  draw("path", {
    d: "M48 175L386 15",
    stroke: "#45556e",
    "stroke-dasharray": "5 4",
  });
  for (const [actual, a, b] of visible) {
    draw("circle", {
      cx: x(actual),
      cy: y(a),
      r: 4.2,
      fill: "#264bd7",
      opacity: 0.84,
    });
    draw("path", {
      d: "M" + x(actual) + " " + y(b) + "m0 -5l5 5-5 5-5-5Z",
      fill: "#cf521b",
      opacity: 0.84,
    });
  }
}
function limit() {
  return Math.round(el("limit").valueAsNumber * 100);
}
function render() {
  el("source").textContent = source + " · " + rows.length + " rows";
  const valid = el("limit").validity.valid && Number.isFinite(limit());
  el("download").disabled = !valid;
  const results = [1, 2].map((c) => metrics(rows, c, limit()));
  const [a, b] = results;
  const lead =
    a.mae === b.mae
      ? "Both have equal mean absolute error."
      : (a.mae < b.mae ? "A" : "B") + " has lower mean absolute error.";
  const hits =
    a.within === b.within
      ? "Both meet the limit equally often."
      : (a.within > b.within ? "A" : "B") + " meets the limit more often.";
  el("verdict").textContent = valid
    ? lead + " " + hits
    : "Enter a non-negative limit with up to two decimals.";
  el("cards").replaceChildren();
  results.forEach((m, i) => {
    const card = node("article", "");
    card.append(
      node("strong", i ? "◆ Forecast B" : "● Forecast A"),
      node(
        "h2",
        valid
          ? m.within + " / " + rows.length + " within limit"
          : "Check limit",
      ),
    );
    const bar = node("progress", "");
    bar.max = rows.length;
    bar.value = valid ? m.within : 0;
    bar.setAttribute(
      "aria-label",
      "Forecast " + (i ? "B" : "A") + " within limit",
    );
    card.append(bar);
    const list = node("dl", "");
    for (const [name, value] of [
      ["MAE", amount(m.mae)],
      ["RMSE", amount(m.rmse)],
      ["Net error", amount(m.net)],
      ["Underestimates", m.under],
    ]) {
      const cell = node("div", "");
      cell.append(node("dt", name), node("dd", value));
      list.append(cell);
    }
    card.append(list);
    el("cards").append(card);
  });
  el("errors").replaceChildren();
  for (const r of results[column - 1].errors.slice(0, 8)) {
    const tr = node("tr", "");
    for (const value of [
      r.id,
      amount(r.actual),
      amount(r.forecast),
      amount(r.error),
      valid ? (Math.abs(r.error) <= limit() ? "Yes" : "No") : "—",
    ])
      tr.append(node("td", value));
    el("errors").append(tr);
  }
  sheet();
  el("a").setAttribute("aria-pressed", column === 1);
  el("b").setAttribute("aria-pressed", column === 2);
}
// Hero variance sheet: a window of rows that steps through the data like a
// reviewer moving down a spreadsheet. Colours follow the current limit.
const WINDOW = 7;
const STEP_MS = 1800;
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
let cursor = 0,
  sheetTimer = 0,
  sheetPaused = false;
function sheet(stepped = false) {
  const tol = limit();
  const valid = Number.isFinite(tol) && el("limit").validity.valid;
  const n = rows.length;
  const first = Math.max(0, Math.min(cursor - 3, n - WINDOW));
  el("sheet").replaceChildren();
  rows.slice(first, first + WINDOW).forEach(([actual, a, b], i) => {
    const id = first + i;
    const tr = node("tr", "");
    if (id === cursor) tr.className = "cursor";
    if (stepped && id === first + WINDOW - 1 && cursor > 3)
      tr.classList.add("enter");
    tr.append(node("td", id + 1), node("td", amount(actual)));
    for (const f of [a, b]) {
      const v = f - actual;
      const cell = node("td", (v > 0 ? "+" : "") + amount(v));
      if (valid) cell.className = Math.abs(v) <= tol ? "ok" : "miss";
      tr.append(node("td", amount(f)), cell);
    }
    el("sheet").append(tr);
  });
  const [ma, mb] = [1, 2].map((c) => metrics(rows, c, tol));
  el("mae-a").textContent = amount(ma.mae);
  el("mae-b").textContent = amount(mb.mae);
  el("sheet-pos").textContent = "Row " + (cursor + 1) + " of " + n;
}
function sheetSync() {
  clearInterval(sheetTimer);
  const live = !sheetPaused && !reduced.matches && !document.hidden;
  el("sheet-pause").hidden = reduced.matches;
  el("sheet-pause").textContent = sheetPaused ? "Play" : "Pause";
  if (live)
    sheetTimer = setInterval(() => {
      cursor = (cursor + 1) % rows.length;
      sheet(true);
    }, STEP_MS);
}
el("sheet-pause").onclick = () => {
  sheetPaused = !sheetPaused;
  sheetSync();
};
reduced.addEventListener("change", sheetSync);
document.addEventListener("visibilitychange", sheetSync);
for (const [tab, view, other, otherView] of [
  ["tab-sheet", "view-sheet", "tab-chart", "view-chart"],
  ["tab-chart", "view-chart", "tab-sheet", "view-sheet"],
])
  el(tab).onclick = () => {
    el(tab).setAttribute("aria-selected", "true");
    el(other).setAttribute("aria-selected", "false");
    el(view).hidden = false;
    el(otherView).hidden = true;
  };
function start(data, label) {
  rows = data;
  source = label;
  column = 1;
  el("limit").value = "500";
  cursor = 0;
  chart();
  render();
}
el("a").onclick = () => {
  column = 1;
  render();
};
el("b").onclick = () => {
  column = 2;
  render();
};
el("reset").onclick = () => start(example(), "Synthetic sample");
el("limit").oninput = render;
el("open").onclick = () => el("dialog").showModal();
el("cancel").onclick = () => el("dialog").close();
el("dialog").onclose = () => {
  el("data").value = "";
  el("warning").textContent = "";
};
el("apply").onclick = () => {
  try {
    start(parse(el("data").value), "Pasted data");
    el("dialog").close();
  } catch (e) {
    el("warning").textContent = e.message;
  }
};
el("download").onclick = () => {
  const link = node("a", "");
  link.href = URL.createObjectURL(
    new Blob([csv(rows, limit())], { type: "text/csv;charset=utf-8" }),
  );
  link.download = "forecast-summary.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
chart();
render();
sheetSync();
