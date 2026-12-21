// Runs the page of a step outside a browser, against a running report server, for core/test_report_server.py:
//
//   node report_page_test_harness.js <report_page.html> <server address> <scenarios.json>
//
// For each scenario it runs the page's script against stand-ins for the browser's elements, with
// the page's requests sent to the server; moves the controls as a person would; waits until the
// page has asked and drawn everything; and prints what the page then shows, as JSON.
//
// A scenario: {step, search, preset, press, datasets, conditions, click, logarithmic, which, sort_clicks, every_column,
// page_to, page_number, page_size, sort_clicks, click_after, tick, untick, rows_list, hover}. sort_clicks: headings of
// the rows table to click, as a column name or "row"; click_after: a column to click after the table's controls.
// tick, untick: steps whose tick box in the header is set or cleared; rows_list: a row list chosen in the rows box.
// What the page shows after each of these three is in after_tick, after_untick and after_rows_list.
"use strict";
const fs = require("fs");

const page = fs.readFileSync(process.argv[2], "utf8");
const server = process.argv[3];
const scenarios = JSON.parse(fs.readFileSync(process.argv[4], "utf8"));
const match = page.match(/<script id="report-page"[^>]*>([\s\S]*?)<\/script>/);
if (!match) throw new Error("the page has no script block 'report-page'");
const script = match[1];

// ---- stand-ins for the browser's elements --------------------------------------------------------
function FakeElement(tag) {
  this.tag = tag; this.children = []; this.handlers = {}; this.className = ""; this.textContent = ""; this.innerHTML = "";
  this.value = ""; this.checked = false; this.style = {};
}
FakeElement.prototype.replaceChildren = function () { this.children = []; };
FakeElement.prototype.appendChild = function (child) { this.children.push(child); return child; };
FakeElement.prototype.addEventListener = function (name, handler) { this.handlers[name] = handler; };
FakeElement.prototype.fire = function (name, event) { this.handlers[name].call(this, event); };

async function runPage(scenario) {
  const elements = {}, requests = [], visited = [], addresses = [];
  const get = function (id) { if (!elements[id]) elements[id] = new FakeElement(id); return elements[id]; };  // an element the page never touched reads as empty
  const fakeDocument = {getElementById: get, createElement: function (tag) { return new FakeElement(tag); }};
  const fakeWindow = {innerWidth: 1400, location: {pathname: "/step/" + encodeURIComponent(scenario.step), search: scenario.search || "",
                                                   assign: function (address) { visited.push(address); }},
                      history: {replaceState: function (_state, _title, address) { addresses.push(address); }}};
  const fakeFetch = function (address, options) { requests.push(address); return fetch(server + address, options); };
  get("which").value = "cut";
  new Function("document", "window", "fetch", script)(fakeDocument, fakeWindow, fakeFetch);
  const report = fakeWindow.report;
  await report.settled();

  const columnIndex = function (name) {
    const k = report.info().columns.findIndex(function (column) { return column.name === name; });
    if (k < 0) throw new Error("the page has no column " + name);
    return k;
  };
  const positions = function () {
    return report.controls.map(function (control, k) {
      const column = report.info().columns[k];
      if (column.kind === "number") return [control.atLeast.value.textContent, control.atMost.value.textContent];
      if (column.kind === "flag") return control.choice.value;
      return control.ticks.map(function (tick) { return tick.checked; });
    });
  };
  const options = function (id) { return get(id).children.map(function (option) { return [option.value, option.textContent]; }); };
  const state = function () {
    if (!report.info()) return {error: get("error").textContent, summary: get("summary").textContent, requests: requests.slice()};
    return {summary: get("summary").innerHTML, yaml: get("yaml").value, rows: get("rows-holder").innerHTML, rows_note: get("rows-note").textContent,
            per_corpus: get("per-corpus").innerHTML, about: get("about").textContent, error: get("error").textContent,
            column_title: get("column-title").textContent, column_note: get("column-note").textContent, column_numbers: get("column-numbers").innerHTML,
            chart: get("chart").innerHTML, preset: get("preset").value, preset_options: options("preset"), preset_note: get("preset-note").textContent,
            sections: get("sections").innerHTML, positions: positions(), focus: report.focus(),
            pager: get("pager").innerHTML, pager_top: get("pager-top").innerHTML,
            wide: get("chart-sliders").children.map(function (line) { return line.children[2].textContent; }),
            wide_display: get("chart-sliders").style.display, wide_padding: [get("chart-sliders").style.paddingLeft, get("chart-sliders").style.paddingRight],
            stops: report.info().columns.map(function (column, k) { return column.kind === "number" ? report.stops(k) : null; }),
            steps: report.steps.map(function (entry) { return [entry.name, entry.tick.checked, !!entry.tick.disabled]; }),
            columns: report.info().columns.map(function (column) { return column.name; }), address: addresses[addresses.length - 1],
            rows_list: get("rows-list").value, rows_lists: options("rows-list").map(function (option) { return option[0]; }),
            left_out: get("left-out").textContent,
            datasets: report.datasets.map(function (entry) { return [entry.chip.children[1].textContent, entry.tick.checked, entry.chip.className]; }),
            datasets_note: get("datasets-note").textContent, selected: Array.from(report.selected()),
            active_controls: report.controls.filter(function (control) { return control.box.className.indexOf("active") >= 0; }).length,
            focus_controls: report.controls.filter(function (control) { return control.box.className.indexOf("focus") >= 0; }).length,
            sparks: report.controls.map(function (control) { return control.spark.innerHTML; }),
            alone: report.controls.map(function (control) { return control.alone.textContent; }),
            after: report.controls.map(function (control) { return control.after.textContent; }),
            asked: report.state(), requests: requests.slice(), visited: visited.slice()};
  };
  const shown = {on_opening: state()};
  if (!report.info()) return shown;

  // Move the controls as a person would: set the element, then fire its event.
  if (scenario.preset) { get("preset").value = scenario.preset; get("preset").fire("change"); }
  for (const id of scenario.press || []) get(id).fire("click");
  if (scenario.datasets) {
    report.info().corpora.forEach(function (corpus, index) {
      const wanted = scenario.datasets.indexOf(corpus.name) >= 0, tick = report.datasets[index].tick;
      if (tick.checked !== wanted) { tick.checked = wanted; tick.fire("change"); }
    });
  }
  for (const one of scenario.conditions || []) {
    const k = columnIndex(one.column), column = report.info().columns[k], control = report.controls[k];
    // A threshold is a stop of the slider, or "any" (no condition): the position at the slider's end.
    for (const side of [["at_least", "atLeast"], ["at_most", "atMost"]]) {
      if (!(side[0] in one)) continue;
      const stops = report.stops(k), wanted = one[side[0]];
      const stop = wanted === "any" ? -1 : stops.indexOf(wanted);
      if (wanted !== "any" && stop < 0) throw new Error(wanted + " is not a stop of the slider of " + column.name);
      control[side[1]].slider.value = String(side[1] === "atLeast" ? stop + 1 : wanted === "any" ? stops.length : stop);
      control[side[1]].slider.fire("input");
    }
    if ("equals" in one) { control.choice.value = one.equals ? "true" : "false"; control.choice.fire("change"); }
    if ("in" in one) for (const label of one.in) { const tick = control.ticks[column.labels.indexOf(label)]; tick.checked = true; tick.fire("change"); }
  }
  if (scenario.click) report.controls[columnIndex(scenario.click)].box.fire("click");
  // the wide sliders under the chart, of the column in view: {at_least | at_most: a stop or "any"}
  for (const one of scenario.wide || []) {
    const k = report.focus(), stops = report.stops(k);
    [["at_least", 0], ["at_most", 1]].forEach(function (side) {
      if (!(side[0] in one)) return;
      const slider = get("chart-sliders").children[side[1]].children[1], wanted = one[side[0]];
      const stop = wanted === "any" ? -1 : stops.indexOf(wanted);
      if (wanted !== "any" && stop < 0) throw new Error(wanted + " is not a stop of the wide slider");
      slider.value = String(side[1] === 0 ? stop + 1 : wanted === "any" ? stops.length : stop);
      slider.fire("input");
    });
  }
  if (scenario.logarithmic) { get("log-scale").checked = true; get("log-scale").fire("change"); }
  shown.before_the_answer = {summary: get("summary").innerHTML, positions: positions(), focus: report.focus(),
                             active_controls: report.controls.filter(function (control) { return control.box.className.indexOf("active") >= 0; }).length};
  // Events inside the rows table and the pagers reach the element that holds them (as they bubble up in a browser).
  const inside = function (attributes) {
    return {closest: function () { return {getAttribute: function (name) { return attributes[name] === undefined ? null : attributes[name]; }, disabled: !!attributes.disabled}; },
            getAttribute: function (name) { return attributes[name] === undefined ? null : attributes[name]; }, value: attributes.value};
  };
  await report.settled();   // the table's controls act on the page the server has drawn
  if (scenario.every_column) { get("all-columns").checked = true; get("all-columns").fire("change"); }
  if (scenario.which) { get("which").value = scenario.which; get("which").fire("change"); await report.settled(); }
  if ("page_size" in scenario) { get("pager").fire("change", {target: inside({"data-control": "size", value: String(scenario.page_size)})}); await report.settled(); }
  if ("page_to" in scenario) { get("pager").fire("click", {target: inside({"data-page": String(scenario.page_to)})}); await report.settled(); }
  if ("page_number" in scenario) { get("pager-top").fire("change", {target: inside({"data-control": "page", value: String(scenario.page_number)})}); await report.settled(); }
  // after the paging, so that a click on a heading or a column can be seen to go back to the first page
  for (const heading of scenario.sort_clicks || []) {
    get("rows-holder").fire("click", {target: inside({"data-sort": heading === "row" ? "row" : String(columnIndex(heading))})});
    await report.settled();
  }
  if (scenario.click_after) { report.controls[columnIndex(scenario.click_after)].box.fire("click"); await report.settled(); }
  await report.settled();
  Object.assign(shown, state());
  // The steps' tick boxes and the rows box: the page is built again in place, and what it then shows is kept apart.
  const setSteps = async function (names, ticked) {
    for (const name of names) {
      const entry = report.steps.find(function (one) { return one.name === name; });
      if (!entry) throw new Error("the page has no step " + name);
      entry.tick.checked = ticked; entry.tick.fire("change");
      await report.settled();
    }
  };
  if (scenario.tick) { await setSteps(scenario.tick, true); shown.after_tick = state(); }
  if (scenario.untick) { await setSteps(scenario.untick, false); shown.after_untick = state(); }
  if (scenario.rows_list) { get("rows-list").value = scenario.rows_list; get("rows-list").fire("change"); await report.settled(); shown.after_rows_list = state(); }
  if ("hover" in scenario) {
    // the pointer over a bar: at once its counts, then its rows; then over the chart's background; then gone
    get("chart").fire("mousemove", {target: {getAttribute: function () { return String(scenario.hover); }}, clientX: 300, clientY: 200});
    shown.tip_at_once = get("tip").innerHTML;
    await report.settled();
    shown.tip = get("tip").innerHTML; shown.tip_display = get("tip").style.display; shown.tip_left = get("tip").style.left;
    get("chart").fire("mousemove", {target: {getAttribute: function () { return null; }}, clientX: 5, clientY: 5});
    shown.tip_display_off_a_bar = get("tip").style.display;
    await report.hoverBar(scenario.hover);
    get("chart").fire("mouseleave");
    shown.tip_display_after_leaving = get("tip").style.display;
  }
  return shown;
}

(async function () {
  const results = [];
  for (const scenario of scenarios) results.push(await runPage(scenario));
  process.stdout.write(JSON.stringify(results));
})().catch(function (error) { console.error(error && error.stack ? error.stack : error); process.exit(1); });
