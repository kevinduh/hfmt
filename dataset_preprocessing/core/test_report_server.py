"""Tests for core/report_server.py and the page of a step, core/report_page.html (features/17_dataset_preprocessing, todo U).

A server is started on the ten made-up rows of ``test_report_engine.py`` (see the table there), on a
free port of this machine. The requests are made as a page makes them; and the page itself is run
with node (``report_page_test_harness.js``) against the server: its script, with stand-ins for the
browser's elements, the controls moved as a person would move them. Where node is not installed
those tests say so and are skipped.
Run standalone inside the CPU environment (it also runs under pytest):
    python dataset_preprocessing/core/test_report_server.py
"""

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
try:
    import uvicorn
    import yaml

    from dataset_preprocessing.core import report_server
except ImportError as missing:  # an environment installed before the server was added: it is only needed where reports are looked at
    message = f"skipped: the report server's packages are not installed in this environment ({missing}); see core/environment.yaml"
    if __name__ == "__main__":
        print(message)
        sys.exit(0)
    import pytest

    pytest.skip(message, allow_module_level=True)
from dataset_preprocessing.core import filtering, report  # noqa: E402
from dataset_preprocessing.core.config import DEFAULT_STEPS_DIR  # noqa: E402
from dataset_preprocessing.core.report_engine import StepPage  # noqa: E402
from dataset_preprocessing.core.testing_support import (  # noqa: E402
    compute_step,
    made_up_pipeline_from_pairs,
    made_up_scored_pipeline,
    reload_with,
    run_tests,
    step_entry,
)

NODE = shutil.which("node")
HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_page_test_harness.js")
AT_LEAST_4 = {"column": "quality.score", "at_least": 4.0}  # keeps rows 4 to 10
AT_MOST_5 = {"column": "lengths.source_characters", "at_most": 5}  # keeps rows 1 2 5 7 9
LENGTHS = "lengths.source_characters"


class RunningServer:
    """The report server of a pipeline, on a free port of this machine, for the length of a ``with`` block."""

    def __init__(self, pipeline, steps_dir=DEFAULT_STEPS_DIR):
        application = report_server.create_app(pipeline, steps_dir)
        self.server = uvicorn.Server(uvicorn.Config(application, host="127.0.0.1", port=0, log_level="warning", access_log=False))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        waited = 0.0
        while not self.server.started:
            time.sleep(0.02)
            waited += 0.02
            assert waited < 30, "the server did not start"
        self.address = "http://127.0.0.1:%d" % self.server.servers[0].sockets[0].getsockname()[1]
        return self

    def __exit__(self, *_):
        self.server.should_exit = True
        self.thread.join(timeout=30)

    def get(self, path):
        try:
            with urllib.request.urlopen(self.address + path) as response:
                return response.status, response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode("utf-8")

    def post(self, what, body):
        request = urllib.request.Request(self.address + "/api/" + what, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read().decode("utf-8"))

    def pages(self, scenarios):
        """Run the page of a step for each scenario, with node. Returns one result per scenario, or None without node."""
        if NODE is None:
            print("  (skipped: node is not installed, so the page was not run)")
            return None
        scenario_file = os.path.join(tempfile.mkdtemp(prefix="scenarios_"), "scenarios.json")
        with open(scenario_file, "w", encoding="utf-8") as handle:
            json.dump(scenarios, handle)
        process = subprocess.run([NODE, HARNESS, report_server.PAGE_TEMPLATE, self.address, scenario_file], capture_output=True, text=True)
        assert process.returncode == 0, process.stderr[-3000:]
        return json.loads(process.stdout)


def heights(kind, svg):
    """The heights of the rectangles of a kind in a chart: ``bar`` (all rows of a bar), ``part`` (the rows the other
    conditions keep) or ``kept`` (the rows all conditions keep)."""
    return [round(float(height), 1) for height in re.findall(r'<rect class="%s"[^>]* height="([0-9.]+)"' % kind, svg)]


def listed(rows_html):
    """The rows of the rows table as ``(file id, line)``."""
    return [(int(file_id), int(line)) for file_id, line in re.findall(r"file (\d+), line (\d+)", rows_html)]


# ----------------------------------------------------------------------------------------------
# The server
# ----------------------------------------------------------------------------------------------


def test_the_index_and_the_page_of_each_step():
    with RunningServer(made_up_scored_pipeline()) as server:
        status, index = server.get("/")
        assert status == 200 and "<title>Pipeline made_up</title>" in index
        assert '<a href="/step/lengths">lengths</a></td><td>fake_score</td>' in index and '<a href="/step/quality">quality</a>' in index
        assert "score, source_characters, longer_side, source_is_empty</td><td>short</td>" in index  # the step's columns and its filters
        status, page = server.get("/step/lengths")
        assert status == 200 and "<title>made_up: lengths</title>" in page and "<h1>made_up: lengths</h1>" in page and "__REPORT_" not in page
        assert '<script id="report-page">' in page
        assert server.get("/step/no_such_step")[0] == 404 and "has no step 'no_such_step'" in server.get("/step/no_such_step")[1]
        assert server.get("/docs")[0] == 404 and server.get("/openapi.json")[0] == 404  # nothing but the pages and what they ask
    # The pages load nothing from outside, and the server answers this machine only unless told otherwise.
    with open(report_server.PAGE_TEMPLATE, encoding="utf-8") as handle:
        template = handle.read()
    assert "http://" not in template and "https://" not in template and "//" not in re.sub(r"//[^\n]*", "", template.replace("://", ""))
    assert not re.search(r"<(?:link|img|iframe|object|embed)\b", template) and not re.search(r"<script[^>]*\bsrc\b", template)
    assert "http" not in report_server.index_page(made_up_scored_pipeline()) and report_server.DEFAULT_HOST == "127.0.0.1"


def test_the_server_answers_what_the_engine_answers():
    pipeline = made_up_scored_pipeline()
    engine = StepPage(pipeline, "quality", ["lengths"])
    state = {"step": "quality", "extra": ["lengths"], "conditions": [AT_LEAST_4, AT_MOST_5]}
    with RunningServer(pipeline) as server:
        assert server.post("describe", {"step": "quality", "extra": ["lengths"]}) == (200, engine.describe())
        status, answer = server.post("evaluate", state)
        assert status == 200 and answer == engine.evaluate(conditions=[AT_LEAST_4, AT_MOST_5]) and (answer["kept"], answer["cut"]) == (3, 7)
        assert server.post("evaluate", {**state, "datasets": ["beta"]})[1] == engine.evaluate(datasets=["beta"], conditions=[AT_LEAST_4, AT_MOST_5])
        asked = {**state, "which": "only", "only": LENGTHS, "sort": LENGTHS, "descending": True}
        status, answer = server.post("rows", asked)
        assert status == 200 and answer == engine.rows(conditions=[AT_LEAST_4, AT_MOST_5], which="only", only=LENGTHS, sort=LENGTHS, descending=True)
        assert [(row["file_id"], row["line"]) for row in answer["rows"]] == [(1, 6), (1, 4), (2, 2), (2, 4)]  # lengths 9 8 8 7
        assert server.post("bar", {**state, "column": LENGTHS, "slots": [8, 8]}) == (200, engine.bar(LENGTHS, [8, 8], conditions=[AT_LEAST_4, AT_MOST_5]))
        paged = {**asked, "offset": 2, "limit": 1}
        assert server.post("rows", paged) == (200, engine.rows(conditions=[AT_LEAST_4, AT_MOST_5], which="only", only=LENGTHS, sort=LENGTHS, descending=True, offset=2, limit=1))
        assert [(row["file_id"], row["line"]) for row in server.post("rows", paged)[1]["rows"]] == [(2, 2)]
        assert server.post("quantiles", {**state, "column": LENGTHS}) == (200, engine.quantiles(LENGTHS, conditions=[AT_LEAST_4, AT_MOST_5]))
        # A page without other steps' columns does not know them; what cannot be answered is said, not guessed.
        status, answer = server.post("evaluate", {"step": "quality", "conditions": [AT_MOST_5]})
        assert status == 400 and answer == {"detail": "The page has no column 'lengths.source_characters'."}
        assert server.post("evaluate", {"step": "no_such_step"}) == (400, {"detail": "Pipeline 'made_up' has no step 'no_such_step'. Its steps: lengths, quality."})
        assert server.post("evaluate", {"step": "quality", "rows": "lengths/short"})[0] == 400  # that filter has not been run
        assert server.post("evaluate", {"conditions": []})[0] == 422 and server.post("bar", {"step": "quality", "column": "quality.score"})[0] == 422
        assert server.post("bar", {"step": "quality", "column": "quality.score", "slots": [5, 2]})[0] == 400
        assert server.get("/api/evaluate")[0] == 405
        # A row list that exists is answered: the rows of lengths/short.
        filtering.run_filter(pipeline, "lengths", "short")
        assert server.post("evaluate", {"step": "quality", "rows": "lengths/short"})[1]["rows"] == 5
    # A step without values: its page can be asked for, and says what is missing.
    with RunningServer(made_up_scored_pipeline(rows_with_quality=[])) as server:
        status, answer = server.post("describe", {"step": "quality"})
        assert status == 400 and answer == {"detail": "Step 'quality' of pipeline 'made_up' has no values yet. Run its compute first."}
        assert server.post("describe", {"step": "lengths"})[0] == 200


def test_loaded_pages_are_kept_and_the_oldest_dropped():
    pages = report_server.Pages(made_up_scored_pipeline())
    lengths = pages.of("lengths")
    assert pages.of("lengths") is lengths and pages.of("lengths", []) is lengths
    with_quality = pages.of("lengths", ["quality", "quality"])
    assert with_quality is not lengths and pages.of("lengths", ["quality"]) is with_quality and pages.of("lengths") is lengths
    pages.of("quality")  # a third page: the one not used for longest goes
    assert len(pages._loaded) == report_server.PAGES_KEPT and pages.of("lengths") is lengths and pages.of("lengths", ["quality"]) is not with_quality


def test_launch_serve_starts_the_server():
    pipeline = made_up_scored_pipeline()
    launch = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "launch.sh")
    with socket.socket() as free:  # a port that is free now
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    process = subprocess.Popen(["bash", launch, "serve", pipeline.path, "--port", str(port)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        index = None
        for _ in range(300):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as response:
                    index = response.read().decode("utf-8")
                break
            except OSError:
                assert process.poll() is None, process.stderr.read()[-2000:]
                time.sleep(0.1)
        assert index is not None and "<title>Pipeline made_up</title>" in index
        request = urllib.request.Request(f"http://127.0.0.1:{port}/api/evaluate", data=json.dumps({"step": "lengths", "conditions": [AT_MOST_5]}).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as response:
            assert json.loads(response.read().decode("utf-8"))["kept"] == 5
    finally:
        process.terminate()
        printed, errors = process.communicate(timeout=30)
    # It says where the pages are and that they hold rows of the data; it writes no row to its output.
    assert f"Report pages of pipeline 'made_up': http://127.0.0.1:{port}/" in printed and "The server answers this machine only." in printed
    assert "作り物" not in printed + errors and "编造" not in printed + errors
    # Unknown arguments and a missing pipeline are refused before anything is served.
    assert subprocess.run(["bash", launch, "serve", pipeline.path, "--no-such-option"], capture_output=True, text=True).returncode == 2
    assert subprocess.run(["bash", launch, "serve", "no_such_pipeline.yaml"], capture_output=True, text=True).returncode == 1


# ----------------------------------------------------------------------------------------------
# The page, run against the server
# ----------------------------------------------------------------------------------------------


def test_the_page_opens_with_the_configured_filters_set():
    filters = {
        "upper": {"input": "all", "keep": [{"column": "score", "drop_bottom_fraction": 0.3}]},  # scores of at least 4: rows 4 to 10
        "longer": {"input": "all", "keep": [{"column": "lengths.source_characters", "at_least": 4}]},  # rows 1 3 4 6 7 8 10
        "wordy": {"input": "all", "keep": [{"column": "lengths.source_characters", "at_least": 2.5}]},  # at least 3 characters: all but rows 5 and 9
    }
    with RunningServer(made_up_scored_pipeline(filters)) as server:
        results = server.pages([{"step": "quality"}, {"step": "quality", "preset": "quality/upper"}, {"step": "quality", "preset": "(none)"},
                                {"step": "quality", "preset": "quality/wordy", "click": LENGTHS}])
        if results is None:
            return
        opening, one_filter, cleared, wordy = results
        start = opening["on_opening"]
        assert start["error"] == "" and start["preset"] == "(all)" and start["preset_options"] == [
            ["(all)", "all filters of the step"], ["quality/upper", "the filter quality/upper"],
            ["quality/longer", "the filter quality/longer"], ["quality/wordy", "the filter quality/wordy"], ["(none)", "no conditions"],
        ]
        # All three filters are set: a score of at least 4 and at least 4 characters keep rows 4, 6, 7, 8 and 10. Two
        # filters ask for at least 3 and at least 4 characters: together that is at least 4.
        assert start["summary"] == "<b>5</b> of 10 rows kept (50.00 %), <b>5</b> cut (50.00 %)." and start["active_controls"] == 2
        assert start["yaml"] == "keep:\n  - {column: quality.score, at_least: 4}\n  - {column: lengths.source_characters, at_least: 4}"
        # The page holds the step's four columns and the one its filter uses. The sliders stand where the filters put
        # them: 'at least' of the score on 4 (the fourth of 1 to 10), 'at least' of the lengths on 4 (the fourth of
        # 1 2 3 4 5 7 8 9); every other control is at rest.
        assert start["positions"] == [["4", "any"], ["any", "any"], [False, False, False], "either", ["4", "any"]]
        assert start["preset_note"] == "" and start["focus_controls"] == 1 and start["column_title"] == "quality.score"
        # Every dataset is selected, the rows are sorted by the column of the chart (the score, rising: the cut rows 1, 2,
        # 3, 5 and 9), on one page of 50, and the other step is one click away.
        assert start["datasets"] == [[" alpha (6)", True, "chip"], [" beta (4)", True, "chip"]] and start["selected"] == [1, 1]
        assert start["datasets_note"] == "2 of 2 selected, 10 of 10 rows"
        assert '<th data-sort="0" class="sorted" title="sort by score">score ▲</th>' in start["rows"] and listed(start["rows"]) == [(1, 1), (1, 2), (1, 3), (1, 5), (2, 3)]
        assert "<span>rows 1–5 of 5</span>" in start["pager"] and start["pager"] == start["pager_top"] and '<option value="50" selected>' in start["pager"]
        assert start["steps"] == [["a", "lengths", "/step/lengths"], ["b", "quality", ""]]
        assert (start["rows_list"], start["rows_lists"]) == ("all", ["all"]) and start["extra_steps"] == [["", "no other step"], ["lengths", "lengths"]]
        assert start["about"].startswith("Pipeline made_up, step quality. Rows: all (10 in 2 datasets). Every number here is counted on all of these rows.")
        assert start["asked"] == {"step": "quality", "extra": [], "rows": "all", "datasets": None,
                                  "conditions": [{"column": "quality.score", "at_least": 4}, {"column": "lengths.source_characters", "at_least": 4}]}
        # What each condition does alone (7 rows each: scores 4 to 10; the lengths 5 8 8 9 4 8 7), and what it cuts of
        # the rows the other keeps: the score cuts rows 1 and 3, the length rows 5 and 9.
        assert start["alone"] == ["Alone it keeps 7 rows (70.00 %). Cuts 30.00 % at the bottom, 0.00 % at the top.", "", "", "",
                                  "Alone it keeps 7 rows (70.00 %). Cuts 30.00 % at the bottom, 0.00 % at the top."]
        assert start["after"] == ["Of the rows the other conditions keep, it cuts 2.", "", "", "", "Of the rows the other conditions keep, it cuts 2."]
        assert opening["summary"] == start["summary"] and opening["visited"] == []  # nothing was touched in this scenario
        # The page asked for what it holds, then for the counts, the rows and the quantiles of the column in view.
        assert start["requests"] == ["/api/describe", "/api/evaluate", "/api/rows", "/api/quantiles"]
        # One filter alone, then none.
        assert one_filter["preset"] == "quality/upper" and one_filter["positions"][0] == ["4", "any"] and one_filter["positions"][4] == ["any", "any"]
        assert one_filter["summary"] == "<b>7</b> of 10 rows kept (70.00 %), <b>3</b> cut (30.00 %)." and one_filter["after"] == [""] * 5
        assert cleared["active_controls"] == 0 and cleared["yaml"] == "keep: []" and cleared["summary"] == "<b>10</b> of 10 rows kept (100.00 %), <b>0</b> cut (0.00 %)."
        assert cleared["positions"] == [["any", "any"], ["any", "any"], [False, False, False], "either", ["any", "any"]] and cleared["alone"] == [""] * 5
        assert wordy["positions"][4] == ["3", "any"] and wordy["summary"] == "<b>8</b> of 10 rows kept (80.00 %), <b>2</b> cut (20.00 %)."
        # In the chart of the lengths, "at least 3" keeps nothing of the bars of 1 and 2 characters: they stay grey.
        third = round(236 / 3, 1)
        assert wordy["column_title"] == LENGTHS and heights("part", wordy["chart"]) == [third] * 5 + [0.0, third, 236.0, third]
        assert heights("kept", wordy["chart"]) == [0.0, 0.0, third, third, third, 0.0, third, 236.0, third]

    # What a filter holds that the page cannot show is said; a step with one filter offers it and "no conditions".
    odd = {"odd": {"input": "all", "keep": [{"column": "score", "equals": 3}]}}
    with RunningServer(made_up_scored_pipeline(odd)) as server:
        quality, lengths = server.pages([{"step": "quality"}, {"step": "lengths"}])
        assert quality["preset_note"] == "Not shown here: quality/odd: quality.score equals: the page has no control for it"
        assert lengths["preset_options"] == [["(all)", "the filter lengths/short"], ["(none)", "no conditions"]]
        assert lengths["summary"] == "<b>5</b> of 10 rows kept (50.00 %), <b>5</b> cut (50.00 %)." and lengths["steps"] == [["b", "lengths", ""], ["a", "quality", "/step/quality"]]


def test_conditions_set_by_hand_and_the_rows_they_cut():
    with RunningServer(made_up_scored_pipeline()) as server:
        both_steps = {"step": "quality", "search": "?with=lengths"}
        results = server.pages([
            {**both_steps, "conditions": [AT_LEAST_4, {"column": LENGTHS, "at_most": 8}], "sort_clicks": ["quality.score", "quality.score"]},
            {**both_steps, "conditions": [{"column": "lengths.source_is_empty", "equals": False}]},
            {**both_steps, "conditions": [{"column": "quality.longer_side", "in": ["target"]}]},
            # a slider moved to "any", the position at its end, sets no condition
            {**both_steps, "conditions": [{"column": "quality.score", "at_least": 4.0, "at_most": 8.0}, {"column": "quality.score", "at_least": "any", "at_most": "any"}]},
            {**both_steps, "conditions": [AT_LEAST_4], "which": "kept", "sort_clicks": ["quality.score"], "every_column": True},
            {**both_steps, "conditions": [AT_LEAST_4], "click": "quality.longer_side", "sort_clicks": ["row"]},
            {**both_steps, "conditions": [AT_LEAST_4], "sort_clicks": ["row", "row"]},
        ])
        if results is None:
            return
        both, flag, label, at_the_ends, kept, by_row, from_the_last = results
        # The step has no filter of its own, so the page opens without a condition, on the columns of both steps.
        assert both["on_opening"]["preset_options"] == [["(none)", "no conditions"]] and both["on_opening"]["summary"].startswith("<b>10</b> of 10 rows kept")
        assert len(both["positions"]) == 8 and both["extra_step"] == "lengths" and both["asked"]["extra"] == ["lengths"]
        # A moved control shows at once, before the server has answered.
        assert both["before_the_answer"]["active_controls"] == 2 and both["before_the_answer"]["summary"] == both["on_opening"]["summary"]
        # Scores of at least 4 are rows 4 to 10 with the lengths 8 2 9 4 8 1 7: row 6 (length 9) fails. Six kept, four cut.
        assert both["summary"] == "<b>6</b> of 10 rows kept (60.00 %), <b>4</b> cut (40.00 %)." and both["active_controls"] == 2
        assert both["yaml"] == "keep:\n  - {column: quality.score, at_least: 4}\n  - {column: lengths.source_characters, at_most: 8}"
        assert both["asked"]["conditions"] == [{"column": "quality.score", "at_least": 4}, {"column": LENGTHS, "at_most": 8}] and both["asked"]["datasets"] is None
        assert both["alone"][0] == "Alone it keeps 7 rows (70.00 %). Cuts 30.00 % at the bottom, 0.00 % at the top."
        assert both["alone"][5] == "Alone it keeps 9 rows (90.00 %). Cuts 0.00 % at the bottom, 10.00 % at the top."
        # A click on the heading of the score sorts by it, rising; a second click turns the order round: highest first,
        # row 6 (score 6), then rows 3, 2 and 1. Each says what cut it.
        assert both["rows_note"] == "4 rows are cut; click a heading to sort by it" and listed(both["rows"]) == [(1, 6), (1, 3), (1, 2), (1, 1)]
        assert re.findall(r'<td class="why">(.*?)</td>', both["rows"]) == ["source_<wbr>characters", "score", "score", "score"]
        assert both["rows"].count("<tr>") == 5 and "<th>cut by</th>" in both["rows"] and "<span>rows 1–4 of 4</span>" in both["pager"]
        assert '<th data-sort="0" class="sorted" title="sort by score">score ▼</th>' in both["rows"] and both["rows"].count("class=\"sorted\"") == 1
        assert "&lt;b&gt;alpha&lt;/b&gt;" in both["rows"] and "<b>alpha</b>" not in both["rows"]  # text is escaped
        # the columns shown: the one the rows are sorted by, the one of the chart, and those with a condition
        assert re.findall(r"<th(?: [^>]*)?>(.*?)</th>", both["rows"]) == ["row", "cut by", "score ▼", "source_<wbr>characters", "source", "target"]
        # alpha is rows 1 to 6: rows 4 and 5 are kept. beta is rows 7 to 10: all four are kept.
        assert "<td class=\"text\">alpha</td><td>6</td><td>2</td><td>33.33 %</td>" in both["per_corpus"]
        assert "<td class=\"text\">beta</td><td>4</td><td>4</td><td>100.00 %</td>" in both["per_corpus"]
        assert "keep it off shared screens and services" in both["about"] and "not on this machine" not in both["about"]
        assert flag["summary"].startswith("<b>8</b> of 10 rows kept") and flag["active_controls"] == 1 and flag["focus"] == 7
        # In its chart the bar of 'false' (8 rows) is kept and that of 'true' (2 rows) is what the condition cuts.
        assert heights("part", flag["chart"]) == [236.0, 59.0] and heights("kept", flag["chart"]) == [236.0, 0.0]
        assert label["summary"].startswith("<b>3</b> of 10 rows kept") and label["yaml"] == 'keep:\n  - {column: quality.longer_side, in: ["target"]}'
        assert at_the_ends["active_controls"] == 0 and at_the_ends["yaml"] == "keep: []" and at_the_ends["asked"]["conditions"] == []
        # The kept rows, by the column of the chart (the score, moved last): a click on its heading turns the order round,
        # highest first. Every column is shown.
        assert kept["rows_note"] == "7 rows are kept; click a heading to sort by it" and listed(kept["rows"]) == [(2, 4), (2, 3), (2, 2), (2, 1), (1, 6), (1, 5), (1, 4)]
        assert len(re.findall(r"<th[ >]", kept["rows"])) == 1 + 8 + 2 and "<th>cut by</th>" not in kept["rows"]
        # The heading "row" lists the rows in their order; a second click, from the last.
        assert '<th data-sort="row" class="sorted" title="sort by row">row ▲</th>' in by_row["rows"] and listed(by_row["rows"]) == [(1, 1), (1, 2), (1, 3)]
        assert '<th data-sort="0" title="sort by score">score</th>' in by_row["rows"]
        assert '<th data-sort="2" title="sort by longer_side">longer_<wbr>side</th>' in by_row["rows"]  # the column of the chart
        assert "row ▼</th>" in from_the_last["rows"] and listed(from_the_last["rows"]) == [(1, 3), (1, 2), (1, 1)]


def test_datasets_can_be_selected_in_the_page():
    with RunningServer(made_up_scored_pipeline()) as server:
        results = server.pages([
            {"step": "lengths", "preset": "(none)", "datasets": ["beta"], "click": LENGTHS, "hover": 7},
            {"step": "lengths", "preset": "(none)", "press": ["datasets-none"]},
            {"step": "lengths", "preset": "(none)", "press": ["datasets-none", "datasets-all"]},
            {"step": "lengths", "datasets": ["alpha"], "which": "kept"},
        ])
        if results is None:
            return
        beta, nothing, everything, alpha = results
        assert beta["datasets"] == [[" alpha (6)", False, "chip off"], [" beta (4)", True, "chip"]] and beta["selected"] == [0, 1]
        assert beta["datasets_note"] == "1 of 2 selected, 4 of 10 rows" and beta["asked"]["datasets"] == ["beta"]
        assert beta["summary"] == "<b>4</b> of 4 rows kept (100.00 %), <b>0</b> cut (0.00 %)."
        assert beta["column_note"] == "Characters in the source. 4 of 4 rows have a value."
        assert "<td class=\"text\">beta</td><td>4</td><td>4</td><td>100.00 %</td>" in beta["per_corpus"] and "alpha" not in beta["per_corpus"]
        # No row is cut, and the rows of alpha, which is not selected, are not listed as cut either.
        assert beta["rows"].count("<tr>") == 1 and beta["rows_note"] == "0 rows are cut; click a heading to sort by it" and "<span>rows 0–0 of 0</span>" in beta["pager"]
        # The bar of 8 characters holds one row of beta (row 8, line 2 of beta), a quarter of the selected rows.
        assert beta["tip"].startswith("<b>source_characters from 7.5 to 8.5</b>: 1 rows (25.00 %)<div") and beta["tip"].count("class=\"example\"") == 1
        assert "beta, line 2; source_characters 8" in beta["tip"] and "alpha" not in beta["tip"]
        # the chart ends at the longest source of beta, 8 characters; its tallest bar has one row: four bars of full height
        assert heights("bar", beta["chart"]) == [236.0, 0.0, 0.0, 236.0, 0.0, 0.0, 236.0, 236.0]
        assert nothing["summary"] == "No dataset is selected." and nothing["datasets_note"] == "0 of 2 selected, 0 of 10 rows" and nothing["selected"] == [0, 0]
        assert nothing["rows"].count("<tr>") == 1 and [entry[1] for entry in nothing["datasets"]] == [False, False] and nothing["asked"]["datasets"] == []
        assert everything["summary"].startswith("<b>10</b> of 10 rows kept") and everything["selected"] == [1, 1] and everything["asked"]["datasets"] is None
        assert [entry[1] for entry in everything["datasets"]] == [True, True]
        # With the configured filter (at most 5 characters) and alpha alone: rows 1, 2 and 5 are kept; listed by the
        # column of the chart (the first column, the score).
        assert alpha["summary"] == "<b>3</b> of 6 rows kept (50.00 %), <b>3</b> cut (50.00 %)."
        assert listed(alpha["rows"]) == [(1, 1), (1, 2), (1, 5)] and alpha["rows_note"] == "3 rows are kept; click a heading to sort by it"


def test_a_change_to_one_condition_shows_in_the_other_columns():
    with RunningServer(made_up_scored_pipeline()) as server:
        both_steps = {"step": "quality", "search": "?with=lengths"}
        results = server.pages([
            {**both_steps, "conditions": [AT_LEAST_4], "click": LENGTHS, "hover": 7},
            {**both_steps, "conditions": [AT_LEAST_4, AT_MOST_5], "which": "only"},
            both_steps,
            {**both_steps, "conditions": [AT_LEAST_4, AT_MOST_5], "click": "quality.source_is_empty", "hover": 1},
            {"step": "lengths", "preset": "(none)", "click": LENGTHS, "logarithmic": True},
            {"step": "lengths", "preset": "(none)", "click": "lengths.score", "hover": 400},
            {"step": "lengths", "preset": "(none)", "click": "lengths.score", "hover": 0},
            {"step": "lengths", "preset": "(none)", "click": "lengths.score", "hover": 59},
            {"step": "lengths", "click": LENGTHS, "hover": 7},
        ])
        if results is None:
            return
        one, two, none, flag, logarithmic, score, first_bar, above, own = results
        # Every column has its small chart: three rectangles per bar (all rows, those the other conditions keep, those all keep).
        assert len(one["sparks"]) == 8 and all(spark.startswith("<svg") and spark.endswith("</svg>") for spark in one["sparks"])
        assert [spark.count("<rect") for spark in one["sparks"]][1:4] == [27, 9, 6] and [spark.count("<rect") % 3 for spark in one["sparks"]] == [0] * 8
        # The small chart of the lengths (the sixth column): its bars are 34 units tall at most (3 rows). With a score
        # of at least 4 (rows 4 to 10: lengths 8 2 9 4 8 1 7), the bar of length 8 keeps 2 of 3 rows, those of 3 and 5 none.
        kept_heights = [round(float(height), 2) for height in re.findall(r'height="([0-9.]+)" fill="#4c78a8"', one["sparks"][5])]
        third = round(34 / 3, 2)
        assert kept_heights == [third, third, 0.0, third, 0.0, 0.0, third, round(68 / 3, 2), third]
        # A threshold shows as a line in its own column's small chart; with no condition a chart's parts are as tall as its bars.
        assert one["sparks"][0].count("stroke=\"#d62728\"") == 1 and one["sparks"][5].count("stroke=\"#d62728\"") == 0
        assert re.findall(r'height="([0-9.]+)" fill="#dbe4f0"', none["sparks"][5]) == re.findall(r'height="([0-9.]+)" fill="#4c78a8"', none["sparks"][5])
        # The large chart of the lengths: every bar as tall as its rows, and over it the part the score keeps. The lengths
        # have no condition of their own, so all conditions keep the same part.
        third = round(236 / 3, 1)
        assert one["column_title"] == LENGTHS and one["focus"] == 5 and one["focus_controls"] == 1
        assert heights("bar", one["chart"]) == [third, third, third, third, third, 0.0, third, 236.0, third]
        assert heights("part", one["chart"]) == heights("kept", one["chart"]) == [third, third, 0.0, third, 0.0, 0.0, third, round(2 * 236 / 3, 1), third]
        assert "number of rows</text>" in one["chart"] and "&lt; " not in one["chart"]  # no bar at an end
        assert "source_characters: characters in the source</text>" in one["chart"]
        # Its quantiles are those of the rows the score keeps: the lengths 1 2 4 7 8 8 9, with the median 7.
        assert "<th class=\"text\">rows at or below</th><th>smallest</th>" in one["column_numbers"] and "<th>median</th>" in one["column_numbers"]
        assert "<td class=\"text\">value, among the 7 rows the conditions on other columns keep</td><td>1</td>" in one["column_numbers"]
        assert one["column_numbers"].count("<td>7</td>") >= 1 and one["column_note"] == "Characters in the source. 10 of 10 rows have a value."
        # The pointer over the bar of length 8 (rows 3, 4 and 8): at once its counts, then the rows it shows, which
        # are the two the score keeps.
        head = "<b>source_characters from 7.5 to 8.5</b>: 3 rows (30.00 %); the conditions on other columns keep 2 of them"
        assert one["tip_at_once"] == head and one["tip"].startswith(head + "<div class=\"example\">") and one["tip_display"] == "block"
        assert one["tip"].count("class=\"example\"") == 2 and one["tip_left"] == "314px"
        assert "alpha, line 4; source_characters 8" in one["tip"] and "beta, line 2; source_characters 8" in one["tip"] and "alpha, line 3;" not in one["tip"]
        assert "&lt;b&gt;alpha&lt;/b&gt; 4" in one["tip"] and "<b>alpha</b>" not in one["tip"]  # text is escaped
        assert one["tip_display_off_a_bar"] == "none" and one["tip_display_after_leaving"] == "none"
        # Only the score has a condition: nothing is said about what it cuts after the others.
        assert one["after"] == [""] * 8 and [bool(text) for text in one["alone"]] == [True] + [False] * 7
        # Two conditions: each box says what its condition cuts of the rows the other keeps (the score: rows 1 and 2;
        # the length: rows 4, 6, 8 and 10).
        assert two["after"][0] == "Of the rows the other conditions keep, it cuts 2." and two["after"][5] == "Of the rows the other conditions keep, it cuts 4."
        assert [text for index, text in enumerate(two["after"]) if index not in (0, 5)] == [""] * 6
        assert two["summary"] == "<b>3</b> of 10 rows kept (30.00 %), <b>7</b> cut (70.00 %)."
        # "At most 5" keeps nothing of the bars of 6 to 9 characters (rows 4, 6, 8 and 10 stay grey); one threshold line.
        assert heights("kept", two["chart"]) == [third, third, 0.0, third, 0.0, 0.0, 0.0, 0.0, 0.0] and two["chart"].count("stroke=\"#d62728\"") == 1
        # The rows that only the column of the chart cuts (the lengths, moved last): rows 4, 6, 8 and 10, by length.
        assert two["focus"] == 5 and two["rows_note"] == "4 rows are cut by source_characters alone; click a heading to sort by it"
        assert listed(two["rows"]) == [(2, 4), (1, 4), (2, 2), (1, 6)] and "<th>cut by</th>" not in two["rows"]
        # A flag in view: its values as a table, with what the conditions on other columns keep (rows 5, 7 and 9:
        # an empty source for 5 and 9), and rows of a bar under the pointer.
        assert flag["column_title"] == "quality.source_is_empty" and flag["chart"].count("<rect class=\"bar\"") == 2
        assert "<th>kept by the conditions on other columns</th><th>kept by all conditions</th>" in flag["column_numbers"]
        assert "<td class=\"text\">false</td><td>8</td><td>80.00 %</td><td>1</td><td>1</td>" in flag["column_numbers"]
        assert "<td class=\"text\">true</td><td>2</td><td>20.00 %</td><td>2</td><td>2</td>" in flag["column_numbers"]
        assert flag["tip"].startswith("<b>source_is_empty is true</b>: 2 rows (20.00 %)<div") and flag["tip"].count("class=\"example\"") == 2
        assert "; source_is_empty true" in flag["tip"]
        # The bars are 236 units tall at most. The lengths have one bar of 3 rows and seven of 1 row: a third of the
        # height each on the plain scale, and log(2) / log(4) = half of it on the logarithmic one.
        assert set(heights("bar", logarithmic["chart"])) == {0.0, 118.0, 236.0} and "number of rows (logarithmic)</text>" in logarithmic["chart"]
        # The scores 1 to 10: 59 bars of the same width up to 9.894, and the bar at the end above holds the score 10. The
        # note and the chart say what it holds; a bar that does not exist shows nothing.
        assert score["column_note"] == "A made-up score between 0 and 1. 10 of 10 rows have a value. The bars at the ends hold the rows above 9.894 (1)."
        assert score["chart"].count("<rect class=\"bar\"") == 60 and "&gt; 9.894</text>" in score["chart"] and score["tip_display"] == "none"
        # Its axis: values from 1 at the start of the range, the last one left to the label of the bar above.
        assert re.findall(r'text-anchor="middle" font-size="11">([^<]*)</text>', score["chart"]) == ["&gt; 9.894", "1", "2.48", "3.96", "5.45", "6.93", "8.41"]
        # The pointer on the first bar (67 fine bins from 1) shows the row of the score 1, and on the bar above the score 10.
        assert first_bar["tip"].startswith("<b>score from 1 to 1.151</b>: 1 rows (10.00 %)<div") and "alpha, line 1; score 1</div>" in first_bar["tip"]
        assert above["tip"].startswith("<b>score above 9.894</b>: 1 rows (10.00 %)<div") and "beta, line 4; score 10</div>" in above["tip"]
        # A bar the column's own condition cuts ("at most 5", the filter of the step): it says what all conditions keep.
        assert own["tip_at_once"] == "<b>source_characters from 7.5 to 8.5</b>: 3 rows (30.00 %); all conditions keep 0"


def test_sliders_cover_the_range_of_the_chart_and_the_wide_ones_follow_the_chart():
    with RunningServer(made_up_scored_pipeline()) as server:
        results = server.pages([
            {"step": "lengths", "preset": "(none)", "click": LENGTHS, "wide": [{"at_most": 5}]},
            {"step": "lengths", "preset": "(none)", "click": "lengths.longer_side"},
            {"step": "lengths", "preset": "(none)", "click": LENGTHS, "wide": [{"at_most": 5}, {"at_most": "any", "at_least": 2}]},
        ])
        if results is None:
            return
        lengths, label, at_least = results
        # With no condition, the stops of the lengths are the whole numbers 1 to 9; those of the score run in round steps
        # of 0.005 from 1 to the last bar of its chart (9.89), not to the score 10, which the bar at the end holds.
        stops = label["stops"]
        assert stops[1] == list(range(1, 10)) and stops[0][:3] == [1, 1.005, 1.01] and stops[0][-1] == 9.89 and len(stops[0]) == 1779
        # With at most 5 characters, the score's chart zooms to the scores those rows have (1 2 5 7 9), and so do its stops.
        assert lengths["stops"][0][0] == 1 and 9 <= lengths["stops"][0][-1] < 9.89
        # A wide slider under the chart sets the condition of the column in view, and the slider in its box shows it.
        assert lengths["wide"] == ["any", "5"] and lengths["positions"][1] == ["any", "5"] and lengths["wide_display"] == "block"
        assert lengths["summary"] == "<b>5</b> of 10 rows kept (50.00 %), <b>5</b> cut (50.00 %)." and lengths["yaml"] == "keep:\n  - {column: lengths.source_characters, at_most: 5}"
        # They run under the bars: the chart's range starts 84 units into its 900 (9.33 %) and ends 14 before its end.
        assert [round(float(value.rstrip("%")), 2) for value in lengths["wide_padding"]] == [9.33, 1.56]
        assert label["wide_display"] == "none"  # a label has no sliders
        assert at_least["wide"] == ["2", "any"] and at_least["positions"][1] == ["2", "any"] and at_least["summary"].startswith("<b>9</b> of 10 rows kept")
        # A threshold beyond the range of the chart is a stop too: the score of at least 9.99 is shown.
    with RunningServer(made_up_scored_pipeline({"top": {"input": "all", "keep": [{"column": "score", "at_least": 9.99}]}})) as server:
        (beyond,) = server.pages([{"step": "quality"}])
        assert beyond["positions"][0] == ["9.99", "any"] and 9.99 in beyond["stops"][0] and beyond["summary"].startswith("<b>1</b> of 10 rows kept")


def test_the_rows_table_pages_through_all_rows():
    # 60 made-up pairs with sources of 1 to 60 characters (row n has n), scored by the real length_statistics step.
    pairs = [("作" * n, "编造的句子") for n in range(1, 61)]
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "conf", "wmt25_jpn-zho.yaml"), encoding="utf-8") as handle:
        entry = next(step for step in yaml.safe_load(handle)["steps"] if step["name"] == "length_statistics")
    pipeline = made_up_pipeline_from_pairs(pairs, [entry], shard_size=16)
    compute_step(pipeline, "length_statistics")
    first = {"step": "length_statistics", "preset": "(none)", "which": "kept", "page_size": 25}
    with RunningServer(pipeline) as server:
        results = server.pages([first, {**first, "page_to": 2}, {**first, "page_number": 2}, {**first, "page_number": 99},
                                {**first, "page_to": 2, "sort_clicks": ["length_statistics.source_characters"]},
                                {**first, "page_to": 2, "click_after": "length_statistics.source_characters"},
                                {"step": "length_statistics", "preset": "(none)", "conditions": [{"column": "length_statistics.length_ratio", "at_most": 2.0}],
                                 "click": "length_statistics.source_characters"}])
        if results is None:
            return
        one, three, two, past_the_end, turned, back, zoomed = results
        lines = lambda page: [line for _, line in listed(page["rows"])]  # noqa: E731
        # Sorted by the column of the chart (the source length, rising): rows 1 to 25, then 51 to 60, then 26 to 50.
        assert one["column_title"] == "length_statistics.source_characters" and lines(one) == list(range(1, 26))
        assert "<span>rows 1–25 of 60</span>" in one["pager"] and "of 3</label>" in one["pager"] and '<option value="25" selected>' in one["pager"]
        assert '<button type="button" data-page="0" title="first page" disabled>' in one["pager"] and '<button type="button" data-page="1" title="next page">' in one["pager"]
        assert lines(three) == list(range(51, 61)) and "<span>rows 51–60 of 60</span>" in three["pager"] and 'data-page="3" title="next page" disabled>' in three["pager"]
        assert lines(two) == list(range(26, 51)) and 'value="2">' in two["pager_top"]
        assert lines(past_the_end) == list(range(51, 61))  # a page past the last is the last
        # A click on a heading goes back to the first page: the same column, turned round, from 60 down.
        assert lines(turned) == list(range(60, 35, -1)) and "<span>rows 1–25 of 60</span>" in turned["pager"]
        # A click on a column (another chart) goes back to the first page, as every change of what is shown does.
        assert lines(back) == list(range(1, 26)) and "<span>rows 1–25 of 60</span>" in back["pager"]
        # The chart of the source lengths when the ratio is at most 2 (sources of up to 10 characters): it zooms to 1 to 10
        # characters, and the bar above holds the other 50 rows. It is cut at the height of the tallest bar (1 row) and
        # says its count.
        assert [round(float(height), 1) for height in re.findall(r'<rect class="bar"[^>]* height="([0-9.]+)"', zoomed["chart"])] == [236.0] * 11
        assert "&gt; 10.5</text>" in zoomed["chart"] and ">50</text>" in zoomed["chart"]
        assert zoomed["column_note"].endswith("The bars at the ends hold the rows above 10.5 (50).")
        # Choosing which rows and how many a page asks the server for the rows only: the counts were asked twice, on
        # opening and for "no conditions".
        assert one["requests"][-2:] == ["/api/rows", "/api/rows"] and one["requests"].count("/api/evaluate") == 2


def test_row_lists_other_steps_and_what_a_step_adds():
    # A copy of the fake step that adds a section to the report.
    steps_dir = tempfile.mkdtemp(prefix="steps_")
    os.makedirs(os.path.join(steps_dir, "fake_score"))
    with open(os.path.join(DEFAULT_STEPS_DIR, "fake_score", "step.py"), encoding="utf-8") as handle:
        source = handle.read()
    source += '''

def _made_up_sections(self, context):
    from dataset_preprocessing.core import report

    return [report.ReportSection("A made-up addition of " + self.name, report.html_table(["name", "rows"], [["made-up <row>", len(context.table)]]))]


FakeScoreStep.report_sections = _made_up_sections
'''
    with open(os.path.join(steps_dir, "fake_score", "step.py"), "w", encoding="utf-8") as handle:
        handle.write(source)
    pipeline = made_up_scored_pipeline()
    filtering.run_filter(pipeline, "lengths", "short")
    report.write_report(pipeline, steps_dir=steps_dir)
    with RunningServer(pipeline, steps_dir) as server:
        results = server.pages([
            {"step": "quality", "search": "?rows=lengths%2Fshort", "conditions": [AT_LEAST_4]},
            {"step": "quality", "rows_list": "lengths/short"},
            {"step": "quality", "search": "?rows=lengths%2Fshort", "extra_step": "lengths"},
            {"step": "quality", "search": "?rows=no_such/row_list"},
        ])
        if results is None:
            return
        on_the_row_list, choosing_rows, adding_a_step, unknown = results
        # The page of quality on the rows that lengths/short kept (rows 1 2 5 7 9): the scores 5, 7 and 9 are at least 4.
        assert on_the_row_list["about"].startswith("Pipeline made_up, step quality. Rows: lengths/short (5 in 2 datasets).")
        assert (on_the_row_list["rows_list"], on_the_row_list["rows_lists"]) == ("lengths/short", ["all", "lengths/short"])
        assert on_the_row_list["summary"] == "<b>3</b> of 5 rows kept (60.00 %), <b>2</b> cut (40.00 %)." and on_the_row_list["asked"]["rows"] == "lengths/short"
        assert on_the_row_list["datasets"] == [[" alpha (3)", True, "chip"], [" beta (2)", True, "chip"]]
        # What the step added when the report job ran is shown on its page, and only its own.
        assert on_the_row_list["sections"] == "<h2>A made-up addition of quality</h2><table>\n<tr><th class=\"text\">name</th><th>rows</th></tr>\n" \
            "<tr><td class=\"text\">made-up &lt;row&gt;</td><td>10</td></tr>\n</table>"
        # Choosing a row list, or another step's columns, opens the page anew on it.
        assert choosing_rows["visited"] == ["/step/quality?rows=lengths%2Fshort"]
        assert adding_a_step["visited"] == ["/step/quality?rows=lengths%2Fshort&with=lengths"]
        # A row list that does not exist: the page says so and shows nothing else.
        assert "no_such/row_list" in unknown["on_opening"]["error"] and unknown["on_opening"]["summary"] == ""

    # A step without values, a filter that uses a column of such a step, and a work folder without the shard text.
    no_quality = reload_with(made_up_scored_pipeline(rows_with_quality=[]), lambda raw: step_entry(raw, "lengths")["filters"].update(
        scored={"input": "all", "keep": [{"column": "quality.score", "at_least": 4}]}))
    with RunningServer(no_quality) as server:
        no_values, uses_it = server.pages([{"step": "quality"}, {"step": "lengths"}])
        assert no_values["on_opening"] == {"error": "Step 'quality' of pipeline 'made_up' has no values yet. Run its compute first.", "summary": "",
                                           "requests": ["/api/describe"]}
        assert uses_it["left_out"] == "No values yet: quality.score" and len(uses_it["positions"]) == 4
        assert uses_it["preset_note"] == "Not shown here: lengths/scored: quality.score has no values yet"
    without_text = made_up_scored_pipeline()
    for name in os.listdir(os.path.join(without_text.work_folder, "shards")):
        if name.endswith((".jpn", ".zho")):
            os.remove(os.path.join(without_text.work_folder, "shards", name))
    with RunningServer(without_text) as server:
        (page,) = server.pages([{"step": "lengths", "click": LENGTHS, "hover": 0}])
        assert page["about"].endswith("The text of the shards is not on this machine, so rows are listed without it.") and page["error"] == ""
        assert page["summary"].startswith("<b>5</b> of 10 rows kept") and re.findall(r"<th(?: [^>]*)?>(.*?)</th>", page["rows"]) == ["row", "cut by", "source_<wbr>characters ▲"]
        assert listed(page["rows"]) == [(2, 4), (1, 3), (1, 4), (2, 2), (1, 6)]  # the cut rows, by length: 7 8 8 8 9
        assert "The text of the shards is not on this machine." in page["tip"] and page["tip"].count("class=\"example\"") == 1


if __name__ == "__main__":
    run_tests(globals())
