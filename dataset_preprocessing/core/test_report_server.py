"""Tests for core/report_server.py and the page of a step, core/report_page.html.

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

    from dataset_preprocessing.core import report_server
except ImportError as missing:  # an environment installed before the server was added: it is only needed where reports are looked at
    message = f"skipped: the report server's packages are not installed in this environment ({missing}); see core/environment.yaml"
    if __name__ == "__main__":
        print(message)
        sys.exit(0)
    import pytest

    pytest.skip(message, allow_module_level=True)
from dataset_preprocessing.core import filtering  # noqa: E402
from dataset_preprocessing.core.config import DEFAULT_STEPS_DIR  # noqa: E402
from dataset_preprocessing.core.testing_support import (  # noqa: E402
    compute_step,
    made_up_pipeline_from_corpora,
    made_up_pipeline_from_pairs,
    made_up_scored_pipeline,
    real_step_entry,
    run_tests,
)

NODE = shutil.which("node")
HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_page_test_harness.js")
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
    entry = real_step_entry("length_statistics")  # its filter reads all rows here, not those of deduplicate/exact_pair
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


def test_steps_are_ticked_and_a_row_list_is_chosen_in_the_page():
    # quality/good reads lengths/short (rows 1 2 5 7 9, scores 1 2 5 7 9) and keeps a score of at least 4: rows 5 7 9.
    good = {"good": {"input": "lengths/short", "keep": [{"column": "score", "at_least": 4}]}}
    pipeline = made_up_scored_pipeline(good)
    filtering.run_filter(pipeline, "lengths", "short")
    own = ["lengths.score", "lengths.source_characters", "lengths.longer_side", "lengths.source_is_empty"]
    added = ["quality.score", "quality.source_characters", "quality.longer_side", "quality.source_is_empty"]
    with RunningServer(pipeline) as server:
        results = server.pages([
            {"step": "lengths", "preset": "(none)", "conditions": [{"column": LENGTHS, "at_most": 8}], "tick": ["quality"], "untick": ["quality"]},
            {"step": "lengths", "search": "?with=quality", "rows_list": "all"},
        ])
        if results is None:
            return
        alone, together = results
        # The page of lengths alone, its slider moved to at most 8 characters (all rows but row 6, which has 9).
        assert alone["steps"] == [["lengths", True, True], ["quality", False, False]]  # name, ticked, cannot be changed
        assert alone["columns"] == own and alone["rows_lists"] == ["all"] and alone["address"] == "/step/lengths"
        assert alone["summary"].startswith("<b>9</b> of 10 rows kept") and alone["positions"][1] == ["any", "8"]
        # quality ticked: its columns and its filter's condition are added, the slider that was moved stays, and the page
        # moves to the row list of the more restricted step. Of rows 1 2 5 7 9, the scores 5 7 9 are at least 4.
        ticked = alone["after_tick"]
        assert ticked["steps"] == [["lengths", True, True], ["quality", True, False]] and ticked["columns"] == own + added
        assert ticked["positions"][1] == ["any", "8"] and ticked["positions"][4] == ["4", "any"]
        assert ticked["rows_list"] == "lengths/short" and ticked["rows_lists"] == ["all", "lengths/short"]
        assert ticked["summary"] == "<b>3</b> of 5 rows kept (60.00 %), <b>2</b> cut (40.00 %)."
        assert ticked["yaml"] == "keep:\n  - {column: lengths.source_characters, at_most: 8}\n  - {column: quality.score, at_least: 4}"
        assert ticked["address"] == "/step/lengths?with=quality" and ticked["about"].startswith("Pipeline made_up, steps lengths, quality. Rows: lengths/short (5 in")
        # Unticked again: its columns and its condition go, the slider stays, the page is back on all rows.
        unticked = alone["after_untick"]
        assert unticked["steps"] == alone["steps"] and unticked["columns"] == own and unticked["positions"] == alone["positions"]
        assert unticked["rows_list"] == "all" and unticked["address"] == "/step/lengths" and unticked["summary"] == alone["summary"]
        assert unticked["yaml"] == "keep:\n  - {column: lengths.source_characters, at_most: 8}"
        # An address that names a step opens with it ticked and both steps' filters set: at most 5 characters, a score of at least 4.
        assert together["on_opening"]["steps"] == ticked["steps"] and together["on_opening"]["rows_list"] == "lengths/short"
        assert together["positions"][1] == ["any", "5"] and together["positions"][4] == ["4", "any"] and together["summary"].startswith("<b>3</b> of 5 rows kept")
        # Another row list from the rows box: the conditions stay, the counts are of its rows, the address names it.
        on_all = together["after_rows_list"]
        assert on_all["rows_list"] == "all" and on_all["positions"] == together["positions"] and on_all["address"] == "/step/lengths?with=quality&rows=all"
        assert on_all["summary"] == "<b>3</b> of 10 rows kept (30.00 %), <b>7</b> cut (70.00 %)." and on_all["yaml"] == together["yaml"]
    # A step without values has a tick box that cannot be set.
    with RunningServer(made_up_scored_pipeline(rows_with_quality=[])) as server:
        (page,) = server.pages([{"step": "lengths"}])
        assert page["steps"] == [["lengths", True, True], ["quality", False, True]]


def test_the_page_of_the_dataset_selection_opens_with_the_left_out_datasets_not_ticked():
    # Seven made-up rows in three datasets (3, 2 and 2 rows); the filter leaves out file 2, the dataset "second".
    corpora = {
        "first": [("一つ目の文", "第一句"), ("二つ目の文", "第二句"), ("三つ目の文", "第三句")],
        "second": [("四つ目の文", "第四句"), ("五つ目の文", "第五句")],
        "third": [("六つ目の文", "第六句"), ("七つ目の文", "第七句")],
    }
    entry = real_step_entry("dataset_selection")
    entry["filters"]["selected"]["exclude_file_ids"] = [2]
    pipeline = made_up_pipeline_from_corpora(corpora, [entry])
    compute_step(pipeline, "dataset_selection")
    with RunningServer(pipeline) as server:
        results = server.pages([{"step": "dataset_selection"}])
        if results is None:
            return
        (page,) = results
        labels = page["asked"]["conditions"][0]["in"]
        assert page["columns"] == ["dataset_selection.dataset"] and sorted(labels) == ["first", "third"]
        assert len(page["positions"][0]) == 3 and sum(page["positions"][0]) == 2  # two of the three values of the column are ticked
        assert page["summary"] == "<b>5</b> of 7 rows kept (71.43 %), <b>2</b> cut (28.57 %)."
        assert page["yaml"] == "keep:\n  - {column: dataset_selection.dataset, in: [%s]}" % ", ".join('"%s"' % label for label in labels)
        assert listed(page["rows"]) == [(2, 1), (2, 2)]  # the rows that are cut are those of the dataset left out


if __name__ == "__main__":
    run_tests(globals())
