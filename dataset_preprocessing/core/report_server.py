"""The report server: one page per step, answered from all rows (features/17_dataset_preprocessing, plan §7).

    python -m dataset_preprocessing.core.report_server <pipeline yaml> [--host <address>] [--port <number>] [--sample]

It runs where the reports are looked at, on the work folder that is there (the cluster's, pulled
with ``sync.sh``), and serves:

    /                 the steps of the pipeline, with a link to each step's page
    /step/<step>      the page of one step (``report_page.html``): its columns, controls to try
                      filters, datasets to select, charts, the rows that are cut
    /api/...          what the page asks: describe, evaluate, rows, bar, quantiles
                      (``core/report_engine.py`` answers them on all rows)

A step's columns are read into memory when a page first shows them (seconds for 27 million rows)
and stay there for every page: another step's page "with the columns of" it reads nothing again.

The pages show rows of the data. The server therefore answers this machine only unless ``--host``
says otherwise, loads nothing from outside, and writes no row to its log.
"""

from __future__ import annotations

import argparse
import html
import os
import sys
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from dataset_preprocessing.core import rows as rows_module
from dataset_preprocessing.core.config import DEFAULT_STEPS_DIR, ConfigError, PipelineConfig, load_pipeline
from dataset_preprocessing.core.filtering import FilterError
from dataset_preprocessing.core.report_engine import ColumnStore, EngineError, StepPage
from dataset_preprocessing.core.step import StepError, load_step
from dataset_preprocessing.core.store import StoreError

PAGE_TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_page.html")
TITLE_PLACEHOLDER = "__REPORT_TITLE__"
PAGES_KEPT = 2  # the last states of this many pages stay in memory; the columns are kept once, for all pages
DEFAULT_HOST, DEFAULT_PORT = "127.0.0.1", 8000
REQUEST_ERRORS = (EngineError, FilterError, StoreError, StepError, ConfigError, rows_module.RowListError)


class State(BaseModel):
    """What a page is looking at: a step (with the columns of other steps added to it), a row list, datasets, conditions."""

    step: str
    extra: List[str] = []
    rows: Optional[str] = None  # None: the row list the step's page opens on
    datasets: Optional[List[str]] = None  # None: all of them
    conditions: List[Dict[str, Any]] = []


class RowsRequest(State):
    which: str = "cut"
    sort: Optional[str] = None
    descending: bool = False
    only: Optional[str] = None
    offset: int = 0
    limit: int = 50


class BarRequest(State):
    column: str
    slots: List[int]  # the first and the last slot of the bar, as evaluate gave them


class QuantilesRequest(State):
    column: str


class Pages:
    """The step pages that are in use. They share one store of columns, so a step's columns are read once."""

    def __init__(self, pipeline: PipelineConfig, steps_dir: str = DEFAULT_STEPS_DIR) -> None:
        self.pipeline, self.steps_dir = pipeline, steps_dir
        self.store = ColumnStore(pipeline, steps_dir)
        self._loaded: "OrderedDict[Tuple[str, Tuple[str, ...]], StepPage]" = OrderedDict()
        self._lock = threading.Lock()

    def of(self, step: str, extra: Sequence[str] = ()) -> StepPage:
        key = (step, tuple(dict.fromkeys(extra)))
        with self._lock:  # one page is loaded at a time; a second request for it waits and finds it
            if key not in self._loaded:
                self._loaded[key] = StepPage(self.pipeline, step, key[1], self.steps_dir, store=self.store)
                while len(self._loaded) > PAGES_KEPT:
                    self._loaded.popitem(last=False)
            self._loaded.move_to_end(key)
            return self._loaded[key]


def index_page(pipeline: PipelineConfig, steps_dir: str = DEFAULT_STEPS_DIR) -> str:
    """The first page: the steps of the pipeline, each with a link to its page."""
    lines = []
    for step_config in pipeline.steps:
        step = load_step(step_config, pipeline, steps_dir)
        name = html.escape(step_config.name)
        columns = ", ".join(html.escape(column) for column, declared in step.columns.items() if declared.report)
        filters = ", ".join(html.escape(filter_name) for filter_name in step_config.filters)
        lines.append(f'<tr><td><a href="/step/{name}">{name}</a></td><td>{html.escape(step_config.type)}</td><td>{columns}</td><td>{filters}</td></tr>')
    title = html.escape(f"Pipeline {pipeline.name}")
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{title}</title>\n"
        "<style>body { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; margin: 2em; color: #1a1a1a; }"
        " table { border-collapse: collapse; } th, td { border: 1px solid #d0d0d0; padding: 0.3em 0.7em; text-align: left; vertical-align: top; }"
        " th { background: #f0f0f0; } p { color: #555; }</style>\n</head>\n<body>\n"
        f"<h1>{title}</h1>\n<p>Work folder: {html.escape(pipeline.work_folder)}. The pages show rows of the data: keep them off shared screens and services.</p>\n"
        "<table>\n<tr><th>step</th><th>type</th><th>columns</th><th>filters</th></tr>\n" + "\n".join(lines) + "\n</table>\n</body>\n</html>\n"
    )


def create_app(pipeline: PipelineConfig, steps_dir: str = DEFAULT_STEPS_DIR) -> FastAPI:
    """The server of one pipeline."""
    app = FastAPI(title=f"Report pages of {pipeline.name}", docs_url=None, redoc_url=None, openapi_url=None)
    pages = Pages(pipeline, steps_dir)
    step_names = [step.name for step in pipeline.steps]

    def answer(request: State, ask) -> Dict[str, Any]:
        try:
            return ask(pages.of(request.step, request.extra))
        except REQUEST_ERRORS as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return index_page(pipeline, steps_dir)

    @app.get("/step/{step}", response_class=HTMLResponse)
    def step_page(step: str) -> str:
        if step not in step_names:
            raise HTTPException(status_code=404, detail=f"Pipeline '{pipeline.name}' has no step '{step}'.")
        with open(PAGE_TEMPLATE, encoding="utf-8") as handle:
            return handle.read().replace(TITLE_PLACEHOLDER, html.escape(f"{pipeline.name}: {step}"))

    @app.post("/api/describe")
    def describe(request: State) -> Dict[str, Any]:
        return answer(request, lambda page: page.describe(request.rows))

    @app.post("/api/evaluate")
    def evaluate(request: State) -> Dict[str, Any]:
        return answer(request, lambda page: page.evaluate(request.rows, request.datasets, request.conditions))

    @app.post("/api/rows")
    def rows(request: RowsRequest) -> Dict[str, Any]:
        return answer(request, lambda page: page.rows(
            request.rows, request.datasets, request.conditions, which=request.which, sort=request.sort, descending=request.descending, only=request.only,
            offset=request.offset, limit=request.limit,
        ))

    @app.post("/api/bar")
    def bar(request: BarRequest) -> Dict[str, Any]:
        return answer(request, lambda page: page.bar(request.column, request.slots, request.rows, request.datasets, request.conditions))

    @app.post("/api/quantiles")
    def quantiles(request: QuantilesRequest) -> Dict[str, Any]:
        return answer(request, lambda page: page.quantiles(request.column, request.rows, request.datasets, request.conditions))

    return app


def main(arguments: Optional[Sequence[str]] = None) -> int:
    """``python -m dataset_preprocessing.core.report_server <pipeline yaml> [--host <address>] [--port <number>] [--sample]``."""
    parser = argparse.ArgumentParser(prog="python -m dataset_preprocessing.core.report_server")
    parser.add_argument("pipeline_yaml")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"the address to answer on; default {DEFAULT_HOST}: this machine only")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"default {DEFAULT_PORT}")
    parser.add_argument("--sample", action="store_true", help="address the sample (also: SAMPLE=1)")
    options = parser.parse_args(arguments)
    try:
        pipeline = load_pipeline(options.pipeline_yaml, sample=True if options.sample else None)
        app = create_app(pipeline)
    except REQUEST_ERRORS as error:
        print(f"serve: {error}", file=sys.stderr)
        return 1
    shown = "127.0.0.1" if options.host in ("0.0.0.0", "::") else options.host
    print(f"Report pages of pipeline '{pipeline.name}': http://{shown}:{options.port}/   (Ctrl-C stops the server)")
    if options.host == DEFAULT_HOST:
        print("They show rows of the data. The server answers this machine only.", flush=True)
    else:
        print(f"They show rows of the data, and the server answers every machine that can reach {options.host}:{options.port}.", flush=True)
    uvicorn.run(app, host=options.host, port=options.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
