# Browser entry point for the live demo.
#
# app.js loads this file and the project modules into Pyodide's virtual
# filesystem, then calls run(). main.py itself is unchanged: the same 5-fold
# pipeline runs, only the number of rows is capped so a browser tab finishes.
#
# Plots are drawn with Matplotlib at the end of a run and returned as base64
# PNG data URIs, so the page shows figures instead of console text.
"""Runs the POLDYNASTY experiments inside Pyodide and reports JSON to the page."""
import base64
import io
import json
import sys
import time
import traceback

import main as experiment
from metrics import build_matplotlib_figures, format_report


class _PageStream:
    """Sends everything print() writes to the page console, line by line."""

    def __init__(self, emit):
        self._emit = emit

    def write(self, text):
        if text and self._emit is not None:
            self._emit(text)

    def flush(self):
        pass


def _emit_from_page():
    """JavaScript installs a callable named __emit in the __main__ globals."""
    import __main__
    return getattr(__main__, '__emit', None)


def _figure_uri(fig, plt):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def build_charts(results, baseline=None):
    """
    Returns two Matplotlib figures as base64 PNG data URIs:
    a grouped metric comparison and one confusion matrix per model.
    """
    import matplotlib.pyplot as plt

    return [
        {'title': title, 'image': _figure_uri(fig, plt)}
        for title, _, fig in build_matplotlib_figures(results, baseline)
    ]


def run(dataset_path='POLDYNASTY_ATENEO_DATASET-Data.csv', sample_limit=2000,
        n_folds=5, charts=True):
    """
    Runs main.main() with a row cap and returns a JSON string for the page:
    {"ok": true, "seconds": 3.1, "baseline": 73.4, "results": [...],
     "charts": [{"title": ..., "image": "data:image/png;base64,..."}]}
    """
    emit = _emit_from_page()
    started = time.perf_counter()

    experiment.DATASET_PATH = dataset_path
    experiment.SAMPLE_LIMIT = int(sample_limit) if sample_limit > 0 else None
    experiment.N_FOLDS = int(n_folds)

    old_stdout = sys.stdout
    if emit is not None:
        sys.stdout = _PageStream(emit)
    try:
        results, baseline = experiment.main(save_png_charts=False)
        charts_data, charts_error = [], None
        if charts:
            if emit is not None:
                emit('BUILDING CHARTS\n')
            # A plotting failure must never hide the metrics that already ran.
            try:
                charts_data = build_charts(results, baseline)
            except Exception:
                charts_error = traceback.format_exc()
        payload = {
            'ok': True,
            'rows': experiment.SAMPLE_LIMIT,
            'seconds': round(time.perf_counter() - started, 1),
            'baseline': round(float(baseline), 2),
            'results': [
                {key: (round(val, 2) if isinstance(val, float) else val)
                 for key, val in result.items()}
                for result in results
            ],
            'charts': charts_data,
            'charts_error': charts_error,
        }
    except Exception:
        payload = {'ok': False, 'error': traceback.format_exc()}
    finally:
        sys.stdout = old_stdout

    return json.dumps(payload)


def report(results, baseline=None):
    """Plain-text table, handy when poking at this file outside the browser."""
    return format_report(results, baseline)
