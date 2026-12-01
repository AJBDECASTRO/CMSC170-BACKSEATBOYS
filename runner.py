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
from metrics import format_report

# Chart palette, monochrome black and white to match the page.
CHART_BG = '#000000'
CHART_FG = '#ffffff'
CHART_GRID = '#262626'
METRIC_COLORS = ('#ffffff', '#c4c4c4', '#8a8a8a', '#525252')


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


def _style_axes(ax):
    ax.set_facecolor(CHART_BG)
    ax.tick_params(colors=CHART_FG, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(CHART_GRID)
    ax.grid(True, axis='y', color=CHART_GRID, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def build_charts(results, baseline=None):
    """
    Returns two Matplotlib figures as base64 PNG data URIs:
    a grouped metric comparison and one confusion matrix per model.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    charts = []
    names = [r['name'] for r in results]
    ticks = [name.replace(' (', '\n(') for name in names]

    # --- 1. Accuracy / precision / recall / F1 per model -------------------
    metrics = (('accuracy', 'Accuracy'), ('precision', 'Precision'),
               ('recall', 'Recall'), ('f1', 'F1'))
    fig, ax = plt.subplots(figsize=(9.0, 4.6), facecolor=CHART_BG)
    _style_axes(ax)

    width = 0.8 / len(metrics)
    positions = range(len(results))
    for i, (key, label) in enumerate(metrics):
        values = [r[key] for r in results]
        offsets = [p - 0.4 + width * (i + 0.5) for p in positions]
        bars = ax.bar(offsets, values, width=width * 0.92, label=label,
                      color=METRIC_COLORS[i], edgecolor='none')
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.8, f'{value:.1f}',
                    ha='center', va='bottom', fontsize=7.5, color=METRIC_COLORS[i])

    ax.set_xticks(list(positions), ticks, color=CHART_FG)
    ax.set_ylim(0, 100)
    ax.set_ylabel('score (%)', color=CHART_FG)
    ax.set_title('Out-of-fold model comparison', color=CHART_FG, fontsize=12, pad=12)
    legend = ax.legend(ncol=4, frameon=False, fontsize=9,
                       loc='upper center', bbox_to_anchor=(0.5, -0.16))
    for text in legend.get_texts():
        text.set_color(CHART_FG)
    if baseline is not None:
        line = ax.axhline(baseline, color='#a3a3a3', linestyle='--', linewidth=1.0)
        ax.text(len(results) - 0.45, baseline + 1.2, f'majority baseline {baseline:.1f}%',
                ha='right', va='bottom', fontsize=8, color='#a3a3a3')
        line.set_label('Majority baseline')
    charts.append({'title': 'Model comparison', 'image': _figure_uri(fig, plt)})

    # --- 2. Confusion matrix per model ------------------------------------
    fig, axes = plt.subplots(1, len(results), figsize=(4.0 * len(results), 3.6),
                             facecolor=CHART_BG, squeeze=False)
    for ax, result in zip(axes[0], results):
        matrix = [[result['tn'], result['fp']], [result['fn'], result['tp']]]
        ax.set_facecolor(CHART_BG)
        ax.imshow(matrix, cmap='gray', vmin=0)
        for row in range(2):
            for col in range(2):
                value = matrix[row][col]
                shade = 'black' if value > 0.55 * max(result['tp'], result['tn']) else 'white'
                ax.text(col, row, f'{value:,}', ha='center', va='center',
                        fontsize=11, color=shade)
        ax.set_xticks([0, 1], ['pred 0', 'pred 1'])
        ax.set_yticks([0, 1], ['true 0', 'true 1'])
        ax.tick_params(colors=CHART_FG, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(CHART_GRID)
        ax.set_title(result['name'], color=CHART_FG, fontsize=9.5, pad=8)
    fig.suptitle('Confusion matrices (out-of-fold predictions)',
                 color=CHART_FG, fontsize=11)
    charts.append({'title': 'Confusion matrices', 'image': _figure_uri(fig, plt)})

    return charts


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
        results, baseline = experiment.main()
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
