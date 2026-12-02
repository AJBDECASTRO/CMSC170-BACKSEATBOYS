# Evaluation helpers. Accuracy alone hides a lot on this dataset: 73% of
# candidates are not dynasty members, so a model that always predicts 0 already
# looks decent. Precision, recall, F1, confusion matrix tables, terminal graphs,
# and Matplotlib charts are provided here.
from collections import Counter
import os


CHART_BG = '#000000'
CHART_FG = '#ffffff'
CHART_GRID = '#262626'
METRIC_COLORS = ('#ffffff', '#c4c4c4', '#8a8a8a', '#525252')


def evaluate(name, y_true, y_pred, positive=1):
    """
    Returns accuracy plus precision/recall/F1 for the positive (dynasty) class
    and the 2x2 confusion matrix counts.
    """
    tp = fp = fn = tn = 0
    for truth, pred in zip(y_true, y_pred):
        if truth == positive and pred == positive:
            tp += 1
        elif truth != positive and pred == positive:
            fp += 1
        elif truth == positive and pred != positive:
            fn += 1
        else:
            tn += 1

    total = len(y_true)
    accuracy = 100.0 * (tp + tn) / total if total else 0.0
    precision = 100.0 * tp / (tp + fp) if (tp + fp) else 0.0
    recall = 100.0 * tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        'name': name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
    }


def majority_baseline(y_train, y_test):
    """
    Accuracy of always predicting the most frequent training class.
    Any model below this line is worse than doing nothing.
    """
    if not y_train:
        return 0.0
    majority = Counter(y_train).most_common(1)[0][0]
    correct = sum(1 for label in y_test if label == majority)
    return 100.0 * correct / len(y_test) if y_test else 0.0


def format_report(results, baseline=None):
    """Renders evaluation dicts as an aligned summary table."""
    header = f"{'model':<22}{'acc %':>8}{'prec %':>8}{'rec %':>8}{'f1 %':>8}{'tp':>7}{'fp':>7}{'fn':>7}{'tn':>7}"
    lines = [header, '-' * len(header)]
    for r in results:
        lines.append(
            f"{r['name']:<22}{r['accuracy']:>8.2f}{r['precision']:>8.2f}"
            f"{r['recall']:>8.2f}{r['f1']:>8.2f}"
            f"{r['tp']:>7}{r['fp']:>7}{r['fn']:>7}{r['tn']:>7}"
        )
    if baseline is not None:
        lines.append('-' * len(header))
        lines.append(f"{'majority baseline':<22}{baseline:>8.2f}")
    return '\n'.join(lines)


def format_confusion_matrices(results):
    """Renders a formatted 2x2 confusion matrix table for each evaluated model."""
    blocks = []
    border = "+------------+------------+------------+"
    for r in results:
        lines = [
            f"{r['name']}",
            border,
            f"| {'':<10} | {'Pred 0':>10} | {'Pred 1':>10} |",
            border,
            f"| {'Actual 0':<10} | {r['tn']:>10,} | {r['fp']:>10,} |",
            f"| {'Actual 1':<10} | {r['fn']:>10,} | {r['tp']:>10,} |",
            border,
        ]
        blocks.append('\n'.join(lines))
    return '\n\n'.join(blocks)


def format_bar_chart(results, baseline=None, bar_width=32):
    """Renders a horizontal Unicode bar graph comparing model metrics in the CLI."""
    metric_defs = (
        ('accuracy', 'Accuracy'),
        ('precision', 'Precision'),
        ('recall', 'Recall'),
        ('f1', 'F1-Score'),
    )
    sections = []
    for r in results:
        lines = [r['name']]
        for key, label in metric_defs:
            val = max(0.0, min(100.0, r[key]))
            filled = round((val / 100.0) * bar_width)
            bar = '█' * filled + '░' * (bar_width - filled)
            lines.append(f"  {label:<10} [{bar}] {val:6.2f}%")
        sections.append('\n'.join(lines))

    if baseline is not None:
        val = max(0.0, min(100.0, baseline))
        filled = round((val / 100.0) * bar_width)
        bar = '█' * filled + '░' * (bar_width - filled)
        sections.append(f"Majority Baseline (all 0s)\n  {'Accuracy':<10} [{bar}] {val:6.2f}%")

    return '\n\n'.join(sections)


def _style_axes(ax):
    ax.set_facecolor(CHART_BG)
    ax.tick_params(colors=CHART_FG, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(CHART_GRID)
    ax.grid(True, axis='y', color=CHART_GRID, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def build_matplotlib_figures(results, baseline=None):
    """
    Builds Matplotlib figures for model comparison and confusion matrices.
    Returns a list of (title, filename, figure) tuples; caller saves/closes figures.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figures = []
    names = [r['name'] for r in results]
    ticks = [name.replace(' (', '\n(') for name in names]

    # --- 1. Accuracy / precision / recall / F1 per model -------------------
    metric_defs = (
        ('accuracy', 'Accuracy'),
        ('precision', 'Precision'),
        ('recall', 'Recall'),
        ('f1', 'F1'),
    )
    fig, ax = plt.subplots(figsize=(9.0, 4.6), facecolor=CHART_BG)
    _style_axes(ax)

    width = 0.8 / len(metric_defs)
    positions = range(len(results))
    for i, (key, label) in enumerate(metric_defs):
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
    figures.append(('Model comparison', 'model_comparison.png', fig))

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
    figures.append(('Confusion matrices', 'confusion_matrices.png', fig))

    return figures


def save_charts(results, baseline=None, output_dir='charts'):
    """
    Saves Matplotlib comparison & confusion matrix PNGs to output_dir.
    Returns list of saved file paths, or [] if matplotlib is unavailable.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    os.makedirs(output_dir, exist_ok=True)
    saved = []
    for _, filename, fig in build_matplotlib_figures(results, baseline):
        path = os.path.join(output_dir, filename)
        fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
        plt.close(fig)
        saved.append(path)
    return saved
