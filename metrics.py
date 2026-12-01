# Evaluation helpers. Accuracy alone hides a lot on this dataset: 73% of
# candidates are not dynasty members, so a model that always predicts 0 already
# looks decent. Precision, recall and F1 are reported alongside it.
from collections import Counter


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
    """Renders evaluation dicts as an aligned table."""
    header = f"{'model':<18}{'acc %':>8}{'prec %':>8}{'rec %':>8}{'f1 %':>8}{'tp':>7}{'fp':>7}{'fn':>7}{'tn':>7}"
    lines = [header, '-' * len(header)]
    for r in results:
        lines.append(
            f"{r['name']:<18}{r['accuracy']:>8.2f}{r['precision']:>8.2f}"
            f"{r['recall']:>8.2f}{r['f1']:>8.2f}"
            f"{r['tp']:>7}{r['fp']:>7}{r['fn']:>7}{r['tn']:>7}"
        )
    if baseline is not None:
        lines.append('-' * len(header))
        lines.append(f"{'majority baseline':<18}{baseline:>8.2f}")
    return '\n'.join(lines)
