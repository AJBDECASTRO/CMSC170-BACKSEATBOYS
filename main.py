# main.py
import random
import time

import numpy as np

from data_preprocessing import (
    load_dataset,
    extract_features,
    fit_encoders,
    transform,
    records_to_tokens,
    stratified_k_folds,
)
from knn_model import sweep_knn_k
from perceptron_model import run_perceptron_experiment
from naive_bayes_model import run_naive_bayes_experiment
from metrics import (
    evaluate,
    format_bar_chart,
    format_confusion_matrices,
    format_report,
    majority_baseline,
    save_charts,
)

DATASET_PATH = 'POLDYNASTY_ATENEO_DATASET-Data.csv'
N_FOLDS = 5
SEED = 42
SAMPLE_LIMIT = None  # set to e.g. 5000 for a quick smoke run

KNN_K_GRID = list(range(1, 26, 2))  # odd k from 1 to 25
NB_K_GRID = (0.1, 0.5, 1.0, 2.0, 5.0)


def _select_knn_metric(fold_data, labels, max_tune_rows=20000):
    """
    Compares Euclidean (p=2, unweighted & weighted), Manhattan (p=1, weighted),
    and Cosine (weighted) across KNN_K_GRID on a stratified subset of fold 0
    to choose the best distance metric before running full 5-fold CV.
    """
    fd = fold_data[0]
    X_tr, y_tr = fd['X_train'], fd['y_train']
    X_va, y_va = fd['X_val'], fd['y_val']

    if len(X_tr) > max_tune_rows:
        rng = random.Random(SEED)
        tr_sub = sorted(rng.sample(range(len(X_tr)), max_tune_rows))
        va_sub = sorted(rng.sample(range(len(X_va)), min(len(X_va), max_tune_rows // 4)))
        X_tr, y_tr = X_tr[tr_sub], y_tr[tr_sub]
        X_va, y_va = X_va[va_sub], y_va[va_sub]

    candidates = [
        ('euclidean', False, 'p=2 unweighted'),
        ('euclidean', True,  'p=2 weighted'),
        ('manhattan', True,  'p=1 weighted'),
        ('cosine',    True,  'cosine weighted'),
    ]
    best_cfg = ('cosine', True)
    best_f1 = -1.0

    for metric, weighted, label in candidates:
        preds_by_k = sweep_knn_k(
            X_tr, y_tr, X_va, k_values=KNN_K_GRID, metric=metric, weighted=weighted
        )
        top_k, top_res = max(
            ((k, evaluate(label, y_va, preds)) for k, preds in preds_by_k.items()),
            key=lambda item: item[1]['f1'],
        )
        print(f"  {label:<16} best k={top_k:<2} -> acc={top_res['accuracy']:.2f}% "
              f"prec={top_res['precision']:.2f}% rec={top_res['recall']:.2f}% f1={top_res['f1']:.2f}%")
        if top_res['f1'] > best_f1:
            best_f1 = top_res['f1']
            best_cfg = (metric, weighted)

    return best_cfg


def main(save_png_charts=False):
    print("=" * 70)
    print("LOADING AND PREPARING 5-FOLD STRATIFIED CV...")
    print("=" * 70)

    t_start = time.perf_counter()
    records, labels = extract_features(load_dataset(DATASET_PATH))
    labels = np.asarray(labels, dtype=int)

    if SAMPLE_LIMIT and SAMPLE_LIMIT < len(records):
        rng = random.Random(SEED)
        keep = sorted(rng.sample(range(len(records)), SAMPLE_LIMIT))
        records = [records[i] for i in keep]
        labels = labels[keep]

    folds = stratified_k_folds(labels, n_splits=N_FOLDS, seed=SEED)
    fold_data = []
    for f in range(N_FOLDS):
        val_idx = folds[f]
        tr_idx = np.concatenate([folds[j] for j in range(N_FOLDS) if j != f])
        tr_records = [records[i] for i in tr_idx]
        va_records = [records[i] for i in val_idx]
        y_tr, y_va = labels[tr_idx], labels[val_idx]

        enc = fit_encoders(tr_records, y_tr, cv_folds=N_FOLDS, seed=SEED + f)
        fold_data.append({
            'val_idx': val_idx,
            'X_train': transform(tr_records, enc, is_train=True),
            'X_val': transform(va_records, enc, is_train=False),
            'tok_train': records_to_tokens(tr_records, enc),
            'tok_val': records_to_tokens(va_records, enc),
            'y_train': y_tr,
            'y_val': y_va,
        })

    print(f"Total Dataset Rows: {len(records)}")
    print(f"Feature Dimensions: {fold_data[0]['X_train'].shape[1]} (fold 1)")
    print(f"Folds:              {N_FOLDS} stratified (prepared in {time.perf_counter() - t_start:.1f}s)")
    print(f"Dynasty Rate:       {100 * labels.mean():.1f}%\n")

    results = []

    # --- 1. k-Nearest Neighbors (distance metric check + 5-fold CV odd k=1..25) ---
    print("=" * 70)
    print("k-NEAREST NEIGHBORS: DISTANCE METRIC COMPARISON & 5-FOLD CV k SWEEP")
    print("=" * 70)
    t0 = time.perf_counter()
    best_metric, best_weighted = _select_knn_metric(fold_data, labels)
    print(f"Selected k-NN config: metric={best_metric}, weighted={best_weighted}")

    oof_knn_by_k = {k: np.zeros(len(labels), dtype=int) for k in KNN_K_GRID}
    for fd in fold_data:
        preds_by_k = sweep_knn_k(
            fd['X_train'], fd['y_train'], fd['X_val'],
            k_values=KNN_K_GRID, metric=best_metric, weighted=best_weighted,
        )
        for k, preds in preds_by_k.items():
            oof_knn_by_k[k][fd['val_idx']] = preds

    best_k = None
    best_knn_res = None
    for k in KNN_K_GRID:
        res = evaluate(f"k-NN ({best_metric}, k={k})", labels, oof_knn_by_k[k])
        if best_knn_res is None or res['f1'] > best_knn_res['f1']:
            best_k = k
            best_knn_res = res

    print(f"5-fold CV best k={best_k} (completed in {time.perf_counter() - t0:.1f}s)")
    print(f"  acc={best_knn_res['accuracy']:.2f}% prec={best_knn_res['precision']:.2f}% "
          f"rec={best_knn_res['recall']:.2f}% f1={best_knn_res['f1']:.2f}%\n")
    results.append(best_knn_res)

    # --- 2. Averaged Perceptron (5-fold CV with lr decay & F1 threshold sweep) ---
    print("=" * 70)
    print("AVERAGED PERCEPTRON: 5-FOLD CV (lr=0.2, decay=0.1, 25 epochs, F1 threshold)")
    print("=" * 70)
    t0 = time.perf_counter()
    oof_perc = np.zeros(len(labels), dtype=int)
    for f, fd in enumerate(fold_data):
        _, _, preds = run_perceptron_experiment(
            fd['X_train'], fd['y_train'], fd['X_val'], fd['y_val'],
            lr=0.2, bias=0.0, max_iter=25, decay=0.1,
            averaged=True, tune_threshold=True, seed=SEED + f,
        )
        oof_perc[fd['val_idx']] = preds

    perc_res = evaluate('Averaged Perceptron', labels, oof_perc)
    print(f"Completed in {time.perf_counter() - t0:.1f}s")
    print(f"  acc={perc_res['accuracy']:.2f}% prec={perc_res['precision']:.2f}% "
          f"rec={perc_res['recall']:.2f}% f1={perc_res['f1']:.2f}%\n")
    results.append(perc_res)

    # --- 3. Categorical Naive Bayes (5-fold CV smoothing sweep k in 0.1..5.0) ---
    print("=" * 70)
    print("CATEGORICAL NAIVE BAYES: 5-FOLD CV SMOOTHING SWEEP")
    print("=" * 70)
    t0 = time.perf_counter()
    best_nb_res = None
    for k_smooth in NB_K_GRID:
        oof_nb = np.zeros(len(labels), dtype=int)
        for fd in fold_data:
            _, preds = run_naive_bayes_experiment(
                fd['tok_train'], fd['y_train'], fd['tok_val'], fd['y_val'], k=k_smooth
            )
            oof_nb[fd['val_idx']] = preds
        res = evaluate(f"Naive Bayes (k={k_smooth})", labels, oof_nb)
        print(f"  k={k_smooth:<4} -> acc={res['accuracy']:.2f}% prec={res['precision']:.2f}% "
              f"rec={res['recall']:.2f}% f1={res['f1']:.2f}%")
        if best_nb_res is None or res['f1'] > best_nb_res['f1']:
            best_nb_res = res

    print(f"Completed in {time.perf_counter() - t0:.1f}s\n")
    results.append(best_nb_res)

    # --- 4. 5-Fold Out-of-Fold Summary, Tables & Graphs ---
    baseline = majority_baseline(labels.tolist(), labels.tolist())
    print("=" * 70)
    print("5-FOLD STRATIFIED CV SUMMARY (OUT-OF-FOLD ACROSS ALL ROWS)")
    print("=" * 70)
    print(format_report(results, baseline=baseline))
    print()

    print("=" * 70)
    print("CONFUSION MATRICES (ROWS = ACTUAL, COLS = PREDICTED)")
    print("=" * 70)
    print(format_confusion_matrices(results))
    print()

    print("=" * 70)
    print("METRIC COMPARISON BAR GRAPH")
    print("=" * 70)
    print(format_bar_chart(results, baseline=baseline))

    if save_png_charts:
        saved = save_charts(results, baseline=baseline, output_dir='charts')
        if saved:
            print("\nSaved Matplotlib charts:")
            for path in saved:
                print(f"  - {path}")

    return results, baseline


if __name__ == '__main__':
    main(save_png_charts=True)
