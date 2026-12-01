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
    stratified_split,
)
from knn_model import run_knn_experiment
from perceptron_model import run_perceptron_experiment
from naive_bayes_model import run_naive_bayes_experiment
from metrics import evaluate, format_report, majority_baseline

DATASET_PATH = 'POLDYNASTY_ATENEO_DATASET-Data.csv'
TEST_FRACTION = 0.30
SEED = 42
SAMPLE_LIMIT = None  # set to e.g. 2000 for a quick smoke run


def main():
    print("=" * 60)
    print("LOADING AND PREPROCESSING DATASET...")
    print("=" * 60)

    # 1. Load dataset: one record per candidate-year row
    records, labels = extract_features(load_dataset(DATASET_PATH))
    labels = np.asarray(labels, dtype=int)

    if SAMPLE_LIMIT and SAMPLE_LIMIT < len(records):
        rng = random.Random(SEED)
        keep = sorted(rng.sample(range(len(records)), SAMPLE_LIMIT))
        records = [records[i] for i in keep]
        labels = labels[keep]

    # 2. Shuffled, class-stratified split (no more sequential slicing)
    train_idx, test_idx = stratified_split(labels, TEST_FRACTION, SEED)
    train_records = [records[i] for i in train_idx]
    test_records = [records[i] for i in test_idx]
    y_train, y_test = labels[train_idx], labels[test_idx]

    # 3. Fit every mapping on the training split only, then transform both sides
    enc = fit_encoders(train_records, y_train)
    X_train = transform(train_records, enc)
    X_test = transform(test_records, enc)
    tokens_train = records_to_tokens(train_records, enc)
    tokens_test = records_to_tokens(test_records, enc)

    print(f"Total Dataset Rows: {len(records)}")
    print(f"Feature Dimensions: {X_train.shape[1]}")
    print(f"Training Rows:      {len(train_idx)}")
    print(f"Testing Rows:       {len(test_idx)}")
    print(f"Dynasty Rate:       train {100 * y_train.mean():.1f}% / test {100 * y_test.mean():.1f}%\n")

    results = []

    # --- 4. k-Nearest Neighbors (k=5, Euclidean) ---
    print("=" * 60)
    print("EXECUTING k-NEAREST NEIGHBORS (k=15, p=2)...")
    print("=" * 60)
    start = time.perf_counter()
    knn_acc, knn_preds = run_knn_experiment(X_train, y_train, X_test, y_test, k=15, p=2)
    print(f"Completed in {time.perf_counter() - start:.1f}s")
    results.append(evaluate('k-NN', y_test, knn_preds))
    print(f"Sample k-NN Predictions (first 5): {knn_preds[:5]}\n")

    # --- 5. Perceptron ---
    print("=" * 60)
    print("EXECUTING PERCEPTRON (lr=0.05, 10 epochs, shuffled)...")
    print("=" * 60)
    start = time.perf_counter()
    perceptron_acc, final_weights, perceptron_preds = run_perceptron_experiment(
        X_train, y_train, X_test, y_test, lr=0.05, bias=0.0, max_iter=10
    )
    print(f"Completed in {time.perf_counter() - start:.1f}s")
    results.append(evaluate('Perceptron', y_test, perceptron_preds))
    print(f"Sample Perceptron Predictions (first 5): {perceptron_preds[:5]}\n")

    # --- 6. Naive Bayes (categorical, Laplace smoothing) ---
    print("=" * 60)
    print("EXECUTING NAIVE BAYES (categorical, k=1.0)...")
    print("=" * 60)
    start = time.perf_counter()
    nb_acc, nb_preds = run_naive_bayes_experiment(tokens_train, y_train, tokens_test, y_test, k=1.0)
    print(f"Completed in {time.perf_counter() - start:.1f}s")
    results.append(evaluate('Naive Bayes', y_test, nb_preds))
    print(f"Sample Naive Bayes Predictions (first 5): {nb_preds[:5]}\n")

    # --- 7. Summary ---
    baseline = majority_baseline(y_train.tolist(), y_test.tolist())
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(format_report(results, baseline=baseline))


if __name__ == '__main__':
    main()
