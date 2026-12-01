# k-Nearest Neighbours. The single-point helpers (minkow_distance / predict_knn)
# document the algorithm step by step; run_knn_experiment and sweep_knn_k use
# vectorized float32 NumPy math so the full 86k-row dataset finishes quickly.
import numpy as np


def minkow_distance(x, v, p):
    """
    Calculates the Minkowski distance between two feature vectors x and v
    raised to power p (p=2 for Euclidean distance).
    """
    d = 0.0
    for i in range(len(x)):
        # Sum absolute differences raised to the p-th power element-wise
        d += abs(x[i] - v[i]) ** p
    d = d ** (1 / p)  # Take the 1/p-th root
    return d


def predict_knn(train_x, train_y, test_point, k, p, weighted=True):
    """
    Predicts the target label for a single test point using k-Nearest Neighbors
    by computing distances, sorting, and performing a distance-weighted (or
    unweighted majority) vote.
    Reference implementation: called per test point, so it is O(n*d) in Python.
    """
    distances = []
    freq = {}

    for i in range(len(train_x)):
        dist = minkow_distance(test_point, train_x[i], p)
        distances.append((dist, train_y[i]))

    distances.sort()
    k_nearest = distances[:k]

    for dist, label in k_nearest:
        weight = (1.0 / (dist + 1e-6)) if weighted else 1.0
        freq[label] = freq.get(label, 0.0) + weight

    max_value = max(freq, key=freq.get)
    return max_value


def _resolve_metric(p, metric):
    if metric is not None:
        return metric
    if p == 2:
        return 'euclidean'
    if p == 1:
        return 'manhattan'
    raise ValueError(f"Unsupported p={p}; use metric='euclidean', 'manhattan', or 'cosine'")


def _top_k_neighbors(X_train, y_train, X_test, max_k, metric='cosine', chunk_size=1000):
    """
    Computes the nearest max_k training neighbors for every row in X_test once,
    returning sorted (distances, labels) arrays of shape (n_test, max_k).
    """
    train = np.asarray(X_train, dtype=np.float32)
    labels = np.asarray(y_train, dtype=int)
    test = np.asarray(X_test, dtype=np.float32)

    n_train = train.shape[0]
    n_test = test.shape[0]
    if n_train == 0:
        raise ValueError("training set is empty")
    max_k = max(1, min(max_k, n_train))

    if metric == 'cosine':
        train_norm = train / (np.linalg.norm(train, axis=1, keepdims=True) + 1e-8)
        test_norm = test / (np.linalg.norm(test, axis=1, keepdims=True) + 1e-8)
    elif metric == 'euclidean':
        train_sq = np.einsum('ij,ij->i', train, train)
    elif metric == 'manhattan':
        # Identify scaled-binary columns (values in {0, c}) so |a - b| reduces to
        # a fast BLAS dot product; remaining dense columns use column-wise diffs.
        col_max = train.max(axis=0)
        is_two_val = np.all((train == 0.0) | (train == col_max), axis=0) & (col_max > 0.0)
        bin_cols = np.where(is_two_val)[0]
        dense_cols = np.where(~is_two_val)[0]
        if len(bin_cols) > 0:
            col_scales = col_max[bin_cols]
            train_bin = train[:, bin_cols] / col_scales
            test_bin = test[:, bin_cols] / col_scales
            train_bin_sum = train[:, bin_cols].sum(axis=1)
        train_dense = train[:, dense_cols] if len(dense_cols) > 0 else None
        test_dense = test[:, dense_cols] if len(dense_cols) > 0 else None
    else:
        raise ValueError(f"Unknown metric: {metric}")

    top_dists = np.empty((n_test, max_k), dtype=np.float32)
    top_labels = np.empty((n_test, max_k), dtype=labels.dtype)

    for start in range(0, n_test, chunk_size):
        end = min(start + chunk_size, n_test)
        rows = np.arange(end - start)[:, None]

        if metric == 'cosine':
            dists = np.maximum(0.0, 1.0 - (test_norm[start:end] @ train_norm.T))
        elif metric == 'euclidean':
            blk = test[start:end]
            blk_sq = np.einsum('ij,ij->i', blk, blk)
            dist_sq = np.maximum(0.0, blk_sq[:, None] + train_sq[None, :] - 2.0 * (blk @ train.T))
            dists = np.sqrt(dist_sq)
        else:  # manhattan
            if len(bin_cols) > 0:
                blk_b = test_bin[start:end]
                blk_sum = test[start:end, bin_cols].sum(axis=1)
                dists = np.maximum(
                    0.0,
                    blk_sum[:, None] + train_bin_sum[None, :] - 2.0 * ((blk_b * col_scales) @ train_bin.T),
                )
            else:
                dists = np.zeros((end - start, n_train), dtype=np.float32)
            if len(dense_cols) > 0:
                blk_d = test_dense[start:end]
                for c in range(len(dense_cols)):
                    dists += np.abs(blk_d[:, c:c + 1] - train_dense[:, c:c + 1].T)

        if max_k < n_train:
            idx = np.argpartition(dists, max_k - 1, axis=1)[:, :max_k]
        else:
            idx = np.broadcast_to(np.arange(n_train), (end - start, n_train))

        order = np.argsort(dists[rows, idx], axis=1)
        sorted_idx = idx[rows, order]
        top_dists[start:end] = dists[rows, sorted_idx]
        top_labels[start:end] = labels[sorted_idx]

    return top_dists, top_labels


def _vote_from_neighbors(top_dists, top_labels, k, weighted=True):
    """Computes binary predictions (0 or 1) from sorted top-k neighbors."""
    k_dists = top_dists[:, :k]
    k_labels = top_labels[:, :k]
    if not weighted:
        return (k_labels.mean(axis=1) > 0.5).astype(int)
    weights = 1.0 / (k_dists + 1e-6)
    w1 = (weights * k_labels).sum(axis=1)
    w0 = (weights * (1 - k_labels)).sum(axis=1)
    return (w1 > w0).astype(int)


def sweep_knn_k(X_train, y_train, X_test, k_values=range(1, 26, 2), p=2,
                metric=None, weighted=True, chunk_size=1000):
    """
    Computes distances once up to max(k_values) and returns a dict mapping each
    k in k_values to its prediction array.
    """
    metric_name = _resolve_metric(p, metric)
    k_list = list(k_values)
    top_dists, top_labels = _top_k_neighbors(
        X_train, y_train, X_test, max(k_list), metric=metric_name, chunk_size=chunk_size
    )
    return {k: _vote_from_neighbors(top_dists, top_labels, k, weighted=weighted) for k in k_list}


def run_knn_experiment(X_train, y_train, X_test, y_test, k=5, p=2, metric=None,
                       weighted=True, chunk_size=1000):
    """
    Evaluates k-NN over the test set using vectorized chunked distances and
    optional inverse-distance weighting, returning accuracy and predictions.
    """
    metric_name = _resolve_metric(p, metric)
    top_dists, top_labels = _top_k_neighbors(
        X_train, y_train, X_test, k, metric=metric_name, chunk_size=chunk_size
    )
    predictions = _vote_from_neighbors(top_dists, top_labels, k, weighted=weighted)
    truth = np.asarray(y_test, dtype=int)
    accuracy = 100.0 * float(np.mean(predictions == truth))
    return accuracy, predictions.tolist()
