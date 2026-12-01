# k-Nearest Neighbours. The single-point helpers (minkow_distance / predict_knn)
# document the algorithm step by step; run_knn_experiment is the vectorized path
# used for real runs, so the full 86k-row dataset finishes in seconds.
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


def predict_knn(train_x, train_y, test_point, k, p):
    """
    Predicts the target label for a single test point using k-Nearest Neighbors
    by computing distances, sorting, and performing a frequency majority vote.
    Reference implementation: called per test point, so it is O(n*d) in Python.
    """
    distances = []
    freq = {}

    # Calculate distance from test point to every training sample
    for i in range(len(train_x)):
        dist = minkow_distance(test_point, train_x[i], p)
        distances.append((dist, train_y[i]))

    distances.sort()  # Sort distances in ascending order
    k_nearest = distances[:k]  # Select the k nearest neighbors

    # Count occurrences of each class label among the k nearest neighbors
    for item in k_nearest:
        label = item[1]
        freq[label] = freq.get(label, 0) + 1

    # Return the label with the highest frequency count
    max_value = max(freq, key=freq.get)
    return max_value


def run_knn_experiment(X_train, y_train, X_test, y_test, k=5, p=2, chunk_size=500):
    """
    Evaluates k-NN over the whole test set using the expanded squared-distance
    identity  ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b , which turns the inner
    Python loop into a single BLAS matrix multiply per block of test points.

    Test points are processed in chunks so memory stays bounded (a full
    60k x 26k float64 distance matrix alone would be ~12 GB).
    """
    if p != 2:
        # The matmul trick only holds for the Euclidean case; fall back to the
        # reference loop rather than silently returning different distances.
        raise ValueError("run_knn_experiment supports p=2 only; use predict_knn for other p values")

    train = np.asarray(X_train, dtype=np.float64)
    labels = np.asarray(y_train)
    test = np.asarray(X_test, dtype=np.float64)
    truth = np.asarray(y_test)

    n_train = train.shape[0]
    if n_train == 0:
        raise ValueError("training set is empty")
    k = max(1, min(k, n_train))

    # Squared norms of the training points, computed once
    train_sq = np.einsum('ij,ij->i', train, train)
    predictions = np.empty(test.shape[0], dtype=labels.dtype)

    for start in range(0, test.shape[0], chunk_size):
        block = test[start:start + chunk_size]
        block_sq = np.einsum('ij,ij->i', block, block)

        # Pairwise squared Euclidean distances for this block of test points
        dist_sq = block_sq[:, None] + train_sq[None, :] - 2.0 * (block @ train.T)

        if k < n_train:
            nearest = np.argpartition(dist_sq, k - 1, axis=1)[:, :k]
        else:
            nearest = np.broadcast_to(np.arange(n_train), (block.shape[0], n_train))

        for row_no, neighbours in enumerate(nearest):
            # Deterministic tie-break: closest distance first, then lowest label
            order = np.lexsort((labels[neighbours], dist_sq[row_no, neighbours]))
            neighbours = neighbours[order]
            values, counts = np.unique(labels[neighbours], return_counts=True)
            predictions[start + row_no] = values[np.argmax(counts)]

    accuracy = 100.0 * float(np.mean(predictions == truth))
    return accuracy, predictions.tolist()
