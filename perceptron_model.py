# Bipolar Perceptron. Each weight update is a single vectorized NumPy operation,
# so the full dataset trains in seconds instead of minutes.
import numpy as np


def train_perceptron(X_train, y_train, learning_rate=0.05, bias_weight=0.0,
                     max_iterations=20, seed=42):
    """
    Trains a bipolar Perceptron on the training matrix. Samples are shuffled each
    epoch and weights are updated online, one misclassified sample at a time,
    until the epoch produces no errors or max_iterations is reached.
    """
    X = np.asarray(X_train, dtype=np.float64)
    n_samples, n_features = X.shape

    # Prepend bias term x0 = 1.0 to every feature vector
    X_bias = np.hstack([np.ones((n_samples, 1)), X])

    # Map binary target classes (0 -> -1.0, 1 -> 1.0) for bipolar thresholding
    targets = np.where(np.asarray(y_train) == 1, 1.0, -1.0)

    weights = np.zeros(n_features + 1, dtype=np.float64)
    weights[0] = bias_weight
    rng = np.random.default_rng(seed)

    for _ in range(max_iterations):
        updates = 0
        for i in rng.permutation(n_samples):
            row = X_bias[i]
            # Linear combination v = sum(x_i * w_i), then bipolar step function
            y_pred = 1.0 if row @ weights >= 0.0 else -1.0
            if y_pred != targets[i]:
                # w = w + r * x * (d - y)
                weights += learning_rate * row * (targets[i] - y_pred)
                updates += 1
        if updates == 0:  # converged
            break

    return weights


def predict_perceptron(weights, test_point):
    """
    Predicts the class label for a single test point using trained Perceptron
    weights, mapping the bipolar output back to standard binary space (0 or 1).
    """
    x_values = np.concatenate(([1.0], np.asarray(test_point, dtype=np.float64)))
    return 1 if x_values @ np.asarray(weights) >= 0.0 else 0


def run_perceptron_experiment(X_train, y_train, X_test, y_test, lr=0.05, bias=0.0,
                              max_iter=20, seed=42):
    """
    Trains the Perceptron and scores the whole test matrix in one pass,
    returning test accuracy, final weights, and prediction outputs.
    """
    weights = train_perceptron(X_train, y_train, learning_rate=lr,
                               bias_weight=bias, max_iterations=max_iter, seed=seed)

    X_test = np.asarray(X_test, dtype=np.float64)
    # One matrix-vector product for every test point at once
    scores = X_test @ weights[1:] + weights[0]
    predictions = (scores >= 0.0).astype(int)

    truth = np.asarray(y_test)
    accuracy = 100.0 * float(np.mean(predictions == truth))
    return accuracy, weights, predictions.tolist()
