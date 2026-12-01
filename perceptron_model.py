# Averaged Perceptron with learning-rate decay and F1 threshold tuning.
# On non-linearly-separable data, averaging weights across updates stabilizes
# the decision boundary, while sweeping the decision threshold optimizes F1 on
# the 73/27 imbalanced dataset.
import numpy as np


def train_perceptron(X_train, y_train, learning_rate=0.2, bias_weight=0.0,
                     max_iterations=25, decay=0.1, averaged=True, seed=42):
    """
    Trains a bipolar Perceptron on the training matrix. Samples are shuffled each
    epoch, the learning rate decays as lr / (1 + decay * epoch), and weights are
    optionally averaged across all updates (Averaged Perceptron).
    """
    X = np.asarray(X_train, dtype=np.float64)
    n_samples, n_features = X.shape

    # Prepend bias term x0 = 1.0 to every feature vector
    X_bias = np.hstack([np.ones((n_samples, 1)), X])

    # Map binary target classes (0 -> -1.0, 1 -> 1.0) for bipolar thresholding
    targets = np.where(np.asarray(y_train) == 1, 1.0, -1.0)

    weights = np.zeros(n_features + 1, dtype=np.float64)
    weights[0] = bias_weight
    weight_sum = np.zeros(n_features + 1, dtype=np.float64)
    total_steps = 0

    rng = np.random.default_rng(seed)

    for epoch in range(max_iterations):
        lr_epoch = learning_rate / (1.0 + decay * epoch)
        updates = 0
        for i in rng.permutation(n_samples):
            row = X_bias[i]
            y_pred = 1.0 if row @ weights >= 0.0 else -1.0
            if y_pred != targets[i]:
                weights += lr_epoch * row * (targets[i] - y_pred)
                updates += 1
            if averaged:
                weight_sum += weights
                total_steps += 1
        if updates == 0:  # converged
            break

    if averaged and total_steps > 0:
        return weight_sum / total_steps
    return weights


def find_best_f1_threshold(scores, y_true):
    """
    Sweeps candidate thresholds over the training decision scores and returns
    the threshold that maximizes F1 on the positive (1) class.
    """
    scores = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(y_true, dtype=int) == 1
    candidates = np.quantile(scores, np.linspace(0.05, 0.95, 91))

    best_thresh = 0.0
    best_f1 = -1.0
    for t in candidates:
        pred = scores >= t
        tp = int(np.sum(pred & truth))
        fp = int(np.sum(pred & ~truth))
        fn = int(np.sum(~pred & truth))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(t)
    return best_thresh


def predict_perceptron(weights, test_point, threshold=0.0):
    """
    Predicts the class label for a single test point using trained Perceptron
    weights, mapping the score relative to threshold back to 0 or 1.
    """
    x_values = np.concatenate(([1.0], np.asarray(test_point, dtype=np.float64)))
    return 1 if x_values @ np.asarray(weights) >= threshold else 0


def run_perceptron_experiment(X_train, y_train, X_test, y_test, lr=0.2, bias=0.0,
                              max_iter=25, decay=0.1, averaged=True,
                              tune_threshold=True, seed=42):
    """
    Trains the Averaged Perceptron, optionally sweeps the decision threshold on
    training scores to maximize F1, and evaluates on the test matrix.
    Returns (accuracy, weights, predictions, threshold).
    """
    weights = train_perceptron(
        X_train, y_train,
        learning_rate=lr,
        bias_weight=bias,
        max_iterations=max_iter,
        decay=decay,
        averaged=averaged,
        seed=seed,
    )

    X_train_arr = np.asarray(X_train, dtype=np.float64)
    X_test_arr = np.asarray(X_test, dtype=np.float64)

    threshold = 0.0
    if tune_threshold:
        train_scores = X_train_arr @ weights[1:] + weights[0]
        threshold = find_best_f1_threshold(train_scores, y_train)

    test_scores = X_test_arr @ weights[1:] + weights[0]
    predictions = (test_scores >= threshold).astype(int)

    truth = np.asarray(y_test, dtype=int)
    accuracy = 100.0 * float(np.mean(predictions == truth))
    return accuracy, weights, predictions.tolist()
