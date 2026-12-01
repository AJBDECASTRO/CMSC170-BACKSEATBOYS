# main.py
from data_preprocessing import preprocess_pipeline
from knn_model import run_knn_experiment
from perceptron_model import run_perceptron_experiment
from naive_bayes_model import run_naive_bayes_experiment


def confusion_counts(y_true, y_pred):
    tp = fp = tn = fn = 0
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            tp += 1
        elif t == 0 and p == 1:
            fp += 1
        elif t == 0 and p == 0:
            tn += 1
        else:
            fn += 1
    return tp, fp, tn, fn
 
 
def accuracy(y_true, y_pred):
    tp, fp, tn, fn = confusion_counts(y_true, y_pred)
    return (tp + tn) / (tp + fp + tn + fn)
 
 
def precision(y_true, y_pred):
    tp, fp, _, _ = confusion_counts(y_true, y_pred)
    return tp / (tp + fp)
 
 
def recall(y_true, y_pred):
    tp, _, _, fn = confusion_counts(y_true, y_pred)
    return tp / (tp + fn)
 
 
def f1_score(y_true, y_pred):
    p, r = precision(y_true, y_pred), recall(y_true, y_pred)
    return 2 * p * r / (p + r)
 
 
def all_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred),
        "recall": recall(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }

def oversample_minority(X, y):
    pos = [i for i, v in enumerate(y) if v == 1]
    if not pos:
        return list(X), list(y)
    factor = max(1, round((len(y) - len(pos)) / len(pos)))
    X_new, y_new = list(X), list(y)
    for _ in range(factor - 1):
        for i in pos:
            X_new.append(X[i])
            y_new.append(1)
    return X_new, y_new


print("=" * 60)
print("LOADING AND PREPROCESSING DATASET...")
print("=" * 60)

# 1. Load dataset and execute the preprocessing pipeline
X, y, metadata, parties, regions, positions, years = preprocess_pipeline('POLDYNASTY_ATENEO_DATASET-Data.csv')

sample_limit = 1000  
X = X[:sample_limit]
y = y[:sample_limit]
# ------------------------

# 2. Perform a direct sequential split (70% train, 30% test)
dataset_size = X.shape[0]
train_size = round(dataset_size * 0.80)

X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

print(f"Total Dataset Rows: {dataset_size}")
print(f"Training Rows:      {train_size}")
print(f"Testing Rows:       {dataset_size - train_size}\n")

# --- 3. Run k-Nearest Neighbors (k-NN) Experiment ---
print("=" * 60)
print("EXECUTING k-NEAREST NEIGHBORS (k=5, p=2)...")
print("=" * 60)
knn_acc, knn_preds = run_knn_experiment(X_train, y_train, X_test, y_test, k=5, p=2)
print(f"k-NN Test Accuracy: {knn_acc:.2f}%")
print(f"Sample k-NN Predictions (first 5): {knn_preds[:5]}")
print()

# --- 4. Run Perceptron Experiment ---
print("=" * 60)
print("EXECUTING PERCEPTRON (lr=0.01, bias=0.1)...")
print("=" * 60)
perceptron_acc, final_weights, perceptron_preds = run_perceptron_experiment(
    X_train, y_train, X_test, y_test, lr=0.01, bias=0.1, max_iter=5
)
print(f"Perceptron Test Accuracy: {perceptron_acc:.2f}%")
print(f"Sample Perceptron Predictions (first 5): {perceptron_preds[:5]}")
print()

# --- 5. Run Naive Bayes Experiment ---
print("=" * 60)
print("EXECUTING NAIVE BAYES (Laplace smoothing k=1.0)...")
print("=" * 60)
X_train_nb, y_train_nb = oversample_minority(X_train.tolist(), y_train.tolist())
nb_acc, nb_preds = run_naive_bayes_experiment(X_train_nb, y_train_nb, X_test, y_test, k=10.0)
print(f"Naive Bayes Test Accuracy: {nb_acc:.2f}%")
print(f"Sample Naive Bayes Predictions (first 5): {nb_preds[:5]}")
print("=" * 60)

# --- 6. Evaluation Metrics ---
print("=" * 60)
print("EVALUATION METRICS")
print("=" * 60)
y_test_list = [int(v) for v in y_test]
print(f"Test set: {len(y_test_list)} rows, {sum(y_test_list)} fat dynasty (class 1)\n")
 
all_preds = {
    "k-NN": knn_preds,
    "Perceptron": perceptron_preds,
    "Naive Bayes": nb_preds,
}
 
print(f"{'Method':<14}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>9}")
for name, preds in all_preds.items():
    m = all_metrics(y_test_list, preds)
    print(f"{name:<14}{m['accuracy']:>10.4f}{m['precision']:>11.4f}{m['recall']:>9.4f}{m['f1']:>9.4f}")
 
print()
for name, preds in all_preds.items():
    tp, fp, tn, fn = confusion_counts(y_test_list, preds)
    print(f"{name}: TP={tp} FP={fp} TN={tn} FN={fn}")
print("=" * 60)