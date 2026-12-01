# CMSC170-BACKSEATBOYS

Political dynasty prediction on the POLDYNASTY Ateneo dataset (86,235 candidate
records) using three models written from scratch on NumPy: k-Nearest Neighbours,
an Averaged Perceptron, and Categorical Naive Bayes.

## Live demo (GitHub Pages)

**https://ajbdecastro.github.io/CMSC170-BACKSEATBOYS/**

The page runs the actual project modules in your browser with
[Pyodide](https://pyodide.org) — no install and no server. It loads `main.py`,
`data_preprocessing.py`, `knn_model.py`, `perceptron_model.py`,
`naive_bayes_model.py` and `runner.py` into a WebAssembly Python runtime, then
executes the same 5-fold stratified cross-validation, streaming the same console
output you would see locally. Because a full 86k-row run takes minutes of CPU
time, the demo draws a fixed-seed random sample of 1k–16k rows; you can also
upload your own CSV.

To publish it, enable GitHub Pages for this repository under
**Settings → Pages → Build and deployment → Deploy from a branch → `main` / `/ (root)`**.
`index.html`, `styles.css`, `app.js` and `.nojekyll` are already at the root.

## Run locally

```bash
pip install numpy
python3 main.py
```

The full dataset with 5 folds. For a quick smoke run, set `SAMPLE_LIMIT` in
`main.py` (e.g. `5000`). To preview the web page locally:

```bash
python3 -m http.server 8000
# open http://localhost:8000
```

## Files

| File | Purpose |
| --- | --- |
| `main.py` | 5-fold stratified CV: metric selection, k sweep, threshold tuning, smoothing sweep, summary |
| `data_preprocessing.py` | CSV loading, CV-safe encoders / target encoding, feature matrix and Naive Bayes tokens |
| `knn_model.py` | Vectorized, chunked k-NN with Euclidean / Manhattan / cosine distances |
| `perceptron_model.py` | Averaged Perceptron with learning-rate decay and F1 threshold search |
| `naive_bayes_model.py` | Categorical Naive Bayes with additive smoothing |
| `metrics.py` | Accuracy, precision, recall, F1, confusion matrix, majority baseline |
| `runner.py` | Browser entry point used by `app.js` (calls `main.py` with a row cap, returns JSON) |
| `index.html`, `styles.css`, `app.js` | GitHub Pages demo |

Results are reported as out-of-fold predictions over the whole sampled dataset,
so every row is predicted once by a model that never saw it.
