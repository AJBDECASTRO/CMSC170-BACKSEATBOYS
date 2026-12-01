# Runs the complete data loading and preprocessing pipeline: reads the CSV into
# records, fits encoders on the training split only, and transforms records into
# a numeric feature matrix (or a token list for categorical Naive Bayes).
import csv
import random
import numpy as np

# Fields encoded as one-hot blocks (vocabulary is fit on the training split only)
CATEGORICAL_FIELDS = ('party', 'region', 'position', 'province')

# High-cardinality fields compressed into numeric frequency & CV target-encoded columns
FREQUENCY_FIELDS = ('city', 'surname')

# Unscaled numeric columns, standardized with training-split statistics
NUMERIC_FIELDS = ('city_freq', 'city_target', 'surname_freq', 'surname_target', 'year')

# Smoothing strength for target encoding (shrinks rare categories toward class prior)
TARGET_SMOOTHING = 10.0

# Scale factor for one-hot blocks so the 4 binary blocks (L2 norm = 2.0 unscaled)
# don't overwhelm the standardized numeric features in distance/linear models.
ONEHOT_SCALE = 1.0 / (len(CATEGORICAL_FIELDS) ** 0.5)

# A category must appear at least this often to get its own Naive Bayes token;
# rarer values are bucketed so the token vocabulary stays small
TOKEN_MIN_CITY = 50
TOKEN_MIN_SURNAME = 5


def load_dataset(file_path):
    """
    Opens and reads a CSV data file row by row using Python's built-in csv module,
    storing all raw text rows into a list and returning them.
    """
    rows = []
    with open(file_path, mode='r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            rows.append(row)
    return rows


def _clean(value, default='UNKNOWN'):
    """Strips a cell, upper-cases it, and substitutes a default when empty."""
    text = str(value).strip().upper()
    return text if text else default


def extract_features(rows):
    """
    Iterates through raw spreadsheet rows and builds one record dict per row,
    holding the party, region, province, city, position, surname and year,
    alongside the binary 'fat' (dynasty) label.
    """
    records = []
    labels = []

    for i in range(1, len(rows)):
        row = rows[i]

        def cell(idx, default=''):
            return row[idx] if len(row) > idx else default

        record = {
            'party': _clean(cell(2)),
            'region': _clean(cell(3)),
            'province': _clean(cell(4)),
            'city': _clean(cell(5)),
            'position': _clean(cell(6)),
            'surname': _clean(cell(1)),
        }

        year_val = cell(7, '2004')
        try:
            record['year'] = float(year_val)
        except ValueError:
            record['year'] = 2004.0

        fat_val = cell(8, '0')
        try:
            fat = int(float(fat_val))
        except ValueError:
            fat = 0

        records.append(record)
        labels.append(fat)

    return records, labels


def _smoothed_target(key, counts, positives, smoothing, prior):
    """Computes m-estimate smoothed target mean, shrinking rare keys toward prior."""
    count = counts.get(key, 0)
    if count > 0:
        return (positives.get(key, 0) + smoothing * prior) / (count + smoothing)
    return prior


def _compute_oof_targets(records, labels, cv_folds=5, smoothing=TARGET_SMOOTHING, seed=42):
    """
    Computes out-of-fold CV target encodings for city and surname within the
    training split so a training row never uses its own label in its features.
    """
    n = len(records)
    city_te = np.zeros(n, dtype=float)
    surname_te = np.zeros(n, dtype=float)
    if n == 0:
        return city_te, surname_te

    folds = stratified_k_folds(labels, n_splits=cv_folds, seed=seed)
    for f in range(len(folds)):
        val_idx = folds[f]
        tr_idx = np.concatenate([folds[j] for j in range(len(folds)) if j != f])
        if len(tr_idx) == 0:
            continue
        prior = float(sum(labels[i] for i in tr_idx) / len(tr_idx))
        c_cnt, c_pos = {}, {}
        s_cnt, s_pos = {}, {}
        for i in tr_idx:
            r = records[i]
            lbl = int(labels[i])
            c_cnt[r['city']] = c_cnt.get(r['city'], 0) + 1
            c_pos[r['city']] = c_pos.get(r['city'], 0) + lbl
            s_cnt[r['surname']] = s_cnt.get(r['surname'], 0) + 1
            s_pos[r['surname']] = s_pos.get(r['surname'], 0) + lbl
        for i in val_idx:
            r = records[i]
            city_te[i] = _smoothed_target(r['city'], c_cnt, c_pos, smoothing, prior)
            surname_te[i] = _smoothed_target(r['surname'], s_cnt, s_pos, smoothing, prior)

    return city_te, surname_te


def _raw_numeric(records, enc, oof_city=None, oof_surname=None):
    """
    Builds the unscaled numeric columns (city frequency, CV city target,
    surname frequency, CV surname target, year) for a list of records.
    """
    n = len(records)
    city_counts = enc['field_counts']['city']
    city_positives = enc['field_positives']['city']
    surname_counts = enc['field_counts']['surname']
    surname_positives = enc['field_positives']['surname']
    smoothing = enc['smoothing']
    prior = enc['prior']
    n_train = enc['n_train'] if enc['n_train'] else 1

    numeric = np.zeros((n, len(NUMERIC_FIELDS)), dtype=float)
    for i, r in enumerate(records):
        city_freq = city_counts.get(r['city'], 0) / n_train
        city_target = oof_city[i] if oof_city is not None else _smoothed_target(
            r['city'], city_counts, city_positives, smoothing, prior
        )
        surname_freq = surname_counts.get(r['surname'], 0) / n_train
        surname_target = oof_surname[i] if oof_surname is not None else _smoothed_target(
            r['surname'], surname_counts, surname_positives, smoothing, prior
        )
        numeric[i] = (city_freq, city_target, surname_freq, surname_target, r['year'])
    return numeric


def fit_encoders(records, labels, cv_folds=5, seed=42):
    """
    Learns every mapping needed to transform records: one-hot vocabularies,
    frequency tables, CV target encodings for city and surname, and numeric
    standardization statistics. Fit this on the training split only.
    """
    n = len(records)
    enc = {
        'cat_maps': {},
        'field_counts': {},
        'field_positives': {'city': {}, 'surname': {}},
        'numeric_stats': {},
        'token_keep': {},
        'prior': (sum(labels) / n) if n else 0.0,
        'smoothing': TARGET_SMOOTHING,
        'n_train': n,
    }

    for field in CATEGORICAL_FIELDS:
        values = sorted({r[field] for r in records})
        enc['cat_maps'][field] = {v: i for i, v in enumerate(values)}

    for field in FREQUENCY_FIELDS:
        counts = {}
        positives = {}
        for r, label in zip(records, labels):
            val = r[field]
            counts[val] = counts.get(val, 0) + 1
            positives[val] = positives.get(val, 0) + int(label)
        enc['field_counts'][field] = counts
        enc['field_positives'][field] = positives

    # Bucket rare values so Naive Bayes does not pay for a huge token vocabulary
    enc['token_keep']['city'] = {
        c for c, count in enc['field_counts']['city'].items() if count >= TOKEN_MIN_CITY
    }
    enc['token_keep']['surname'] = {
        s for s, count in enc['field_counts']['surname'].items() if count >= TOKEN_MIN_SURNAME
    }

    # Out-of-fold CV target encodings for the training rows (prevents self-leakage)
    oof_city, oof_surname = _compute_oof_targets(
        records, labels, cv_folds=cv_folds, smoothing=TARGET_SMOOTHING, seed=seed
    )
    enc['oof_city'] = oof_city
    enc['oof_surname'] = oof_surname

    # Standardize numeric columns with training-split mean and std
    raw = _raw_numeric(records, enc, oof_city=oof_city, oof_surname=oof_surname)
    means = raw.mean(axis=0) if n else np.zeros(len(NUMERIC_FIELDS))
    stds = raw.std(axis=0) if n else np.ones(len(NUMERIC_FIELDS))
    stds[stds == 0.0] = 1.0
    for j, field in enumerate(NUMERIC_FIELDS):
        enc['numeric_stats'][field] = (means[j], stds[j])

    return enc


def transform(records, enc, is_train=False):
    """
    Converts records into the numeric feature matrix used by k-NN and the
    Perceptron: scaled one-hot blocks for low-cardinality fields plus
    standardized frequency, CV target-encoded city/surname, and year columns.
    """
    n = len(records)
    blocks = []

    for field in CATEGORICAL_FIELDS:
        mapping = enc['cat_maps'][field]
        block = np.zeros((n, len(mapping)), dtype=np.float32)
        for i, r in enumerate(records):
            j = mapping.get(r[field])
            if j is not None:
                block[i, j] = ONEHOT_SCALE
        blocks.append(block)

    use_oof = is_train and n == enc['n_train']
    numeric = _raw_numeric(
        records,
        enc,
        oof_city=enc['oof_city'] if use_oof else None,
        oof_surname=enc['oof_surname'] if use_oof else None,
    )
    for j, field in enumerate(NUMERIC_FIELDS):
        mean, std = enc['numeric_stats'][field]
        numeric[:, j] = (numeric[:, j] - mean) / std
    blocks.append(numeric.astype(np.float32))

    return np.hstack(blocks)


def records_to_tokens(records, enc):
    """
    Converts records into fixed-length token tuples for categorical Naive Bayes:
    one discrete token per attribute, with rare cities/surnames folded into
    OTHER/RARE buckets so the vocabulary stays manageable.
    """
    keep = enc['token_keep']
    tokens = []
    for r in records:
        city = r['city'] if r['city'] in keep['city'] else 'OTHER'
        surname = r['surname'] if r['surname'] in keep['surname'] else 'RARE'
        tokens.append((
            'PARTY:' + r['party'],
            'REGION:' + r['region'],
            'POSITION:' + r['position'],
            'PROVINCE:' + r['province'],
            'CITY:' + city,
            'SURNAME:' + surname,
            'YEAR:' + str(int(r['year'])),
        ))
    return tokens


def stratified_split(labels, test_fraction=0.30, seed=42):
    """
    Returns (train_indices, test_indices) for a shuffled, class-stratified split
    so both sides keep the same class balance as the full dataset.
    """
    rng = random.Random(seed)
    by_class = {}
    for i, label in enumerate(labels):
        by_class.setdefault(int(label), []).append(i)

    train, test = [], []
    for indices in by_class.values():
        rng.shuffle(indices)
        n_test = int(round(len(indices) * test_fraction))
        if len(indices) > 1:
            n_test = max(1, min(n_test, len(indices) - 1))
        test.extend(indices[:n_test])
        train.extend(indices[n_test:])

    rng.shuffle(train)
    rng.shuffle(test)
    return np.array(train, dtype=int), np.array(test, dtype=int)


def stratified_k_folds(labels, n_splits=5, seed=42):
    """
    Returns a list of n_splits index arrays with class-stratified folds so
    every fold preserves the overall dynasty ratio.
    """
    rng = random.Random(seed)
    by_class = {}
    for i, label in enumerate(labels):
        by_class.setdefault(int(label), []).append(i)

    folds = [[] for _ in range(n_splits)]
    for indices in by_class.values():
        rng.shuffle(indices)
        for pos, idx in enumerate(indices):
            folds[pos % n_splits].append(idx)

    for fold in folds:
        rng.shuffle(fold)
    return [np.array(fold, dtype=int) for fold in folds]
