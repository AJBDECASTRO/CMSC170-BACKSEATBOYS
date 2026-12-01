# Runs the complete data loading and preprocessing pipeline: reads the CSV into
# records, fits encoders on the training split only, and transforms records into
# a numeric feature matrix (or a token list for categorical Naive Bayes).
import csv
import random
import numpy as np

# Fields encoded as one-hot blocks (vocabulary is fit on the training split only)
CATEGORICAL_FIELDS = ('party', 'region', 'position', 'province')

# High-cardinality fields compressed into a single numeric column instead of
# thousands of near-empty one-hot columns
FREQUENCY_FIELDS = ('city', 'surname')

# Unscaled numeric columns, standardized with training-split statistics
NUMERIC_FIELDS = ('city_freq', 'surname_freq', 'surname_target', 'year')

# Smoothing strength for the surname target encoding
TARGET_SMOOTHING = 20.0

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


def _raw_numeric(records, enc):
    """
    Builds the unscaled numeric columns (city/surname frequency, smoothed
    surname target mean, year) for a list of records.
    """
    n = len(records)
    city_counts = enc['field_counts']['city']
    surname_counts = enc['field_counts']['surname']
    surname_positives = enc['surname_positives']
    smoothing = enc['smoothing']
    prior = enc['prior']
    n_train = enc['n_train'] if enc['n_train'] else 1

    numeric = np.zeros((n, len(NUMERIC_FIELDS)), dtype=float)
    for i, r in enumerate(records):
        city_freq = city_counts.get(r['city'], 0) / n_train
        surname_freq = surname_counts.get(r['surname'], 0) / n_train
        count = surname_counts.get(r['surname'], 0)
        if count > 0:
            # Smoothed target mean: shrinks toward the class prior for rare names
            surname_target = (surname_positives.get(r['surname'], 0) + smoothing * prior) \
                / (count + smoothing)
        else:
            surname_target = prior
        numeric[i] = (city_freq, surname_freq, surname_target, r['year'])
    return numeric


def fit_encoders(records, labels):
    """
    Learns every mapping needed to transform records: one-hot vocabularies,
    frequency tables, the smoothed surname target mean, and year standardization
    statistics. Fit this on the training split only so the test set stays unseen.
    """
    n = len(records)
    enc = {
        'cat_maps': {},
        'field_counts': {},
        'surname_positives': {},
        'numeric_stats': {},
        'token_keep': {},
        'prior': (sum(labels) / n) if n else 0.0,
        'smoothing': TARGET_SMOOTHING,
        'n_train': n,
    }

    for field in CATEGORICAL_FIELDS:
        values = sorted({r[field] for r in records})
        enc['cat_maps'][field] = {v: i for i, v in enumerate(values)}

    for field in ('city', 'surname'):
        counts = {}
        for r in records:
            counts[r[field]] = counts.get(r[field], 0) + 1
        enc['field_counts'][field] = counts

    for r, label in zip(records, labels):
        surname = r['surname']
        enc['surname_positives'][surname] = enc['surname_positives'].get(surname, 0) + label

    # Bucket rare values so Naive Bayes does not pay for a huge token vocabulary
    enc['token_keep']['city'] = {
        c for c, count in enc['field_counts']['city'].items() if count >= TOKEN_MIN_CITY
    }
    enc['token_keep']['surname'] = {
        s for s, count in enc['field_counts']['surname'].items() if count >= TOKEN_MIN_SURNAME
    }

    # Standardize numeric columns with training-split mean and std
    raw = _raw_numeric(records, enc)
    means = raw.mean(axis=0) if n else np.zeros(len(NUMERIC_FIELDS))
    stds = raw.std(axis=0) if n else np.ones(len(NUMERIC_FIELDS))
    stds[stds == 0.0] = 1.0
    for j, field in enumerate(NUMERIC_FIELDS):
        enc['numeric_stats'][field] = (means[j], stds[j])

    return enc


def transform(records, enc):
    """
    Converts records into the numeric feature matrix used by k-NN and the
    Perceptron: one-hot blocks for the low-cardinality fields plus standardized
    frequency/target/year columns.
    """
    n = len(records)
    blocks = []

    for field in CATEGORICAL_FIELDS:
        mapping = enc['cat_maps'][field]
        block = np.zeros((n, len(mapping)), dtype=float)
        for i, r in enumerate(records):
            j = mapping.get(r[field])
            if j is not None:
                block[i, j] = 1.0
        blocks.append(block)

    numeric = _raw_numeric(records, enc)
    for j, field in enumerate(NUMERIC_FIELDS):
        mean, std = enc['numeric_stats'][field]
        numeric[:, j] = (numeric[:, j] - mean) / std
    blocks.append(numeric)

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
        by_class.setdefault(label, []).append(i)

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
