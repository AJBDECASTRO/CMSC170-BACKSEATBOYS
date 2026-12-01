# Categorical Naive Bayes over discrete attribute tokens.
#
# Each record becomes one token per attribute, e.g.
#   ('PARTY:KAMPI', 'REGION:...', 'POSITION:COUNCILOR', ..., 'YEAR:2016')
# and every token position gets its own vocabulary. This is the standard
# categorical formulation: P(class) * product over attributes of
# (count(token | class) + k) / (count(class) + k * vocabulary_size).
#
# The earlier version treated every column of the one-hot matrix as an
# independent feature. A 378-category party field then contributed 377 "0"
# tokens per row, which drowned the single informative "1" and left the class
# priors to decide almost every prediction.
import math


def train_naive_bayes(tokens_train, y_train, k=1.0):
    """
    Trains a categorical Naive Bayes model with additive (Laplace) smoothing k.
    Accepts token tuples; vocabulary sizes come from the training split only.
    """
    classes = sorted({int(label) for label in y_train})
    n_positions = len(tokens_train[0])

    class_counts = {c: 0 for c in classes}
    token_counts = {c: [dict() for _ in range(n_positions)] for c in classes}
    vocabularies = [set() for _ in range(n_positions)]

    for tokens, label in zip(tokens_train, y_train):
        class_counts[label] += 1
        for j, token in enumerate(tokens):
            counts = token_counts[label][j]
            counts[token] = counts.get(token, 0) + 1
            vocabularies[j].add(token)

    total_samples = len(tokens_train)
    priors = {c: class_counts[c] / total_samples for c in classes}

    return {
        'classes': classes,
        'priors': priors,
        'class_counts': class_counts,
        'token_counts': token_counts,
        'vocab_sizes': [len(vocab) for vocab in vocabularies],
        'k': k,
    }


def compute_log_posteriors(model, tokens):
    """
    Computes the unnormalized log posterior for each class by summing the
    log-likelihood of every attribute and adding the log class prior.
    Working in log space avoids underflow when many probabilities are multiplied.
    """
    k = model['k']
    scores = {}

    for label in model['classes']:
        score = math.log(model['priors'][label])
        denominator_base = model['class_counts'][label]
        counts_for_class = model['token_counts'][label]

        for j, token in enumerate(tokens):
            count = counts_for_class[j].get(token, 0)
            numerator = count + k
            denominator = denominator_base + k * model['vocab_sizes'][j]
            score += math.log(numerator / denominator)

        scores[label] = score

    return scores


def predict_naive_bayes(model, tokens):
    """
    Predicts the class label with the highest log posterior.
    Ties resolve to the smallest label so results are reproducible.
    """
    scores = compute_log_posteriors(model, tokens)
    best_label = model['classes'][0]
    for label in model['classes'][1:]:
        if scores[label] > scores[best_label]:
            best_label = label
    return best_label


def run_naive_bayes_experiment(tokens_train, y_train, tokens_test, y_test, k=1.0):
    """
    Trains the model on the training tokens and evaluates it against the test
    tokens, returning test accuracy and prediction outputs.
    """
    model = train_naive_bayes(tokens_train, y_train, k=k)

    correct = 0
    predictions = []

    for tokens, truth in zip(tokens_test, y_test):
        pred = predict_naive_bayes(model, tokens)
        predictions.append(pred)
        if pred == truth:
            correct += 1

    accuracy = (correct / len(tokens_test)) * 100
    return accuracy, predictions
