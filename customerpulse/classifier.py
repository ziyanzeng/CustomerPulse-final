"""Sentence TF-IDF + one-vs-rest logistic regression with validation-only tuning."""
from dataclasses import asdict
from pathlib import Path

from .annotations import fingerprint, require_complete
from .evaluation import score
from .extraction import load_rules, make_finding
from .preprocessing import sentences
from .schemas import CATEGORIES


def training_digest(emails, records):
    # Only semantic training inputs; notes and test labels are not model inputs.
    return fingerprint([dict(email=asdict(e), labels=sorted(records[e.email_id]['labels']),
                             evidence=sorted(records[e.email_id]['evidence'], key=lambda v: (v['category'], v['start'], v['end'])))
                        for e in emails])


def sentence_targets(emails, records):
    require_complete(records, [e.email_id for e in emails])
    texts, targets = [], []
    for e in emails:
        gold = {(v['category'], v['start'], v['end']) for v in records[e.email_id]['evidence']}
        for text, start, end in sentences(e.body):
            texts.append(text)
            targets.append([int((c, start, end) in gold) for c in CATEGORIES])
    return texts, targets


def train_model(train, validation, records, *, manifest=None, rules=None):
    import numpy as np
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import FeatureUnion
    if not train or not validation:
        raise ValueError('Nonempty training and validation splits are required')
    if {e.email_id for e in train} & {e.email_id for e in validation} or {e.customer_id for e in train} & {e.customer_id for e in validation}:
        raise ValueError('Training and validation must have disjoint emails and customers')
    texts, targets = sentence_targets(train, records)
    require_complete(records, [e.email_id for e in validation])
    targets = np.asarray(targets)
    if any(len(set(targets[:, i])) < 2 for i in range(len(CATEGORIES))):
        raise ValueError('Every label needs both positive and negative training sentences')
    vectorizer = FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True, max_features=20000)),
        ('character', TfidfVectorizer(analyzer='char', ngram_range=(2, 4), lowercase=True, sublinear_tf=True, max_features=30000)),
    ])
    x = vectorizer.fit_transform(texts)  # vocabulary and IDF see training sentences only
    validation_sentences = [(e.email_id, s) for e in validation for s, _, _ in sentences(e.body)]
    vx = vectorizer.transform([s for _, s in validation_sentences])
    expected = {e.email_id: set(records[e.email_id]['labels']) for e in validation}
    best, trials = None, []
    for c in (0.1, 1.0, 10.0):
        classifier = OneVsRestClassifier(LogisticRegression(C=c, class_weight='balanced', max_iter=1000, random_state=410))
        classifier.fit(x, targets)
        probabilities = classifier.predict_proba(vx)
        for threshold in (0.35, 0.5, 0.65):
            predicted = {e.email_id: set() for e in validation}
            for (eid, _), probs in zip(validation_sentences, probabilities):
                predicted[eid].update(cat for cat, prob in zip(CATEGORIES, probs) if prob >= threshold)
            metrics = score(expected, predicted)
            trial = dict(C=c, threshold=threshold, validation_macro_f1=metrics['macro_f1'], validation_micro_f1=metrics['micro_f1'])
            trials.append(trial)
            rank = (metrics['macro_f1'], metrics['micro_f1'], -abs(threshold - 0.5), -c)
            if best is None or rank > best[0]:
                best = rank, classifier, trial
    from datetime import datetime, timezone
    metadata = dict(created_at=datetime.now(timezone.utc).isoformat(), sklearn_version=sklearn.__version__,
                    features='word 1-2 grams + character 2-4 grams', random_state=410,
                    train_ids=[e.email_id for e in train], validation_ids=[e.email_id for e in validation],
                    train_validation_digest=training_digest(train + validation, records),
                    selection='Validation email macro-F1, then micro-F1; ties prefer threshold .5 and smaller C.',
                    selected=best[2], trials=trials,
                    dataset_identity={k: manifest[k] for k in ('dataset_id', 'version', 'fingerprint')} if manifest else None,
                    split_digest=fingerprint(manifest['entries']) if manifest else None)
    return dict(format_version=1, categories=list(CATEGORIES), vectorizer=vectorizer, classifier=best[1],
                threshold=best[2]['threshold'], rules=load_rules(rules), metadata=metadata)


def save_model(model, path):
    import joblib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path):
    """Only load locally trained/trusted joblib artifacts (pickle is executable)."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'Classifier is not trained: {path}. Train first or use rules.')
    import joblib
    import sklearn
    import pickle
    try:
        model = joblib.load(path)
        if model['format_version'] != 1 or model['categories'] != list(CATEGORIES) or not 0 < model['threshold'] < 1:
            raise ValueError('Unsupported classifier artifact')
        if model['metadata']['sklearn_version'] != sklearn.__version__:
            raise ValueError('Model scikit-learn version differs; recreate the training environment or retrain')
        return model
    except (KeyError, TypeError, OSError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f'Invalid model artifact: {exc}') from exc


def predict_findings(emails, model, *, rules=None):
    if isinstance(model, (str, Path)):
        model = load_model(model)
    rows = [(e, text, start, end) for e in emails for text, start, end in sentences(e.body)]
    if not rows:
        return []
    probabilities = model['classifier'].predict_proba(model['vectorizer'].transform([r[1] for r in rows]))
    return [make_finding(e, cat, text, start, end, model['rules'] if rules is None else rules)
            for (e, text, start, end), probs in zip(rows, probabilities)
            for cat, probability in zip(CATEGORIES, probs) if probability >= model['threshold']]
