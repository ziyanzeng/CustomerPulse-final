"""Sentence TF-IDF + one-vs-rest logistic regression with validation-only tuning."""
from dataclasses import asdict, dataclass
import time
from pathlib import Path

from .annotations import fingerprint, require_complete
from .evaluation import score
from .extraction import load_rules, make_finding, normalize_findings
from .preprocessing import sentences
from .schemas import CATEGORIES


@dataclass(frozen=True)
class TrainingConfig:
    C: float = 1.0
    word_max_ngram: int = 2
    char_min_ngram: int = 2
    char_max_ngram: int = 4
    min_df: int = 1
    word_max_features: int = 20000
    char_max_features: int = 30000
    class_weight: str | None = 'balanced'
    char_weight: float = 1.0

    def __post_init__(self):
        if type(self.char_weight) not in (int,float) or not 0.1 <= self.char_weight <= 10:
            raise ValueError('char_weight must be between 0.1 and 10')
        if type(self.C) not in (int, float) or not 0.001 <= self.C <= 1000:
            raise ValueError('C must be between 0.001 and 1000')
        if self.word_max_ngram not in (1, 2, 3):
            raise ValueError('word_max_ngram must be 1, 2 or 3')
        if not 1 <= self.char_min_ngram <= self.char_max_ngram <= 6:
            raise ValueError('Character n-gram range must be within 1..6')
        for key in ('min_df', 'word_max_features', 'char_max_features'):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f'{key} must be a positive integer')
        if self.class_weight not in (None, 'balanced'):
            raise ValueError('class_weight must be balanced or null')


def validate_threshold(threshold):
    values = threshold.values() if isinstance(threshold, dict) else [threshold]
    if isinstance(threshold, dict) and set(threshold) != set(CATEGORIES):
        raise ValueError('Threshold map must define every category')
    if any(type(t) not in (float, int) or not 0 < t < 1 for t in values):
        raise ValueError('Thresholds must be numbers strictly between 0 and 1')
    return threshold


def cutoff(threshold, category):
    return threshold[category] if isinstance(threshold, dict) else threshold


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


def train_model(train, validation, records, *, manifest=None, rules=None, config=None):
    """Fit on train only. An explicit config fits one candidate; None runs a small grid."""
    import numpy as np
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import FeatureUnion
    started = time.perf_counter()
    cfg = config if isinstance(config, TrainingConfig) else TrainingConfig(**(config or {}))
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
        ('word', TfidfVectorizer(ngram_range=(1, cfg.word_max_ngram), lowercase=True, sublinear_tf=True,
                                min_df=cfg.min_df, max_features=cfg.word_max_features)),
        ('character', TfidfVectorizer(analyzer='char', ngram_range=(cfg.char_min_ngram, cfg.char_max_ngram),
                                     lowercase=True, sublinear_tf=True, min_df=cfg.min_df,
                                     max_features=cfg.char_max_features)),
    ], transformer_weights={'word':1.0,'character':cfg.char_weight})
    x = vectorizer.fit_transform(texts)
    validation_rows = [(e, text, start, end) for e in validation for text, start, end in sentences(e.body)]
    vx = vectorizer.transform([r[1] for r in validation_rows])
    expected = {e.email_id: set(records[e.email_id]['labels']) for e in validation}
    best, trials = None, []
    extraction_rules = load_rules(rules)
    for c in ((cfg.C,) if config is not None else (0.1, 1.0, 10.0)):
        classifier = OneVsRestClassifier(LogisticRegression(C=c, class_weight=cfg.class_weight, max_iter=1000, random_state=410))
        classifier.fit(x, targets)
        probabilities = classifier.predict_proba(vx)
        for threshold in ((0.5,) if config is not None else (0.35, 0.5, 0.65)):
            findings = findings_from_probabilities(validation, validation_rows, probabilities, threshold, extraction_rules)
            predicted = {e.email_id: set() for e in validation}
            for finding in findings:
                predicted[finding.email_id].add(finding.category)
            metrics = score(expected, predicted)
            trial = dict(C=c, threshold=threshold, validation_macro_f1=metrics['macro_f1'], validation_micro_f1=metrics['micro_f1'])
            trials.append(trial)
            rank = (metrics['macro_f1'], metrics['micro_f1'], -abs(threshold - 0.5), -c)
            if best is None or rank > best[0]:
                best = rank, classifier, trial
    from datetime import datetime, timezone
    configuration = dict(asdict(cfg), C=best[2]['C'])
    metadata = dict(created_at=datetime.now(timezone.utc).isoformat(), sklearn_version=sklearn.__version__,
                    features='word and character TF-IDF', training_config=configuration, random_state=410,
                    training_seconds=round(time.perf_counter()-started, 4), feature_count=x.shape[1], sentence_count=len(texts),
                    train_ids=[e.email_id for e in train], validation_ids=[e.email_id for e in validation],
                    train_validation_digest=training_digest(train + validation, records),
                    selection='Explicit user configuration.' if config is not None else 'Validation email macro-F1, then micro-F1; ties prefer threshold .5 and smaller C.',
                    selected=best[2], trials=trials,
                    dataset_identity={k: manifest[k] for k in ('dataset_id', 'version', 'fingerprint')} if manifest else None,
                    split_digest=fingerprint(manifest['entries']) if manifest else None)
    return dict(format_version=1, categories=list(CATEGORIES), vectorizer=vectorizer, classifier=best[1],
                threshold=best[2]['threshold'], rules=extraction_rules, metadata=metadata)


def findings_from_probabilities(emails, rows, probabilities, threshold, rules):
    validate_threshold(threshold)
    findings = [make_finding(e, cat, text, start, end, rules)
                for (e, text, start, end), probs in zip(rows, probabilities)
                for cat, probability in zip(CATEGORIES, probs) if probability >= cutoff(threshold, cat)]
    return normalize_findings(emails, findings, rules)


def predict_probabilities(emails, model):
    rows = [(e, text, start, end) for e in emails for text, start, end in sentences(e.body)]
    if not rows:
        return rows, []
    return rows, model['classifier'].predict_proba(model['vectorizer'].transform([r[1] for r in rows]))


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
        if model['format_version'] != 1 or model['categories'] != list(CATEGORIES) :
            raise ValueError('Unsupported classifier artifact')
        validate_threshold(model['threshold'])
        if model['metadata']['sklearn_version'] != sklearn.__version__:
            raise ValueError('Model scikit-learn version differs; recreate the training environment or retrain')
        return model
    except (KeyError, TypeError, OSError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f'Invalid model artifact: {exc}') from exc


def predict_findings(emails, model, *, rules=None):
    if isinstance(model, (str, Path)):
        model = load_model(model)
    rows, probabilities = predict_probabilities(emails, model)
    return findings_from_probabilities(emails, rows, probabilities, model['threshold'], model['rules'] if rules is None else rules)
