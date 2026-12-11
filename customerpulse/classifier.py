"""Whole-email TF-IDF intent classification with a separate sentence-evidence head."""
from dataclasses import asdict, dataclass
import time
from pathlib import Path

from .annotations import fingerprint, require_complete
from .evaluation import score
from .extraction import load_rules, make_finding, normalize_findings
from .preprocessing import active_sentences, current_text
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
        for text, start, end in active_sentences(e.body):
            texts.append(text)
            targets.append([int((c, start, end) in gold) for c in CATEGORIES])
    return texts, targets


def training_contrasts(emails, records):
    """Training-only positive clauses and leave-one-intent-out current messages.

    Labels are derived from existing training evidence, never model predictions.
    Removing an intent's supporting sentences breaks accidental label co-occurrence.
    Subjects are omitted from contrasts because they can name the removed intent.
    """
    contrasts = {}
    for email in emails:
        evidence = records[email.email_id]['evidence']
        spans = list(active_sentences(email.body))
        targets = [{v['category'] for v in evidence if (v['start'],v['end'])==(a,b)} for _,a,b in spans]
        for (text,_,_), labels in zip(spans,targets):
            if labels:
                contrasts[text] = contrasts.get(text,set()) | labels
        if len(records[email.email_id]['labels']) > 1:
            for removed in records[email.email_id]['labels']:
                kept=[(span,labels) for span,labels in zip(spans,targets) if removed not in labels]
                labels=set().union(*(labels for _,labels in kept))
                if labels:
                    text='\n'.join(span[0] for span,_ in kept)
                    contrasts[text]=contrasts.get(text,set()) | labels
    return list(contrasts), [[int(c in labels) for c in CATEGORIES] for labels in contrasts.values()]


def train_model(train, validation, records, *, manifest=None, rules=None, config=None):
    """Fit on train only. An explicit config fits one candidate; None runs a small grid."""
    import numpy as np
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import FeatureUnion
    from scipy.sparse import vstack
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
    # Vocabulary/IDF and both classifier heads see training data only.
    x = vectorizer.fit_transform([current_text(e) for e in train])
    sentence_x = vectorizer.transform(texts)
    email_targets = np.array([[int(cat in records[e.email_id]['labels']) for cat in CATEGORIES] for e in train])
    contrast_texts, contrast_targets = training_contrasts(train, records)
    fit_x = vstack([x, vectorizer.transform(contrast_texts)])
    fit_targets = np.vstack([email_targets, contrast_targets])
    expected = {e.email_id: set(records[e.email_id]['labels']) for e in validation}
    best, trials = None, []
    extraction_rules = load_rules(rules)
    for c in ((cfg.C,) if config is not None else (0.1, 1.0, 10.0)):
        classifier = OneVsRestClassifier(LogisticRegression(C=c, class_weight=cfg.class_weight, max_iter=1000, random_state=410))
        classifier.fit(fit_x, fit_targets)
        evidence_classifier = OneVsRestClassifier(LogisticRegression(C=c, class_weight=cfg.class_weight, max_iter=1000, random_state=410))
        evidence_classifier.fit(sentence_x, targets)
        candidate = dict(vectorizer=vectorizer, classifier=classifier, evidence_classifier=evidence_classifier)
        validation_rows, probabilities = predict_probabilities(validation, candidate)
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
                best = rank, candidate, trial
    from datetime import datetime, timezone
    configuration = dict(asdict(cfg), C=best[2]['C'])
    metadata = dict(created_at=datetime.now(timezone.utc).isoformat(), sklearn_version=sklearn.__version__,
                    features='whole-current-email word and character TF-IDF', architecture='email intent head plus independent sentence evidence head', evidence_policy='Highest scoring current-body sentence per predicted category, including exact repeats', training_config=configuration, random_state=410,
                    training_seconds=round(time.perf_counter()-started, 4), feature_count=x.shape[1], sentence_count=len(texts),
                    training_contrast_count=len(contrast_texts), score_policy='Business score = geometric mean of whole-email probability and best evidence-sentence probability; regular/junk use whole-email scores.',
                    train_ids=[e.email_id for e in train], validation_ids=[e.email_id for e in validation],
                    train_validation_digest=training_digest(train + validation, records),
                    selection='Explicit user configuration.' if config is not None else 'Validation email macro-F1, then micro-F1; ties prefer threshold .5 and smaller C.',
                    selected=best[2], trials=trials,
                    dataset_identity={k: manifest[k] for k in ('dataset_id', 'version', 'fingerprint')} if manifest else None,
                    split_digest=fingerprint(manifest['entries']) if manifest else None)
    return dict(format_version=3, categories=list(CATEGORIES), **best[1],
                threshold=best[2]['threshold'], rules=extraction_rules, metadata=metadata)


def findings_from_probabilities(emails, rows, probabilities, threshold, rules):
    validate_threshold(threshold)
    findings = [make_finding(e, cat, text, start, end, rules)
                for (e, text, start, end), probs in zip(rows, probabilities)
                for cat, probability in zip(CATEGORIES, probs) if probability >= cutoff(threshold, cat)]
    return normalize_findings(emails, findings, rules)


def predict_probabilities(emails, model):
    """Attach email-level probabilities to independently selected evidence rows.

    Business scores combine current-email context and supporting-sentence scores.
    Max-pooling these rows exactly recovers the category decision scores.
    This keeps CLI, SDK, cached UI thresholds and validation search consistent.
    """
    import numpy as np
    rows = [(e, text, start, end) for e in emails for text, start, end in active_sentences(e.body)]
    if not rows:
        return rows, np.zeros((0, len(CATEGORIES)))
    vectorizer = model['vectorizer']
    email_probs = model['classifier'].predict_proba(vectorizer.transform([current_text(e) for e in emails]))
    evidence_probs = model['evidence_classifier'].predict_proba(vectorizer.transform([r[1] for r in rows]))
    result = np.zeros((len(rows), len(CATEGORIES)))
    row_indices = {}
    for i, row in enumerate(rows):
        row_indices.setdefault(row[0].email_id, []).append(i)
    for ei, email in enumerate(emails):
        indices = row_indices.get(email.email_id, [])
        if not indices:
            continue
        for ci in range(len(CATEGORIES)):
            best = indices[int(np.argmax(evidence_probs[indices, ci]))]
            probability = email_probs[ei, ci]
            if CATEGORIES[ci] not in ('regular','junk'):
                probability = np.sqrt(probability * evidence_probs[best, ci])
            # Repeated identical supporting sentences retain distinct offsets.
            for ri in indices:
                if rows[ri][1] == rows[best][1]:
                    result[ri, ci] = probability
    return rows, result


def save_model(model, path):
    import joblib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)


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
        if model['format_version'] != 3 or model['categories'] != list(CATEGORIES) :
            raise ValueError('Unsupported classifier artifact; retrain for the current categories and whole-email architecture')
        if 'evidence_classifier' not in model:
            raise ValueError('Classifier artifact is missing its sentence evidence head; retrain')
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
