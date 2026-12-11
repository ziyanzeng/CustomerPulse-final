import argparse
import json
from pathlib import Path
from .data_io import ROOT, load_emails
from .extraction import analyze
from .schemas import CATEGORIES


def score(expected, predicted):
    if set(expected) != set(predicted):
        raise ValueError("Reference and prediction email IDs must match exactly")
    metrics = {}
    for category in CATEGORIES:
        tp = sum(category in expected[k] and category in predicted[k] for k in expected)
        fp = sum(category not in expected[k] and category in predicted[k] for k in expected)
        fn = sum(category in expected[k] and category not in predicted[k] for k in expected)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        metrics[category] = {"precision": precision, "recall": recall,
                             "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                             "tp": tp, "fp": fp, "fn": fn, "support": tp + fn}
    errors = [{"email_id": k, "expected": sorted(expected[k]), "predicted": sorted(predicted[k])}
              for k in expected if set(expected[k]) != set(predicted[k])]
    tp, fp, fn = (sum(m[k] for m in metrics.values()) for k in ('tp', 'fp', 'fn'))
    micro_p, micro_r = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    return {"per_category": metrics, "macro_f1": sum(m["f1"] for m in metrics.values()) / len(CATEGORIES),
            "micro_precision": micro_p, "micro_recall": micro_r,
            "micro_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "email_count": len(expected), "errors": errors,
            "exact_match_accuracy": (len(expected)-len(errors))/len(expected) if expected else 0.0,
            "limitation": "Synthetic single-reference corpus; interpret scores with the recorded split and review protocol. Not a real-enterprise performance estimate."}


def evaluate(emails, annotation_path):
    if Path(annotation_path).suffix.lower() == '.json':
        from .annotations import load_dataset, load_annotations, require_complete
        corpus, manifest = load_dataset()
        records = load_annotations(annotation_path, corpus, manifest)
        originals = {e.email_id: e for e in corpus}
        if any(e.email_id not in originals or e != originals[e.email_id] for e in emails):
            raise ValueError('Evaluation emails differ from the annotation corpus')
        require_complete(records, [e.email_id for e in emails])
        expected = {e.email_id: set(records[e.email_id]['labels']) for e in emails}
        predicted = {e.email_id: set() for e in emails}
        for finding in analyze(emails):
            predicted[finding.email_id].add(finding.category)
        return score(expected, predicted)
    expected = {}
    for line in Path(annotation_path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key, labels = row["email_id"], row["labels"]
        if key in expected or not isinstance(labels, list) or any(x not in CATEGORIES for x in labels):
            raise ValueError(f"Invalid or duplicate annotation: {key}")
        expected[key] = set(labels)
    predicted = {e.email_id: set() for e in emails}
    for finding in analyze(emails):
        predicted[finding.email_id].add(finding.category)
    return score(expected, predicted)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the rule baseline on annotated JSONL")
    parser.add_argument("--emails", type=Path, default=ROOT / "data/research/emails.jsonl")
    parser.add_argument("--labels", type=Path, default=ROOT / "data/annotations/annotations.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/evaluation.json")
    args = parser.parse_args()
    result = evaluate(load_emails(args.emails), args.labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
