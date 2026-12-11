import json
from dataclasses import fields, asdict
from datetime import date
from pathlib import Path
from .schemas import Email

ROOT = Path(__file__).resolve().parents[1]


def validate_date(value):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("date must use YYYY-MM-DD")
    return value


def validate_emails(rows) -> list[Email]:
    result, seen = [], set()
    required = {field.name for field in fields(Email)}
    for index, raw in enumerate(rows, 1):
        row = asdict(raw) if isinstance(raw, Email) else raw
        try:
            if not isinstance(row, dict):
                from collections.abc import Mapping
                if not isinstance(row, Mapping):
                    raise ValueError("expected an email object")
                row = dict(row)
            if required - row.keys():
                raise ValueError("missing fields: " + ", ".join(sorted(required - row.keys())))
            if any(not isinstance(row[k], str) or not row[k].strip() for k in required):
                raise ValueError("email fields must be non-empty strings")
            validate_date(row['date'])
            if row['email_id'] in seen:
                raise ValueError("duplicate email_id")
            seen.add(row['email_id'])
            result.append(Email(**{k: row[k] for k in required}))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Record {index}: {exc}") from exc
    return result


def load_emails(source) -> list[Email]:
    """Read UTF-8 JSONL from a path or bytes. Never overwrite input data."""
    try:
        text = source.decode("utf-8-sig") if isinstance(source, bytes) else Path(source).read_text(encoding="utf-8-sig")
    except UnicodeError as exc:
        raise ValueError(f"Cannot read UTF-8 email data: {exc}") from exc
    result, seen = [], set()
    required = {field.name for field in fields(Email)}
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
            missing = required - row.keys()
            if missing:
                raise ValueError(f"missing fields: {', '.join(sorted(missing))}")
            for key in required:
                if not isinstance(row[key], str) or not row[key].strip():
                    raise ValueError(f"{key} must be a non-empty string")
            if date.fromisoformat(row["date"]).isoformat() != row["date"]:
                raise ValueError("date must use YYYY-MM-DD")
            if row["email_id"] in seen:
                raise ValueError(f"duplicate email_id: {row['email_id']}")
            seen.add(row["email_id"])
            result.append(Email(**{key: row[key] for key in required}))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Line {line_no}: {exc}") from exc
    if not result:
        raise ValueError("No emails found. Supply at least one JSON object per line.")
    return result


def load_customers():
    return json.loads((ROOT / "tests/fixtures/original-demo/customers.json").read_text())
