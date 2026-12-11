import re


def sentences(text):
    """Return exact original slices; offsets use Python Unicode character indices."""
    for match in re.finditer(r"(?:[^.!?。！？\r\n]|(?<=\d)\.(?=\d))+[.!?。！？]*", text):
        raw = match.group()
        start = match.start() + len(raw) - len(raw.lstrip())
        end = match.end() - (len(raw) - len(raw.rstrip()))
        if end > start:
            yield text[start:end], start, end


def normalize(text):
    return " ".join(text.lower().split())


def active_sentences(text):
    """Current-message slices, excluding explicit quoted reply history.

    Raw input is preserved. Offsets always address the original body, including
    skipped lines. This is a conservative plain-text parser, not MIME/thread NLP.
    """
    offset = 0
    for line in text.splitlines(keepends=True):
        if re.match(r'\s*(?:On .+wrote:|[-–]{2,}\s*(?:Original Message|Forwarded message)|原始邮件|以下是转发邮件)', line, re.I):
            break
        if not line.lstrip().startswith('>'):
            for value, start, end in sentences(line):
                yield value, offset + start, offset + end
        offset += len(line)


def current_text(email):
    """Whole current-email context for classification; quoted history is excluded."""
    return email.subject + '\n' + '\n'.join(s for s, _, _ in active_sentences(email.body))
