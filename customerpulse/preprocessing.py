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
