"""Remove personal details that have a recognisable shape before a question leaves this computer."""
import re

PRIVATE = [
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[email]"),
    (re.compile(r"(?<!\d)\d{4}([ -]?)\d{4}\1\d{4}\1\d{1,7}(?!\d)"), "[number]"),             # card numbers
    (re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"), "[number]"),                             # national id numbers
    (re.compile(r"(?<!\d)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\d)"), "[number]"),   # phone numbers
    (re.compile(r"\d{7,}"), "[number]"),
]


def redact(text: str) -> str:
    """Names cannot be recognised this way, so only upload questions you are allowed to send to your model provider."""
    for pattern, replacement in PRIVATE:
        text = pattern.sub(replacement, text)
    return text
