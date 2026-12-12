"""Small SQL helpers that work on raw text (no database needed)."""

from __future__ import annotations

QUOTES = {"'", '"', "`"}


def normalize_sql(sql: str) -> str:
    """Tidy formatting without changing meaning.

    - collapses runs of whitespace (spaces, tabs, newlines) to one space, **outside quotes only**
    - strips leading/trailing whitespace and trailing semicolons
    - never touches text inside '...', "..." or `...` (spaces there are data, e.g. 'New  York')
    - never changes letter case
    Malformed input (an unterminated quote) is handled without raising.
    """
    out: list[str] = []
    quote: str | None = None  # the quote character we are inside, or None
    pending_space = False

    for ch in sql:
        if quote:
            out.append(ch)
            if ch == quote:  # closes the string; '' (escaped quote) just reopens on the next char
                quote = None
            continue
        if ch.isspace():
            pending_space = True
            continue
        if pending_space and out:
            out.append(" ")
        pending_space = False
        out.append(ch)
        if ch in QUOTES:
            quote = ch

    text = "".join(out)
    if quote is None:  # only safe to trim the end if we didn't stop inside a string
        text = text.rstrip().rstrip(";").rstrip()
        while text.endswith(";"):
            text = text[:-1].rstrip()
    return text
