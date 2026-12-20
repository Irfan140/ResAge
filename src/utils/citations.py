"""Translate memo-local references into one source list for the report."""
import re
from html import unescape

_HEADING = re.compile(r"(?im)^#{2,3}[ \t]+Sources:?[ \t]*\r?$")
_ENTRY = re.compile(r"^\s*(?:[-*] )?\[(\d+)\]:?\s+(.+)$")
_REFERENCE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\](?!\()")


def remap(text, numbers):
    def replace(match):
        try:
            return "".join(f"[{numbers[int(n)]}]" for n in match[1].split(","))
        except KeyError as exc:
            raise ValueError(f"Citation [{exc.args[0]}] has no matching source.") from exc

    return _REFERENCE.sub(replace, text)


def prepare_memos(sections):
    """Resolve references within each memo before combining their text."""
    registry = {}
    memos = []
    for section in sections:
        parts = _HEADING.split(section, maxsplit=1)
        body = parts[0]
        lines = parts[1].splitlines() if len(parts) == 2 else []
        numbers = {}
        for line in lines:
            if line.strip() in {"", "---"}:
                continue
            entry = _ENTRY.match(line)
            if not entry:
                raise ValueError("Expected a memo source formatted as [number] URL.")
            local = int(entry[1])
            source = unescape(entry[2].strip())
            link = re.fullmatch(r"\[.*?\]\((https?://.+)\)", source)
            if link:
                source = link[1]
            global_id = registry.setdefault(source, len(registry) + 1)
            if numbers.setdefault(local, global_id) != global_id:
                raise ValueError(f"Conflicting sources for citation [{local}] within one memo.")
        memos.append(remap(body.strip(), numbers))
    return "\n\n".join(memos), list(registry)


def append_sources(report, sources):
    """Number only cited sources in order of first use across the whole report."""
    numbers = {}
    for match in _REFERENCE.finditer(report):
        for value in match[1].split(","):
            index = int(value)
            if not 1 <= index <= len(sources):
                raise ValueError(f"Citation [{index}] has no matching source.")
            numbers.setdefault(index, len(numbers) + 1)
    if not numbers:
        if sources:
            raise ValueError("The report omitted all memo citations.")
        return report
    entries = [f"[{number}] {sources[index - 1]}" for index, number in numbers.items()]
    return remap(report, numbers) + "\n\n## Sources\n" + "  \n".join(entries)


def validate_memo(section, documents):
    """Accept only sources found in this interview's retrieval results."""
    allowed = set()
    for document in documents:
        match = re.match(r'<Document href="(https?://[^"]+)">', document)
        if match:
            allowed.add(unescape(match[1]))
    body, sources = prepare_memos([section])
    if not sources or not _REFERENCE.search(body):
        raise ValueError("Include numbered citations and a ### Sources list.")
    if not set(sources).issubset(allowed):
        raise ValueError("Copy each URL exactly from the retrieved documents.")
    if re.search(r"https?://", body, re.I):
        raise ValueError("Use bracketed citations in the body and URLs only in the source list.")


def validate_body(body, sources):
    if _HEADING.search(body) or re.search(r"https?://", body, re.I):
        raise ValueError("Use bracketed citations only. Omit URLs and the Sources section.")
    if sources is None:
        if _REFERENCE.search(body):
            raise ValueError("Omit citations in the introduction and conclusion.")
    else:
        append_sources(body, sources)
