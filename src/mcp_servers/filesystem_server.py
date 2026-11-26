"""MCP server exposing the learner's Markdown notes, read-only.

Each tool is also a plain Python function (FastMCP's decorators return the
function unchanged), so the Explainer can import and call them in-process.
Tools never raise: every failure comes back as an "Error: ..." string.

The folder is NOTES_BASE, unless the caller is inside use_notes_dir(path):
the web app runs each session's Explainer that way, so learners who upload
their own notes never see each other's. The tools take no folder argument,
so an MCP client can never choose one.

Run standalone (stdio transport): python src/mcp_servers/filesystem_server.py
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from mcp.server.fastmcp import FastMCP

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_SEARCH_RESULTS = 20


def _notes_base() -> Path:
    # Relative paths are anchored at the project root, not the current
    # directory, so the server finds the notes however it is launched.
    path = Path(os.getenv("NOTES_PATH", "study_materials/sample_notes"))
    return path if path.is_absolute() else PROJECT_ROOT / path


NOTES_BASE = _notes_base()

# Per thread (each Streamlit session runs in its own), so concurrent sessions
# can't see each other's folder.
_override_base: ContextVar[Path | None] = ContextVar("notes_base", default=None)

mcp = FastMCP("Filesystem Server")


@contextmanager
def use_notes_dir(path: str | Path) -> Iterator[None]:
    """Serve the notes in `path` instead of NOTES_BASE until the block ends."""
    token = _override_base.set(Path(path))
    try:
        yield
    finally:
        _override_base.reset(token)


def _base() -> Path:
    return _override_base.get() or NOTES_BASE


def _md_files() -> list[Path]:
    base = _base()
    if not base.is_dir():
        return []
    return sorted(p for p in base.rglob("*.md") if p.is_file())


def _relative(path: Path) -> str:
    return path.relative_to(_base()).as_posix()


@mcp.tool()
def list_study_files() -> list[str]:
    """List every Markdown study note available. Call this first.

    Returns file paths relative to the notes folder (e.g. "closures.md"),
    which you can pass to read_study_file. Returns an empty list if there
    are no notes.
    """
    return [_relative(p) for p in _md_files()]


@mcp.tool()
def read_study_file(filename: str) -> str:
    """Read the full text of one Markdown study note.

    Args:
        filename: a path exactly as returned by list_study_files,
            e.g. "closures.md".
    """
    base = _base().resolve()
    # resolve() collapses "..", follows symlinks and makes absolute paths win,
    # so checking the result stays under base blocks every escape route.
    target = (base / filename).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        return f"Error: access denied. '{filename}' is outside the notes folder."

    if target.suffix.lower() != ".md":
        return f"Error: only Markdown (.md) notes can be read, not '{filename}'."
    if not target.is_file():
        available = ", ".join(list_study_files()) or "(none)"
        return f"Error: '{filename}' not found. Available files: {available}"
    try:
        return target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return f"Error: could not read '{filename}': {exc}"


_WORD = re.compile(r"[a-z0-9_]+")


def _stem(word: str) -> str:
    # Just enough to let "closures" match "closure"; not a real stemmer.
    if len(word) > 4 and word.endswith("es") and word[-3] in "sxz":
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


# Words too common to say anything about a line's topic.
_STOP_WORDS = frozenset(
    "a an and are as at be but by can do does for from has have how i if in into is it "
    "its not no of on or so such that the their then there these this to was what when "
    "where which while who why will with you your".split()
)


def _tokens(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower()) if w not in _STOP_WORDS]


def cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    """Cosine of the angle between two sparse vectors: 0.0 (unrelated) to 1.0."""
    if len(a) > len(b):
        a, b = b, a
    dot = sum(weight * b.get(term, 0.0) for term, weight in a.items())
    if not dot:
        return 0.0
    norm_a = math.sqrt(sum(w * w for w in a.values()))
    norm_b = math.sqrt(sum(w * w for w in b.values()))
    return dot / (norm_a * norm_b)


def _tfidf(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    counts = Counter(t for t in tokens if t in idf)
    return {term: count * idf[term] for term, count in counts.items()}


@mcp.tool()
def search_notes(query: str) -> list[dict]:
    """Find the lines in the notes most relevant to the query (case-insensitive).

    Use a short keyword or phrase such as "nonlocal" or "late binding".
    Lines containing the exact phrase come first, then lines sharing its
    words, each ranked by TF-IDF cosine similarity. Returns up to 20
    matches as {file, line_number, line}; use the file names with
    read_study_file to read the surrounding context.
    """
    needle = (query or "").strip().lower()
    if not needle:
        return []

    # Every non-blank line is a "document" for TF-IDF.
    lines: list[tuple[str, int, str, list[str]]] = []
    for path in _md_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if line.strip():
                lines.append((_relative(path), number, line, _tokens(line)))
    if not lines:
        return []

    doc_freq = Counter(term for *_, tokens in lines for term in set(tokens))
    n = len(lines)
    # Smoothed IDF: always positive, so a term in every line still counts.
    idf = {term: math.log((1 + n) / (1 + df)) + 1 for term, df in doc_freq.items()}
    query_vec = _tfidf(_tokens(needle), idf)

    scored = []
    for order, (file, number, line, tokens) in enumerate(lines):
        phrase = needle in line.lower()
        score = cosine_similarity(query_vec, _tfidf(tokens, idf)) if query_vec else 0.0
        if phrase or score > 0:
            # Sort key: exact phrase first, then similarity, then note order.
            scored.append(((not phrase, -score, order), file, number, line))
    scored.sort(key=lambda item: item[0])
    return [
        {"file": file, "line_number": number, "line": line.strip()}
        for _, file, number, line in scored[:MAX_SEARCH_RESULTS]
    ]


@mcp.resource("notes://index")
def notes_index() -> str:
    """A Markdown index of all study notes with their sizes."""
    files = _md_files()
    if not files:
        return f"# Study notes\n\nNo notes found in `{_base()}`."
    rows = [f"- `{_relative(p)}` ({p.stat().st_size / 1024:.1f} KB)" for p in files]
    return f"# Study notes ({len(files)} files)\n\n" + "\n".join(rows)


if __name__ == "__main__":
    mcp.run()
