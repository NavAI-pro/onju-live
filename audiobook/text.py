"""Turn book text into the sentences the NavAI Pocket TTS models read.

The models were trained on lowercase Uzbek Latin written with one letter per
sound (ö ğ ş ç, and ' for the tutuq belgisi), one sentence at a time, with
numbers spelled out. Everything here gets ordinary book text into that shape.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pipeline.services.navai_text_norm import normalize_tts_text

_APOSTROPHES = "ʻʼ‘’`´ʹ′"
_APOSTROPHE_TABLE = str.maketrans({c: "'" for c in _APOSTROPHES})
_DROP = str.maketrans({c: None for c in "\"«»“”„*_#[]{}<>|\\/"})
_DASHES = re.compile(r"\s+[—–-]\s+|[—–]")
_SENTENCE_END = re.compile(r"(?<=[.!?…])[)'\"»”]*\s+")
_CLAUSE_END = re.compile(r"(?<=[,;:])\s+")
_HEADING = re.compile(r"^#{1,6}\s+(.*)$")
_BREAK = re.compile(r"^(\*\s*){3,}$")  # "* * *": a scene break, an untitled chapter


def to_model_alphabet(text: str) -> str:
    """Standard Uzbek Latin (o', g', sh, ch) -> the model's alphabet (ö, ğ, ş, ç)."""
    text = normalize_tts_text(text, "uz")  # digits and acronyms -> Uzbek words
    text = text.lower().translate(_APOSTROPHE_TABLE)
    text = text.replace("o'", "ö").replace("g'", "ğ")
    text = text.replace("sh", "ş").replace("ch", "ç")
    text = _DASHES.sub(", ", text).replace("…", "...")
    text = text.replace("(", ", ").replace(")", ", ")  # an aside is read as a pause either side
    text = re.sub(r"\.{2,}", "...", text)
    text = text.translate(_DROP)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"([.!?]),", r"\1", text)  # "tez! – dedi" must not become "tez!, dedi"
    return re.sub(r",(\s*,)+", ",", text).strip(" ,")


def _split_long(sentence: str, max_chars: int) -> list[str]:
    """Break an over-long sentence at commas, packing clauses up to max_chars."""
    if len(sentence) <= max_chars:
        return [sentence]
    parts: list[str] = []
    current = ""
    for clause in _CLAUSE_END.split(sentence):
        if current and len(current) + 1 + len(clause) > max_chars:
            parts.append(current)
            current = clause
        else:
            current = f"{current} {clause}".strip()
    if current:
        parts.append(current)
    return parts


def split_sentences(paragraph: str, max_chars: int = 280) -> list[str]:
    out: list[str] = []
    for raw in _SENTENCE_END.split(paragraph.strip()):
        sentence = to_model_alphabet(raw)
        if not re.search(r"\w", sentence):
            continue
        out.extend(_split_long(sentence, max_chars))
    return out


@dataclass
class Chapter:
    title: str | None
    # One list of sentences per paragraph. The title, when there is one, is read first.
    paragraphs: list[list[str]] = field(default_factory=list)

    @property
    def sentence_count(self) -> int:
        return sum(len(p) for p in self.paragraphs)


def parse_book(text: str, max_chars: int = 280) -> list[Chapter]:
    """Split a text file into chapters and paragraphs.

    A line starting with `#` opens a chapter and is read aloud as its title.
    A line of `* * *` opens an untitled one.
    Blank lines separate paragraphs. Text before the first heading, or a file
    with no headings, forms a chapter without a title.
    """
    chapters: list[Chapter] = []
    current = Chapter(title=None)
    lines: list[str] = []

    def flush_paragraph() -> None:
        if lines:
            sentences = split_sentences(" ".join(lines), max_chars)
            if sentences:
                current.paragraphs.append(sentences)
            lines.clear()

    for line in text.splitlines():
        heading = _HEADING.match(line.strip())
        if _BREAK.match(line.strip()):
            flush_paragraph()
            if current.paragraphs:
                chapters.append(current)
            current = Chapter(title=None)
        elif heading:
            flush_paragraph()
            if current.paragraphs:
                chapters.append(current)
            title = heading.group(1).strip()
            current = Chapter(title=title)
            current.paragraphs.append(split_sentences(title, max_chars) or [])
            if not current.paragraphs[-1]:
                current.paragraphs.pop()
        elif line.strip():
            lines.append(line.strip())
        else:
            flush_paragraph()
    flush_paragraph()
    if current.paragraphs:
        chapters.append(current)
    return chapters
