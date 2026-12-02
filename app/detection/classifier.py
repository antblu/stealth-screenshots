"""Heuristic question classifier for educational content."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_PROMPT_RE = re.compile(
    r"^(?:\d+[.)]\s*)?(?:what|which|who|whom|whose|when|where|why|how|"
    r"calculate|compute|determine|find|solve|evaluate|simplify|"
    r"identify|select|choose|state|define|compare|explain|"
    r"match|complete|fill|enter|write|drag|rank|order|give|name|describe|"
    r"convert|round|show|prove|list|provide|estimate|rewrite|"
    r"true\s+or\s+false)\b",
    re.IGNORECASE,
)
_MCQ_OPTION_RE = re.compile(
    r"(?:^|\s)(?:[✓✔☑●○◯◉•*]\s*)?(?:\(?[A-E]\)|[A-E]\.|[1-4]\))\s+\S+",
    re.MULTILINE,
)
_QUESTION_LABEL_RE = re.compile(
    r"^(?:question|problem|q)\s*#?\s*(\d{1,4})(?:\s*(?:/|of)\s*\d{1,4})?\b[\s.:)–—-]*",
    re.IGNORECASE,
)
_BLANK_RE = re.compile(r"_{2,}")
_EQUATION_PROMPT_RE = re.compile(r"(?:=\s*\?|\bsolve\s+for\s+[a-zA-Z]\b)", re.IGNORECASE)
_UI_LINE_RE = re.compile(
    r"(?:(?:time remaining|time left|remaining time|timer)[: ]+)?\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]m)?"
    r"|(?:loading(?: (?:the )?(?:next )?question(?:s| \d+)?)?|please wait|next|previous|back|submit|flag question|save and next|"
    r"select an? (?:answer|option)|choose an? (?:answer|option))[ .:>]*",
    re.IGNORECASE,
)
_INLINE_TIMER_RE = re.compile(
    r"(?:"
    r"\b(?:time(?:\s+remaining|\s+left)?|remaining\s+time|timer)\s*[:\-]?\s*\d{1,2}:\d{2}(?::\d{2})?\b"
    r"|\b\d{1,2}:\d{2}:\d{2}(?:\s*[ap]m)?\b"
    r"|\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]m)?$"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class QuestionClassification:
    is_question: bool
    confidence: float
    reasons: list[str] = field(default_factory=list)
    number: str | None = None
    prompt: str = ""
    choice_count: int = 0


def content_lines(text: str) -> list[str]:
    """Drop stand-alone navigation controls and countdowns from OCR text."""
    lines: list[str] = []
    for raw in text.splitlines():
        line = _INLINE_TIMER_RE.sub("", raw.strip()).strip()
        if line and not _UI_LINE_RE.fullmatch(line):
            lines.append(line)
    return lines


def classify_question(
    text: str,
    *,
    min_confidence: float = 0.4,
    min_length: int = 8,
) -> QuestionClassification:
    """Classify whether extracted text represents an educational question."""
    lines = content_lines(text)
    cleaned = "\n".join(lines)
    if len(cleaned) < min_length:
        return QuestionClassification(
            is_question=False, confidence=0.0, reasons=["text_too_short"]
        )

    score = 0.0
    reasons: list[str] = []

    number = None
    body = []
    for line in lines:
        if label := _QUESTION_LABEL_RE.match(line):
            number = number or str(int(label[1]))
            line = line[label.end():]
        if line and not _UI_LINE_RE.fullmatch(line) and not _MCQ_OPTION_RE.match(line):
            choice = _MCQ_OPTION_RE.search(line)
            body.append(line[:choice.start()].rstrip() if choice else line)

    prompt = next((line for line in body if "?" in line or _PROMPT_RE.match(line)), "")
    stem = "\n".join(body)
    if prompt:
        reasons.append("readable_prompt")
    if "?" in stem:
        score += 0.45
        reasons.append("question_mark")

    if any(_PROMPT_RE.match(line) for line in body):
        score += 0.50
        reasons.append("interrogative_or_directive")

    mcq_matches = _MCQ_OPTION_RE.findall(cleaned)
    choice_count = len(mcq_matches)
    if choice_count >= 2:
        score += 0.45 if any(len(line) >= min_length for line in body) else 0.20
        reasons.append("multiple_choice_options")

    if number is not None and (any(len(line) >= min_length for line in body) or choice_count >= 2):
        score += 0.45
        reasons.append("question_label")

    if _BLANK_RE.search(stem):
        score += 0.45
        reasons.append("fill_in_blank")

    if _EQUATION_PROMPT_RE.search(stem):
        score += 0.45
        reasons.append("equation_prompt")

    confidence = min(1.0, round(score, 3))
    return QuestionClassification(
        is_question=bool(stem) and confidence >= min_confidence,
        confidence=confidence,
        reasons=reasons,
        number=number,
        prompt=prompt or next((line for line in body if len(line) >= min_length), ""),
        choice_count=choice_count,
    )
