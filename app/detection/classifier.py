"""Heuristic question classifier for educational content."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_PROMPT_RE = re.compile(
    r"^(?:\d+[.)]\s*)?(?:(?:please|kindly)\s+)?(?:what|which|who|whom|whose|when|where|why|how|"
    r"calculate|compute|determine|find|solve|evaluate|simplify|"
    r"identify|indicate|define|compare|explain|"
    r"match|drag|rank|order|describe|"
    r"convert|round|prove|estimate|rewrite|"
    r"specify|deduce|infer|justify|substantiate|reconcile|distinguish\s+between|account\s+for|"
    r"cite\s+evidence|quote\s+(?:a|one)\s+detail|locate\s+the\s+line|underline\s+the\s+phrase|"
    r"(?:click|tap|point)\s+(?:(?:on|to)\s+)?(?:each|every|all|the)\s+"
    r"(?:objects?|parts?|regions?|features?|areas?|points?|locations?|numbers?|images?|cells?|statements?)|"
    r"(?:mark|check|highlight|circle|pick|move|drop|place|sort|arrange|pair|connect|assign|reorder)\s+"
    r"(?:each|every|all|one|two|three|four|the|a)\s+\w+|"
    r"(?:plot|draw|sketch|label|annotate|shade|trace|construct|extend|supply|insert|finish|replace)\s+"
    r"(?:each|every|all|the|a|an|your)\s+\w+|"
    r"rule\s+out\s+the\s+choices|assess\s+the\s+extent|defend\s+your\s+interpretation|"
    r"formulate\s+a\s+claim|make\s+a\s+prediction|"
    r"you\s+(?:are\s+asked\s+to|are\s+to)\s+(?:determine|decide|identify|indicate)|"
    r"your\s+task\s+is\s+to|can\s+you\s+identify|would\s+you\s+expect|"
    r"use\s+(?:a\s+detail\s+from|the\s+illustration\s+to)|"
    r"(?:using|based\s+on|from|refer\s+to|with\s+reference\s+to|in)\s+"
    r"(?:the|this)\s+(?:graph|map|data|table|excerpt|figure|diagram|passage)\b[^\n.;?]{0,80}"
    r"\b(?:estimate|infer|deduce|determine|assess|identify|decide|calculate)|"
    r"the\s+(?:best\s+explanation\s+for|most\s+likely\s+cause|evidence\s+most\s+strongly\s+supports|"
    r"value\s+that\s+makes|figure\s+that\s+completes|next\s+step\s+in)|"
    r"a\s+valid\s+counterexample\s+would\s+be|all\s+of\s+the\s+following\s+are\s+true\s+except|"
    r"true\s+or\s+false)\b",
    re.IGNORECASE,
)
_GENERIC_DIRECTIVE_RE = re.compile(
    r"^(?:\d+[.)]\s*)?(?:(?:please|kindly)\s+)?(?:select|choose|enter|write|fill|complete|give|name|show|list|provide|state)\b",
    re.IGNORECASE,
)
_ASSESSMENT_NOUN_RE = re.compile(
    r"\b(?:answer|value|equation|expression|function|graph|diagram|table|chart|figure|circuit|"
    r"statement|passage|excerpt|object|mass|force|velocity|angle|area|volume|slope|ratio|"
    r"fraction|percent|number|following|correct|best|missing|greatest|least|each|every|all|work)\b",
    re.IGNORECASE,
)
_CONTEXT_RE = re.compile(
    r"^(?:according\s+to\s+the\s+passage|suppose\s+that|consider\s+the\s+case\s+where|"
    r"imagine\s+you\s+are|assume\s+for\s+this\s+item\s+that|under\s+these\s+conditions|"
    r"given\s+the\s+information\s+below|if\s+the\s+setup\s+were\s+changed|"
    r"you\s+may\s+select\s+up\s+to|respond\s+in\s+a\s+single\s+sentence|"
    r"use\s+only\s+words\s+from\s+the\s+passage|give\s+your\s+answer\s+to\s+the\s+nearest|"
    r"answer\s+in\s+the\s+space\s+provided|show\s+how\s+you\s+arrived\s+at\s+your\s+answer|"
    r"choose\s+a\s+response\s+for\s+each\s+statement)\b",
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
_UNNUMBERED_LABEL_RE = re.compile(
    r"^(?:question|problem|q)\s*[:.]\s*",
    re.IGNORECASE,
)
_PBQ_HEADING_RE = re.compile(
    r"^(?:performance[\s-]+based[\s-]+(?:question|task)|pbq)\b"
    r"(?:\s*#?\s*\d{1,4})?[\s.:)–—|-]*",
    re.IGNORECASE,
)
_PBQ_ACTION_RE = re.compile(
    r"^(?:(?:\d+[.)]|[•*-])\s*)?(?:(?:please|kindly|your task is to|you must|you need to)\s+)?"
    r"(?:(?:using|in|on|from)\s+[^,]{1,80},\s*|use\s+[^.]{1,80}?\s+to\s+)?"
    r"(?:partition|initialize|create|add|modify|extend|reduce|resize|grow|format|mount|unmount|"
    r"configure|enable|disable|start|stop|restart|fix|repair|resolve|restore|set|change|apply|"
    r"grant|remove|harden|allow|block|restrict|update|ensure|troubleshoot|complete)\s+\S",
    re.IGNORECASE,
)
_PBQ_LINUX_TARGET_RE = re.compile(
    r"\b(?:disks?|partitions?|physical volumes?|volume groups?|logical volumes?|lvm|"
    r"file\s*systems?|ext[234]|xfs|mount points?|failed mount|fstab|"
    r"systemd|systemctl|unit files?|[\w@.-]+\.service|port conflicts?|system services?|at boot|"
    r"users?|user accounts?|groups?\s+(?:named|called)|file (?:permissions|ownership)|"
    r"sudoers|suid|sgid|setuid|setgid|acls?|ssh|sshd(?:_config(?:\.d)?)?|"
    r"firewalls?|ufw|firewalld|selinux|restorecon|semanage)\b|/(?:dev|etc|home|mnt|opt|srv|var|usr|tmp)/",
    re.IGNORECASE,
)
_PBQ_VM_CONTEXT_RE = re.compile(
    r"\b(?:the|this|provided|supplied|live|lab|linux)\s+(?:linux\s+)?"
    r"(?:vm|virtual machine|terminal|shell)\b",
    re.IGNORECASE,
)
_PBQ_REQUIRED_STATE_RE = re.compile(r"\b(?:must|should|needs?\s+to)\s+be\b", re.IGNORECASE)
_SHELL_PROMPT_RE = re.compile(
    r"^(?:\[[\w.-]+@[\w.-]+[^\]\n]*\]|[\w.-]+@[\w.-]+(?::[^\n]*?)?)\s*[$#](?:\s|$)",
)
_SEARCH_TABS_RE = re.compile(
    r"\ball\s+images\s+(?:videos|shopping|news|maps)\b", re.IGNORECASE
)
_BLANK_RE = re.compile(
    r"(?:[A-Za-z0-9:)=\]]+\s+(?:_{2,}|_[-_]{2,})|(?:_{2,}|_[-_]{2,})\s+[A-Za-z0-9]+)"
)
_STANDALONE_BLANK_LINE_RE = re.compile(r"^(?:_{2,}|_[-_]{2,}|[-_]{4,})$")
_TF_SINGLE_RE = re.compile(r"^(?:[○◯◉●✓✔•*]?\s*(?:[A-B][.)]\s*)?(true|false))\s*$", re.IGNORECASE)
_TF_COMBINED_RE = re.compile(r"^(?:true\s*/\s*false|true\s+false)\s*$", re.IGNORECASE)
_FEEDBACK_RE = re.compile(
    r"(?:^\s*(?:incorrect|correct)\s*(?:[!.:—-]|$)"
    r"|^\s*(?:explanation|feedback)\s*[:—-]"
    r"|\b(?:your|correct|selected)\s+answers?\s*:)",
    re.IGNORECASE,
)
_PRIOR_ANSWER_FEEDBACK_RE = re.compile(
    r"\b(?:your|correct|selected)\s+answers?\s*:",
    re.IGNORECASE,
)
_NUMBERED_PROMPT_BOUNDARY_RE = re.compile(r"^\d+[.)]\s+\S+")
_UI_MENU_HEADER_RE = re.compile(
    r"^(?:settings|menu|main\s+menu|navigation|options|preferences|tabs)\s*:?\s*$",
    re.IGNORECASE,
)
_EQUATION_PROMPT_RE = re.compile(r"(?:=\s*\?|\bsolve\s+for\s+[a-zA-Z]\b)", re.IGNORECASE)
_NON_VISUAL_PHRASE_RE = re.compile(
    r"\b(?:(?:all|none)\s+of\s+the\s+above"
    r"|(?:options|choices|statements|answers)\s+(?:above|below))\b",
    re.IGNORECASE,
)
_VISUAL_NOUN_RE = re.compile(
    r"\b(?:graphs?|charts?|diagrams?|plots?|histograms?|scatterplots?|flowcharts?|"
    r"exhibits?|shaded|axis|axes|parabolas?|polygons?|triangles?|quadrants?|venn)\b",
    re.IGNORECASE,
)
_VISUAL_CONTEXT_RE = re.compile(
    r"\b(?:"
    r"(?:figure|fig\.?|image|graph|chart|diagram|table|map|circuit|picture|photo|illustration|exhibit)s?"
    r"\s+(?:(?:is|are)\s+)?(?:above|below|shown|pictured|depicted|illustrated|at\s+(?:the\s+)?(?:left|right)|to\s+the\s+(?:left|right)|here)"
    r"|(?:in|from|on|refer\s+to|using|based\s+on|see|shown\s+in|depicted\s+in|illustrated\s+in)"
    r"\s+(?:the|this)\s+(?:figure|fig\.?|table|graph|chart|diagram|exhibit|image|map|circuit|picture|photo|illustration)s?"
    r"|(?:figure|fig\.?)\s+\d+"
    r")\b",
    re.IGNORECASE,
)
_NON_ASCII_MATH_RE = re.compile(
    r"[∫∑√±≤≥≠∞÷×≈πθ∆∂∇∈∉∪∩⊂⊆∀∃]|\\(?:frac|sqrt|sum|int)\b"
)
_SYMBOLIC_MATH_RE = re.compile(
    r"(?:"
    r"\w\s*\^\s*[\w({\-]|\^\s*\d+"
    r"|(?:[a-zA-Z0-9)]\s*[+\-*/^]\s*[a-zA-Z0-9(][^.\n]{0,40}=|=\s*[^.\n]{0,40}[a-zA-Z0-9)]\s*[+\-*/^]\s*[a-zA-Z0-9(])"
    r"|(?:\b\d+[a-zA-Z]\b[^.\n]{0,30}=|=\s*[^.\n]{0,30}\b\d+[a-zA-Z]\b)"
    r"|(?<![a-zA-Z_])[a-zA-Z]\s*=\s*-?\d+(?:\.\d+)?\b"
    r"|(?<![a-zA-Z_])[a-zA-Z]_\d+\b|\b[a-zA-Z]+_\{\w+\}"
    r")"
)
_CODE_LINE_SYNTAX_RE = re.compile(
    r"(?:"
    r"[{}]"
    r"|;\s*$"
    r"|=>|->|==|!=|//|/\*"
    r"|\b(?:def|class)\s+[a-zA-Z_]\w*"
    r"|\b(?:for|while)\s*\("
    r"|\bfor\s+[a-zA-Z_]\w*\s+in\b"
    r"|\bprint(?:f|ln)?\s*\("
    r"|\bconsole\.\w+\s*\("
    r"|\breturn\s+\S+"
    r")"
)
_UI_LINE_RE = re.compile(
    r"(?:(?:time remaining|time left|remaining time|timer)[: ]+)?\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]m)?"
    r"|(?:loading(?:\s+(?:the\s+)?(?:next\s+)?questions?(?:\s+\d+(?:\s*(?:of|/)\s*\d+)?)?)?|please wait|next|previous|back|submit|submitting|saving(?:\s+progress)?|flag question|save and next|save\s*(?:&|and)\s*(?:exit|continue)|"
    r"(?:please\s+)?(?:select|choose) an? (?:answer|option|choice|item|file|language))[ .:>…]*",
    re.IGNORECASE,
)
_UI_BANNER_RE = re.compile(
    r"^\s*(?:"
    r"loading\s+(?:the\s+)?(?:next\s+)?questions?\b"
    r"|submitting\s+(?:your\s+)?(?:answers?|exam|quiz|test)\b"
    r"|are\s+you\s+sure\b[^.\n]{0,80}\??"
    r"|save\s*(?:&|and)\s*(?:exit|continue|close)\b"
    r"|return\s+to\s+(?:dashboard|home|course)\b"
    r")",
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
_REDACTED_OCR_TERMS_RE = re.compile(
    r"\b(?:learning\s+career\s+hub|linkedin|pearson|onvue|time\s+remaining|submit)\b",
    re.IGNORECASE,
)
_STANDALONE_OPTION_MARKER_RE = re.compile(r"[○◯◉●☐□☑☒■✓✔•·]+")
_SINGLE_DIGIT_RE = re.compile(r"[0-9]")
_NUMERIC_LINE_RE = re.compile(r"[+−-]?\d+(?:[.,]\d+)?(?:\s*%)?")


@dataclass(frozen=True, slots=True)
class QuestionClassification:
    is_question: bool
    confidence: float
    reasons: list[str] = field(default_factory=list)
    number: str | None = None
    prompt: str = ""
    choice_count: int = 0
    is_pbq: bool = False


def strip_question_label(text: str) -> str:
    """Strip leading question-number or unnumbered labels from each line of text."""
    stripped_lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if label := _QUESTION_LABEL_RE.match(line):
            line = line[label.end():].strip()
        elif unnumbered := _UNNUMBERED_LABEL_RE.match(line):
            line = line[unnumbered.end():].strip()
        if line:
            stripped_lines.append(line)
    return "\n".join(stripped_lines)


def sanitize_ocr_text_for_llm(text: str) -> str:
    """Remove platform labels and stray option markers from OCR text."""
    cleaned_lines: list[str] = []
    for raw in text.splitlines():
        if _REDACTED_OCR_TERMS_RE.search(raw):
            line = _REDACTED_OCR_TERMS_RE.sub(" ", raw)
            line = re.sub(r"[ \t]{2,}", " ", line).strip()
            line = re.sub(r"^(?:[:|•·\-–—]+\s*)+|(?:\s*[|•·\-–—]+)+$", "", line).strip()
        else:
            line = raw.strip()
        if line and not _STANDALONE_OPTION_MARKER_RE.fullmatch(line):
            cleaned_lines.append(line)

    content: list[str] = []
    for index, line in enumerate(cleaned_lines):
        if _SINGLE_DIGIT_RE.fullmatch(line):
            previous = cleaned_lines[index - 1] if index else ""
            following = cleaned_lines[index + 1] if index + 1 < len(cleaned_lines) else ""
            # Numeric choices often form a group. A trailing digit can complete a value prompt.
            in_numeric_group = any(
                neighbor != line and _NUMERIC_LINE_RE.fullmatch(neighbor)
                for neighbor in (previous, following)
            )
            completes_value = not following and previous.endswith((":", "="))
            if not (in_numeric_group or completes_value):
                continue
        content.append(line)
    return "\n".join(content)


def content_lines(text: str) -> list[str]:
    """Drop stand-alone navigation controls, UI banners, countdowns, and blocked terms from OCR text."""
    lines: list[str] = []
    for raw in sanitize_ocr_text_for_llm(text).splitlines():
        line = _INLINE_TIMER_RE.sub("", raw.strip()).strip()
        if line and not _UI_LINE_RE.fullmatch(line) and not _UI_BANNER_RE.search(line):
            lines.append(line)
    return lines


def shell_prompt_command(line: str) -> str | None:
    """Return the text after a recognized shell prompt, including an empty prompt."""
    match = _SHELL_PROMPT_RE.match(line)
    return line[match.end():].strip(" \t_|▌█") if match else None


def hands_on_instruction_lines(text: str) -> list[str]:
    """Find stable instruction lines independently of the visible terminal output."""
    return [
        line for line in content_lines(text)
        if _PBQ_ACTION_RE.match(line) and _PBQ_LINUX_TARGET_RE.search(line)
    ]


def _is_non_question_screen(lines: list[str]) -> bool:
    text = "\n".join(lines).casefold()
    if re.search(r"\bkeep (?:these |display )?changes\b", text) and re.search(r"\brevert\b", text):
        return True
    return bool(_SEARCH_TABS_RE.search(text) and re.search(r"\b(?:google|search tools)\b", text))


def _scope_prior_feedback(lines: list[str]) -> tuple[list[str], bool]:
    """Strip a prior-question feedback block when a distinct ungraded question follows it.

    Returns ``(effective_lines, is_pure_feedback_screen)``.
    """
    feedback_indices = [idx for idx, line in enumerate(lines) if _FEEDBACK_RE.search(line)]
    if not feedback_indices:
        return lines, False

    first_fb = feedback_indices[0]
    last_fb = feedback_indices[-1]
    split_idx: int | None = None
    for idx in range(last_fb + 1, len(lines)):
        candidate = lines[idx]
        if (
            _QUESTION_LABEL_RE.match(candidate)
            or _UNNUMBERED_LABEL_RE.match(candidate)
            or (_NUMBERED_PROMPT_BOUNDARY_RE.match(candidate) and _PROMPT_RE.match(candidate))
        ):
            split_idx = idx
            break

    if split_idx is None:
        return [], True

    prefix = [
        line
        for line in lines[:split_idx]
        if "|" not in line and not _UI_MENU_HEADER_RE.match(line)
    ]
    suffix = lines[split_idx:]
    non_chrome_before_fb = [
        line
        for line in lines[:first_fb]
        if "|" not in line and not _UI_MENU_HEADER_RE.match(line)
    ]
    has_text_before_feedback = bool(non_chrome_before_fb)
    has_multi_line_or_answer_feedback = len(prefix) >= 2 or any(
        _PRIOR_ANSWER_FEEDBACK_RE.search(line) for line in prefix
    )
    suffix_text = "\n".join(suffix)
    suffix_tf = {m.group(1).lower() for line in suffix if (m := _TF_SINGLE_RE.match(line))}
    suffix_has_interactive_options = (
        len(_MCQ_OPTION_RE.findall(suffix_text)) >= 2
        or ("true" in suffix_tf and "false" in suffix_tf)
        or bool(_BLANK_RE.search(suffix_text))
    )
    if not (
        has_text_before_feedback
        or has_multi_line_or_answer_feedback
        or suffix_has_interactive_options
    ):
        return [], True

    return suffix, False


def _find_pbq_prompt(lines: list[str]) -> str:
    """Find a hands-on task even when OCR misses the terminal pane."""
    body = strip_question_label("\n".join(lines)).splitlines()
    has_heading = any(_PBQ_HEADING_RE.match(line) for line in body)
    task_lines = [_PBQ_HEADING_RE.sub("", line) for line in body if not _SHELL_PROMPT_RE.match(line)]
    task_lines = [line for line in task_lines if line]
    task_text = "\n".join(task_lines)
    if not has_heading and "?" in task_text and len(_MCQ_OPTION_RE.findall(task_text)) >= 2:
        return ""

    has_vm_context = bool(_PBQ_VM_CONTEXT_RE.search(task_text)) or any(
        _SHELL_PROMPT_RE.match(line) for line in body
    )
    for index, line in enumerate(task_lines):
        window = " ".join(task_lines[index:index + 2])
        if _PBQ_ACTION_RE.match(window) and (
            has_heading or has_vm_context or _PBQ_LINUX_TARGET_RE.search(window)
        ):
            return line if _PBQ_ACTION_RE.match(line) else window
        if has_heading and _PROMPT_RE.match(window):
            return line if _PROMPT_RE.match(line) else window
        if (has_heading or has_vm_context) and _PBQ_REQUIRED_STATE_RE.search(line):
            if _PBQ_LINUX_TARGET_RE.search(window):
                return line
    return ""


def classify_question(
    text: str,
    *,
    min_confidence: float = 0.6,
    min_length: int = 8,
    skip_feedback_screens: bool = True,
    has_visual_figure: bool = False,
    visual_figure_confidence_boost: float = 0.25,
) -> QuestionClassification:
    """Classify whether extracted text represents an educational question."""
    lines = content_lines(text)
    cleaned = "\n".join(lines)
    if len(cleaned) < min_length:
        return QuestionClassification(
            is_question=False, confidence=0.0, reasons=["text_too_short"]
        )

    if skip_feedback_screens:
        scoped_lines, pure_feedback = _scope_prior_feedback(lines)
        if pure_feedback:
            return QuestionClassification(
                is_question=False, confidence=0.0, reasons=["feedback_screen"]
            )
        lines = scoped_lines
        cleaned = "\n".join(lines)
        if len(cleaned) < min_length:
            return QuestionClassification(
                is_question=False, confidence=0.0, reasons=["text_too_short"]
            )

    if _is_non_question_screen(lines):
        return QuestionClassification(is_question=False, confidence=0.0, reasons=["non_question_screen"])

    pbq_prompt = _find_pbq_prompt(lines)
    score = 0.60 if pbq_prompt else 0.0
    reasons: list[str] = []
    if pbq_prompt:
        reasons.append("performance_based_task")

    number = None
    body: list[str] = []
    tf_tokens: list[str] = []
    for line in lines:
        if label := _QUESTION_LABEL_RE.match(line):
            number = number or str(int(label[1]))
            line = line[label.end():]
        elif unnumbered := _UNNUMBERED_LABEL_RE.match(line):
            line = line[unnumbered.end():]
        if not line or _UI_LINE_RE.fullmatch(line) or _UI_BANNER_RE.search(line):
            continue
        if tf_match := _TF_SINGLE_RE.match(line):
            tf_tokens.append(tf_match.group(1).lower())
            continue
        if _TF_COMBINED_RE.match(line):
            tf_tokens.extend(["true", "false"])
            continue
        if not _MCQ_OPTION_RE.match(line):
            choice = _MCQ_OPTION_RE.search(line)
            body.append(line[:choice.start()].rstrip() if choice else line)

    has_tf_pair = "true" in tf_tokens and "false" in tf_tokens

    prompt = pbq_prompt
    directive = ""
    weak_directive = ""
    context = False
    for index, line in enumerate(body):
        if not prompt and "?" in line:
            prompt = line
        window = " ".join(body[index:index + 2])
        if _CONTEXT_RE.match(window):
            context = True
            _, _, task = line.partition(",")
            task_text = task.lstrip()
            if _PROMPT_RE.match(task_text) or (
                _GENERIC_DIRECTIVE_RE.match(task_text)
                and _ASSESSMENT_NOUN_RE.search(task_text)
            ):
                directive = line
        elif _PROMPT_RE.match(window):
            matched = line if _PROMPT_RE.match(line) else window
            if len(matched.split()) >= 2:
                directive = matched
        elif _GENERIC_DIRECTIVE_RE.match(window):
            matched = line if _GENERIC_DIRECTIVE_RE.match(line) else window
            if len(matched.split()) >= 5 and _ASSESSMENT_NOUN_RE.search(matched):
                directive = matched
            elif not weak_directive:
                weak_directive = matched
        if directive:
            prompt = prompt or directive
            break
    stem = "\n".join(body)
    if prompt:
        reasons.append("readable_prompt")
    if "?" in stem:
        score += 0.35
        reasons.append("question_mark")

    if directive:
        score += 0.60
        reasons.append("interrogative_or_directive")
    elif weak_directive:
        score += 0.30
        reasons.append("generic_directive")
    elif context:
        score += 0.20
        reasons.append("assessment_context")

    mcq_matches = _MCQ_OPTION_RE.findall(cleaned)
    choice_count = len(mcq_matches) + (2 if has_tf_pair else 0)
    non_menu_body = [line for line in body if not _UI_MENU_HEADER_RE.match(line)]
    if len(mcq_matches) >= 2:
        has_completion_or_substantive_stem = any(
            ("|" not in line)
            and (
                line.rstrip().endswith(":")
                or (
                    line.rstrip().endswith((".", "..."))
                    and len(line) >= 15
                    and len(line.split()) >= 3
                )
            )
            for line in non_menu_body
        )
        if len(mcq_matches) >= 3 and has_completion_or_substantive_stem:
            score += 0.60
        elif any(len(line) >= min_length for line in non_menu_body):
            score += 0.35
        else:
            score += 0.20
        reasons.append("multiple_choice_options")

    if has_tf_pair and any(len(line) >= 20 and len(line.split()) >= 4 for line in non_menu_body):
        score += 0.60
        reasons.append("true_false_options")

    if number is not None and (any(len(line) >= min_length for line in body) or choice_count >= 2):
        has_substantive_stem = any(
            len(line) >= 20 and len(line.split()) >= 4 for line in body
        )
        score += 0.60 if (has_substantive_stem or choice_count >= 2) else 0.35
        reasons.append("question_label")

    adjacent_blank = any(
        _STANDALONE_BLANK_LINE_RE.match(body[i + 1])
        and (
            body[i].rstrip().endswith((":", "="))
            or (len(body[i]) >= 15 and len(body[i].split()) >= 3)
        )
        for i in range(len(body) - 1)
    )
    if _BLANK_RE.search(stem) or adjacent_blank:
        score += 0.60 if len(cleaned) >= 15 else 0.30
        reasons.append("fill_in_blank")

    if _EQUATION_PROMPT_RE.search(stem):
        score += 0.60
        reasons.append("equation_prompt")

    has_menu_header = any(_UI_MENU_HEADER_RE.match(line) for line in body)
    if (
        has_visual_figure
        and visual_figure_confidence_boost > 0.0
        and bool(stem)
        and not has_menu_header
        and (
            number is not None
            or choice_count >= 2
            or bool(directive)
            or bool(weak_directive)
            or "?" in stem
            or "fill_in_blank" in reasons
            or "equation_prompt" in reasons
        )
    ):
        score += visual_figure_confidence_boost
        reasons.append("visual_figure")

    confidence = min(1.0, round(score, 3))
    is_question = bool(stem or pbq_prompt) and confidence >= min_confidence
    if has_menu_header and not is_question:
        reasons.append("ui_menu")
    return QuestionClassification(
        is_question=is_question,
        confidence=confidence,
        reasons=reasons,
        number=number,
        prompt=prompt or weak_directive or next((line for line in body if len(line) >= min_length), ""),
        choice_count=choice_count,
        is_pbq=bool(pbq_prompt),
    )


def _find_visual_cue(text: str) -> str | None:
    """Return the matched visual-reference cue, ignoring non-visual boilerplate."""
    sanitized = _NON_VISUAL_PHRASE_RE.sub(" ", text)
    if match := _VISUAL_CONTEXT_RE.search(sanitized):
        return match.group(0)
    if match := _VISUAL_NOUN_RE.search(sanitized):
        return match.group(0)
    return None


def _find_math_or_code_reason(cleaned: str, *, raw_text: str = "") -> str | None:
    """Return a short reason tag if text contains math/code patterns OCR may mangle."""
    if _NON_ASCII_MATH_RE.search(cleaned):
        return "non_ascii_symbol"
    if _SYMBOLIC_MATH_RE.search(cleaned):
        return "symbolic_math"
    lines = [ln for ln in cleaned.splitlines() if ln.strip()]
    if len(lines) >= 2:
        if any(_CODE_LINE_SYNTAX_RE.search(ln) for ln in lines):
            return "multiline_code"
        indented = sum(
            1 for ln in (raw_text or cleaned).splitlines()
            if ln.startswith(("  ", "\t")) and ln.strip()
        )
        if indented >= 2:
            return "multiline_code"
    return None


def has_visual_cue(text: str) -> bool:
    """Return True if text explicitly references a graph, diagram, table, or figure."""
    return _find_visual_cue(text) is not None


def evaluate_text_only_safety(
    text: str,
    *,
    has_visual_figure: bool,
    ocr_score: float,
    min_ocr_score: float = 0.84,
    figure_detail: str = "",
) -> tuple[bool, str | None]:
    """Return ``(is_safe, vision_reason)`` for text-only vs vision routing."""
    lines = content_lines(text)
    if _find_pbq_prompt(lines):
        return False, "performance_based_task"
    if has_visual_figure:
        detail = f"({figure_detail})" if figure_detail else ""
        return False, f"has_figure{detail}"
    if ocr_score < min_ocr_score:
        return False, f"ocr_score({ocr_score:.2f}<{min_ocr_score:.2f})"
    cleaned = "\n".join(lines)
    if len(cleaned) < 8:
        return False, "text_too_short"
    if visual_match := _find_visual_cue(cleaned):
        compact = " ".join(visual_match.split())[:40]
        return False, f"visual_keyword({compact})"
    if math_code_reason := _find_math_or_code_reason(cleaned, raw_text=text):
        return False, f"math_code({math_code_reason})"
    return True, None


def is_safe_text_only_question(
    text: str,
    *,
    has_visual_figure: bool,
    ocr_mean_score: float,
    min_ocr_score: float = 0.84,
) -> bool:
    """Return True only when a question is strictly safe to answer without its image."""
    safe, _ = evaluate_text_only_safety(
        text,
        has_visual_figure=has_visual_figure,
        ocr_score=ocr_mean_score,
        min_ocr_score=min_ocr_score,
    )
    return safe
