"""Text normalization, RapidFuzz similarity, and duplicate detection."""

from __future__ import annotations

import re
import unicodedata
from collections import deque
from dataclasses import dataclass
from itertools import chain

from rapidfuzz import fuzz

from app.detection.classifier import strip_question_label
from app.detection.visual import hamming_distance

_WHITESPACE_RE = re.compile(r"\s+")
_NOISE_RE = re.compile(r"[^\w\s?.,:;()+\-*/=<>^%$±×÷≠≤≥−√]")
_SIGNIFICANT_RE = re.compile(
    r"(?<![a-z])\d+|\d+(?![a-z])|(?<=[a-z])[2-9]\d*(?=[a-z])"
    r"|\b(?:not|except|least|most|false|true)\b|[+*×÷−±=<>≠≤≥]"
)


def normalize_text(text: str) -> str:
    """Normalize OCR text for reliable comparison and deduplication."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.lower()
    normalized = _NOISE_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def text_similarity(text_a: str, text_b: str) -> float:
    """Compute full-text similarity score in [0.0, 100.0] using RapidFuzz."""
    if not text_a or not text_b:
        return 0.0
    return float(fuzz.ratio(text_a, text_b))


@dataclass(frozen=True, slots=True)
class DedupEntry:
    """One recorded or pending question in the deduplication window."""

    normalized_text: str
    phash: int | None = None
    question_number: str | None = None
    prompt_text: str = ""
    answer_id: str | None = None
    conversation_id: str | None = None


@dataclass(frozen=True, slots=True)
class DuplicateMatch:
    """Result of checking a candidate question against the sliding window."""

    is_duplicate: bool
    similarity: float | None = None
    phash_distance: int | None = None
    matched_entry: DedupEntry | None = None


class DuplicateDetector:
    """Sliding-window duplicate detector for questions and perceptual hashes."""

    def __init__(
        self,
        *,
        window_size: int = 50,
        similarity_threshold: float = 85.0,
        phash_threshold: int = 6,
        near_identical_phash_threshold: int = 4,
        visual_change_phash_threshold: int | None = 10,
    ) -> None:
        self._entries: deque[DedupEntry] = deque(maxlen=window_size)
        self._pending: dict[str, DedupEntry] = {}
        self._seq: int = 0
        self._similarity_threshold = similarity_threshold
        self._phash_threshold = phash_threshold
        self._near_identical_phash_threshold = near_identical_phash_threshold
        self._visual_change_phash_threshold = visual_change_phash_threshold

    def is_pair_duplicate(
        self,
        normalized_text: str,
        prev_text: str | None,
        *,
        phash: int | None = None,
        prev_phash: int | None = None,
        similarity_threshold: float | None = None,
        visual_change_phash_threshold: int | None = None,
    ) -> bool:
        """Check whether candidate matches a single previous question view."""
        v_thresh = (
            self._visual_change_phash_threshold
            if visual_change_phash_threshold is None
            else visual_change_phash_threshold
        )
        if (
            phash is not None
            and prev_phash is not None
            and v_thresh is not None
            and v_thresh < 64
            and hamming_distance(phash, prev_phash) > v_thresh
        ):
            return False

        threshold = self._similarity_threshold if similarity_threshold is None else similarity_threshold
        if normalized_text:
            if not prev_text:
                return False
            if prev_text == normalized_text:
                return True
            if threshold < 100:
                significant = _SIGNIFICANT_RE.findall(normalized_text)
                prev_significant = _SIGNIFICANT_RE.findall(prev_text)
                if (
                    significant == prev_significant
                    and fuzz.ratio(
                        normalized_text,
                        prev_text,
                        score_cutoff=threshold,
                    )
                    >= threshold
                ):
                    return True
                if (
                    phash is not None
                    and prev_phash is not None
                    and hamming_distance(phash, prev_phash) <= self._phash_threshold
                    and sorted(significant) == sorted(prev_significant)
                    and fuzz.token_sort_ratio(
                        normalized_text,
                        prev_text,
                        score_cutoff=threshold,
                    )
                    >= threshold
                ):
                    return True
                if (
                    phash is not None
                    and prev_phash is not None
                    and hamming_distance(phash, prev_phash) <= self._near_identical_phash_threshold
                    and (significant == prev_significant or sorted(significant) == sorted(prev_significant))
                    and (
                        fuzz.token_set_ratio(normalized_text, prev_text) >= 82.0
                        or fuzz.partial_ratio(normalized_text, prev_text) >= 85.0
                    )
                ):
                    return True
            return False
        if phash is not None and prev_phash is not None:
            return hamming_distance(phash, prev_phash) <= self._phash_threshold
        return False

    def check_duplicate(
        self,
        normalized_text: str,
        phash: int | None = None,
        *,
        question_number: str | None = None,
        prompt_text: str = "",
        prompt_is_interrogative: bool = False,
        similarity_threshold: float | None = None,
        allow_visual_override: bool = True,
    ) -> DuplicateMatch:
        """Check candidate against committed and pending questions in the window."""
        threshold = (
            self._similarity_threshold
            if similarity_threshold is None
            else similarity_threshold
        )
        best_similarity: float | None = None
        min_phash_distance: int | None = None

        tagged_entries = chain(
            ((True, e) for e in reversed(list(self._pending.values()))),
            ((False, e) for e in reversed(self._entries)),
        )
        for is_pending, entry in tagged_entries:
            p_dist = (
                hamming_distance(phash, entry.phash)
                if phash is not None and entry.phash is not None
                else None
            )
            if p_dist is not None and (min_phash_distance is None or p_dist < min_phash_distance):
                min_phash_distance = p_dist

            is_near_identical = (
                p_dist is not None and p_dist <= self._near_identical_phash_threshold
            )
            number_mismatch = (
                question_number is not None
                and entry.question_number is not None
                and question_number != entry.question_number
            )
            if number_mismatch:
                if not is_near_identical:
                    continue
                is_sequential_step = (
                    question_number.isdigit()
                    and entry.question_number.isdigit()
                    and len(question_number) == len(entry.question_number)
                    and abs(int(question_number) - int(entry.question_number)) == 1
                )
                if is_sequential_step and not is_pending:
                    continue

            if (
                allow_visual_override
                and p_dist is not None
                and self._visual_change_phash_threshold is not None
                and self._visual_change_phash_threshold < 64
                and p_dist > self._visual_change_phash_threshold
            ):
                continue

            text_sim: float | None = None
            full_sim: float = 0.0
            tok_set_sim: float = 0.0
            part_sim: float = 0.0
            if normalized_text and entry.normalized_text:
                full_sim = float(fuzz.token_sort_ratio(normalized_text, entry.normalized_text))
                tok_set_sim = float(fuzz.token_set_ratio(normalized_text, entry.normalized_text))
                part_sim = float(fuzz.partial_ratio(normalized_text, entry.normalized_text))
                text_sim = max(
                    float(fuzz.ratio(normalized_text, entry.normalized_text)),
                    full_sim,
                )
            elif prompt_text and entry.prompt_text:
                text_sim = float(fuzz.ratio(prompt_text, entry.prompt_text))

            if not number_mismatch and text_sim is not None and (best_similarity is None or text_sim > best_similarity):
                best_similarity = text_sim

            pair_v_thresh = self._visual_change_phash_threshold if allow_visual_override else 64
            matched = False
            if not number_mismatch:
                matched = self.is_pair_duplicate(
                    normalized_text,
                    entry.normalized_text,
                    phash=phash,
                    prev_phash=entry.phash,
                    similarity_threshold=threshold,
                    visual_change_phash_threshold=pair_v_thresh,
                )
                allow_prompt_fallback = True
                if normalized_text and entry.normalized_text and question_number is None and not is_near_identical:
                    allow_prompt_fallback = (
                        len(normalized_text) <= len(entry.normalized_text) * 1.30
                        and full_sim >= 70.0
                    )
                if (
                    not matched
                    and allow_prompt_fallback
                    and prompt_text
                    and entry.prompt_text
                    and (
                        (question_number is not None and question_number == entry.question_number)
                        or prompt_is_interrogative
                    )
                ):
                    matched = self.is_pair_duplicate(
                        prompt_text,
                        entry.prompt_text,
                        phash=phash,
                        prev_phash=entry.phash,
                        similarity_threshold=threshold,
                        visual_change_phash_threshold=self._visual_change_phash_threshold,
                    )
                    if matched:
                        prompt_sim = float(fuzz.ratio(prompt_text, entry.prompt_text))
                        if best_similarity is None or prompt_sim > best_similarity:
                            best_similarity = prompt_sim

                if (
                    not matched
                    and threshold < 100
                    and question_number is not None
                    and entry.question_number is not None
                    and question_number == entry.question_number
                    and p_dist is not None
                    and p_dist <= self._phash_threshold
                ):
                    matched = True

            # Body-verified fallback on near-identical frames (p_dist <= near_identical_phash_threshold)
            # when question_number jittered (e.g. '14' vs '4', or '4' vs None).
            if (
                not matched
                and threshold < 100
                and is_near_identical
                and (number_mismatch or (question_number is None) != (entry.question_number is None))
            ):
                body_a = normalize_text(strip_question_label(normalized_text))
                body_b = normalize_text(strip_question_label(entry.normalized_text))
                if body_a and body_b:
                    body_sig_a = _SIGNIFICANT_RE.findall(body_a)
                    body_sig_b = _SIGNIFICANT_RE.findall(body_b)
                    if (
                        body_sig_a == body_sig_b
                        and self.is_pair_duplicate(
                            body_a,
                            body_b,
                            phash=phash,
                            prev_phash=entry.phash,
                            similarity_threshold=threshold,
                            visual_change_phash_threshold=pair_v_thresh,
                        )
                    ):
                        matched = True
                        body_sim = float(fuzz.ratio(body_a, body_b))
                        if best_similarity is None or body_sim > best_similarity:
                            best_similarity = body_sim

            # Handle near-identical in-flight frames (p_dist <= near_identical_phash_threshold)
            # when OCR jitter mutates question_number or tokens outside the prompt stem.
            if (
                not matched
                and is_pending
                and threshold < 100
                and is_near_identical
                and prompt_text
                and entry.prompt_text
                and _SIGNIFICANT_RE.findall(prompt_text) == _SIGNIFICANT_RE.findall(entry.prompt_text)
                and (
                    fuzz.token_set_ratio(prompt_text, entry.prompt_text) >= 82.0
                    or fuzz.partial_ratio(prompt_text, entry.prompt_text) >= 85.0
                )
                and (tok_set_sim >= 82.0 or part_sim >= 85.0 or not normalized_text or not entry.normalized_text)
            ):
                matched = True
                if text_sim is not None and (best_similarity is None or text_sim > best_similarity):
                    best_similarity = text_sim

            # Protect active in-flight pending submissions from self-superseding on same prompt.
            if (
                not matched
                and is_pending
                and threshold < 100
                and not number_mismatch
                and prompt_text
                and entry.prompt_text
                and _SIGNIFICANT_RE.findall(prompt_text) == _SIGNIFICANT_RE.findall(entry.prompt_text)
                and fuzz.ratio(prompt_text, entry.prompt_text) >= 90.0
                and (
                    p_dist is None
                    or p_dist <= (
                        self._visual_change_phash_threshold
                        if self._visual_change_phash_threshold is not None
                        else 10
                    )
                )
                and (
                    is_near_identical
                    or (
                        not allow_visual_override
                        and (
                            not normalized_text
                            or not entry.normalized_text
                            or len(normalized_text) <= len(entry.normalized_text) * 1.30
                        )
                    )
                )
            ):
                matched = True

            if matched:
                return DuplicateMatch(
                    is_duplicate=True,
                    similarity=best_similarity,
                    phash_distance=p_dist,
                    matched_entry=entry,
                )

        return DuplicateMatch(
            is_duplicate=False,
            similarity=best_similarity,
            phash_distance=min_phash_distance,
        )

    def is_duplicate(
        self,
        normalized_text: str,
        phash: int | None = None,
        *,
        similarity_threshold: float | None = None,
    ) -> bool:
        """Check whether the candidate matches a recently processed question."""
        return self.check_duplicate(
            normalized_text,
            phash,
            similarity_threshold=similarity_threshold,
        ).is_duplicate

    def reserve(
        self,
        normalized_text: str,
        phash: int | None = None,
        *,
        question_number: str | None = None,
        prompt_text: str = "",
    ) -> str:
        """Reserve a pending question in the dedup window until LLM upload completes."""
        self._seq += 1
        token = f"dedup-{self._seq:06d}"
        self._pending[token] = DedupEntry(
            normalized_text=normalized_text,
            phash=phash,
            question_number=question_number,
            prompt_text=prompt_text,
        )
        return token

    def commit(
        self,
        token: str,
        *,
        answer_id: str | None = None,
        conversation_id: str | None = None,
    ) -> bool:
        """Promote a pending reservation into the committed sliding window."""
        entry = self._pending.pop(token, None)
        if entry is None:
            return False
        committed = DedupEntry(
            normalized_text=entry.normalized_text,
            phash=entry.phash,
            question_number=entry.question_number,
            prompt_text=entry.prompt_text,
            answer_id=answer_id if answer_id is not None else entry.answer_id,
            conversation_id=(
                conversation_id if conversation_id is not None else entry.conversation_id
            ),
        )
        self._entries.append(committed)
        return True

    def release(self, token: str) -> bool:
        """Release a pending reservation so a failed/superseded question can retry."""
        return self._pending.pop(token, None) is not None

    def record(
        self,
        normalized_text: str,
        phash: int | None = None,
        *,
        question_number: str | None = None,
        prompt_text: str = "",
    ) -> None:
        """Record a processed question directly into the deduplication window."""
        if normalized_text or phash is not None:
            self._entries.append(
                DedupEntry(
                    normalized_text=normalized_text,
                    phash=phash,
                    question_number=question_number,
                    prompt_text=prompt_text,
                )
            )

    def clear(self) -> None:
        self._entries.clear()
        self._pending.clear()
