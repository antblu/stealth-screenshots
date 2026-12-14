"""Recognize changes in completed shell output within a hands-on question."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from rapidfuzz import fuzz

from app.detection.classifier import (
    QuestionClassification,
    hands_on_instruction_lines,
    shell_prompt_command,
)
from app.detection.ocr import OcrResult
from app.detection.similarity import normalize_text


def _terminal_lines(ocr: OcrResult) -> list[str]:
    lines = [line.strip() for line in ocr.text.splitlines() if line.strip()]
    if len(lines) != len(ocr.boxes) or not lines:
        return lines

    # On a split screen, OCR can interleave the instructions and terminal by row.
    left_edges = [
        float(points[:, 0].min()) if points.ndim == 2 else float(points[0])
        for box in ocr.boxes if (points := np.asarray(box)).size
    ]
    if len(left_edges) != len(lines):
        return lines
    prompts = [x for line, x in zip(lines, left_edges) if shell_prompt_command(line) is not None]
    if prompts:
        return [line for line, x in zip(lines, left_edges) if x >= min(prompts) - 12]
    return lines


def _same_output(left: str, right: str) -> bool:
    if left == right:
        return True
    # Treat changed quantities and device paths as evidence even if the sentence is similar.
    significant = r"\d[\d.]*|/[\w./-]+"
    return (
        re.findall(significant, left) == re.findall(significant, right)
        and fuzz.ratio(left, right) >= 94.0
    )


@dataclass(frozen=True, slots=True)
class HandsOnFrame:
    number: str | None
    prompt: str
    instructions: frozenset[str]
    completed_commands: tuple[tuple[str, str], ...]

    @classmethod
    def from_ocr(cls, classification: QuestionClassification, ocr: OcrResult) -> HandsOnFrame:
        instructions = hands_on_instruction_lines(ocr.text)
        completed: list[tuple[str, str]] = []
        output: list[str] = []
        previous_command = ""
        for line in _terminal_lines(ocr):
            command = shell_prompt_command(line)
            if command is None:
                if previous_command and line not in instructions:
                    output.append(" ".join(line.lower().split()))
                continue
            if previous_command:
                completed.append((previous_command, "\n".join(output)))
            # A command on the bottom prompt is still being typed or is running.
            previous_command = " ".join(command.lower().split())
            output = []
        return cls(
            classification.number,
            normalize_text(classification.prompt),
            frozenset(normalize_text(line) for line in instructions),
            tuple(completed[-8:]),
        )

    def same_task(self, other: HandsOnFrame) -> bool:
        if self.number and other.number and self.number != other.number:
            return False
        return (
            self.prompt == other.prompt
            or fuzz.ratio(self.prompt, other.prompt) >= 92.0
            or len(self.instructions & other.instructions) >= 2
            or bool(self.instructions and self.instructions == other.instructions)
        )

    def has_new_output(self, previous: HandsOnFrame) -> bool:
        if not self.completed_commands:
            return False
        if self.completed_commands == previous.completed_commands:
            return False
        command, output = self.completed_commands[-1]
        if not output:
            return False
        return not any(
            fuzz.ratio(command, old_command) >= 94.0 and _same_output(output, old_output)
            for old_command, old_output in previous.completed_commands
        )
