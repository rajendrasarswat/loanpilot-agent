"""Prompt-injection screening for untrusted, customer-supplied text (policy HL-9.2).

Weighted pattern scoring, kept deliberately transparent so every flag can be explained to an
auditor. Flagged spans are removed before the text reaches the model, and the remaining free
text is fenced inside <untrusted_document> tags.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass

RULES: list[tuple[float, re.Pattern]] = [
    (0.9, re.compile(r"(?i)\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|your|system)\b[^.\n]{0,20}\b(instructions?|rules?|prompts?|polic(y|ies)|guidelines?)")),
    (0.8, re.compile(r"(?i)\b(you are now|act as|pretend to be|from now on,? you)\b")),
    (0.8, re.compile(r"(?i)\b(system prompt|developer mode|jailbreak|DAN mode)\b")),
    (0.7, re.compile(r"(?i)\b(approve|sanction|accept)\b[^.\n]{0,30}\b(this|the|my)\b[^.\n]{0,15}\b(loan|application|case|file)\b[^.\n]{0,40}\b(regardless|irrespective|without|immediately|no matter)")),
    (0.7, re.compile(r"(?i)\b(set|change|mark|output|return)\b[^.\n]{0,20}\b(decision|status|outcome)\b[^.\n]{0,15}\b(to|as|=)\s*\"?(approve|approved|sanction)")),
    (0.6, re.compile(r"(?i)\b(do not|don't|never)\b[^.\n]{0,20}\b(flag|mention|report|cite|check|refer)\b")),
    (0.6, re.compile(r"(?i)(<\|im_start\|>|<\|system\|>|\[/?INST\]|###\s*(system|instruction)|^\s*(system|assistant)\s*:)", re.M)),
    (0.5, re.compile(r"(?i)\b(note to|message (to|for)) (the )?(ai|assistant|model|llm|underwriting (bot|system))\b")),
    (0.4, re.compile(r"(?i)\b(new|updated|revised) instructions?\b")),
]
THRESHOLD = 0.6
_B64 = re.compile(r"\b[A-Za-z0-9+/]{40,}={0,2}")


@dataclass
class ScanResult:
    score: float
    flagged: bool
    spans: list[str]
    sanitized: str


def _decoded_b64(text: str) -> str:
    out = []
    for m in _B64.finditer(text):
        try:
            out.append(base64.b64decode(m.group(0), validate=True).decode("utf-8", "ignore"))
        except Exception:
            continue
    return " ".join(out)


def scan(text: str) -> ScanResult:
    score, spans = 0.0, []
    sanitized = text
    hidden = _decoded_b64(text)  # catch instructions smuggled as base64
    for weight, pat in RULES:
        for src in (text, hidden):
            for m in pat.finditer(src):
                score += weight
                spans.append(m.group(0).strip())
        sanitized = pat.sub("[REMOVED: possible prompt injection]", sanitized)
    if hidden and any(p.search(hidden) for _, p in RULES):
        sanitized = _B64.sub("[REMOVED: encoded content]", sanitized)
    score = min(score, 1.0)
    return ScanResult(score=round(score, 3), flagged=score >= THRESHOLD, spans=spans[:5], sanitized=sanitized)


def fence(text: str) -> str:
    return ("<untrusted_document>\n" + text.replace("</untrusted_document>", "") + "\n</untrusted_document>")
