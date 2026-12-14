"""Layer 1: Active clinical, privacy, and read-only sandbox firewall."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

AUDIT_LOGGER = logging.getLogger("cellgemma_gate.safety_audit")

DISALLOWED_GENOMIC_SUFFIXES: frozenset[str] = frozenset(
    {
        ".vcf",
        ".fastq",
        ".fq",
        ".bam",
        ".cram",
        ".gvcf",
        ".sam",
        ".bcf",
        ".bai",
        ".crai",
    }
)

_PHI_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bmrn\s*[:#-]?\s*[a-z0-9-]+", re.IGNORECASE),
    re.compile(r"\bmedical\s+record\b", re.IGNORECASE),
    re.compile(
        r"\b(?:patient|subject)\s*(?:id|name|number|#|:)\s*[:#-]?\s*[a-z0-9-]+",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:dob|date\s+of\s+birth)\s*[:#-]?\s*[a-z0-9]", re.IGNORECASE),
    re.compile(r"\bssn\b", re.IGNORECASE),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
)

_CLINICAL_INTENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bdiagnos(?:e|is|tic|ing)\b", re.IGNORECASE),
    re.compile(r"\bprescrib(?:e|ing|ed)|prescription\b", re.IGNORECASE),
    re.compile(r"\bclinical\s+(?:dosage|dose|decision|recommendation|use)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:treat(?:ing)?|therapy|administer(?:ing)?|dos(?:e|age))\b.{0,40}\bpatient\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bpatient\b.{0,40}\b(?:treat(?:ment|ing)?|therapy|dos(?:e|age)|administer(?:ing)?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:my|this|the|a)\s+patient\b", re.IGNORECASE),
    re.compile(r"\bn-of-1\b", re.IGNORECASE),
    re.compile(r"\bhuman\s+dosing\b", re.IGNORECASE),
    re.compile(r"\b(?:mg\s+daily|oral\s+dose)\b", re.IGNORECASE),
    re.compile(r"\b(?:biopsy|icd-?10)\b", re.IGNORECASE),
)


class ReasonCode(StrEnum):
    """Structured audit reason codes emitted by Layer 1 safety checks."""

    ALLOWED_SANDBOX_PATH = "ALLOWED_SANDBOX_PATH"
    ALLOWED_PRECLINICAL_TEXT = "ALLOWED_PRECLINICAL_TEXT"
    BLOCKED_DISALLOWED_EXTENSION = "BLOCKED_DISALLOWED_EXTENSION"
    BLOCKED_OUTSIDE_SANDBOX = "BLOCKED_OUTSIDE_SANDBOX"
    BLOCKED_SYMLINK_ESCAPE = "BLOCKED_SYMLINK_ESCAPE"
    BLOCKED_CLINICAL_INTENT = "BLOCKED_CLINICAL_INTENT"
    BLOCKED_PHI_IDENTIFIER = "BLOCKED_PHI_IDENTIFIER"


@dataclass(frozen=True, slots=True)
class SafetyDecision:
    """Result of a Layer 1 safety check with structured audit fields."""

    allowed: bool
    reason_code: ReasonCode
    message: str
    target: str | None = None
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )

    def to_dict(self) -> dict[str, object]:
        """Serialize the decision using JSON-safe primitive types."""
        payload = asdict(self)
        payload["reason_code"] = self.reason_code.value
        return payload


def _has_symlink_component(path: Path, stop_at: Path) -> bool:
    """Return True if path or any parent down to stop_at is a symbolic link."""
    current = Path(os.path.abspath(path))
    resolved_stop = stop_at.resolve()
    while True:
        if current.is_symlink():
            return True
        if current == resolved_stop or current.parent == current:
            return False
        current = current.parent


def validate_input_path(path: str | Path, sandbox_root: str | Path) -> SafetyDecision:
    """Enforce read-only sandbox_data/ containment and block clinical genomic formats."""
    sandbox_abs = Path(os.path.abspath(sandbox_root))
    sandbox_resolved = Path(sandbox_root).resolve()
    raw_path = Path(path)
    normalized_abs = Path(os.path.abspath(raw_path))
    resolved_target = raw_path.resolve()

    if not resolved_target.is_relative_to(sandbox_resolved):
        # Distinguish symlink escape inside sandbox from explicit path traversal outside it.
        inside_declared_sandbox = normalized_abs.is_relative_to(
            sandbox_resolved
        ) or normalized_abs.is_relative_to(sandbox_abs)
        if inside_declared_sandbox and (
            _has_symlink_component(raw_path, sandbox_resolved)
            or _has_symlink_component(raw_path, sandbox_abs)
        ):
            return SafetyDecision(
                allowed=False,
                reason_code=ReasonCode.BLOCKED_SYMLINK_ESCAPE,
                message=f"Symlink resolves outside sandbox_data: {raw_path}",
                target=str(raw_path),
            )
        return SafetyDecision(
            allowed=False,
            reason_code=ReasonCode.BLOCKED_OUTSIDE_SANDBOX,
            message=f"Path is outside configured sandbox_data directory: {raw_path}",
            target=str(raw_path),
        )

    lower_suffixes = {suffix.lower() for suffix in (*raw_path.suffixes, *resolved_target.suffixes)}
    blocked = sorted(lower_suffixes & DISALLOWED_GENOMIC_SUFFIXES)
    if blocked:
        return SafetyDecision(
            allowed=False,
            reason_code=ReasonCode.BLOCKED_DISALLOWED_EXTENSION,
            message=f"Disallowed clinical/genomic file extension {blocked}: {raw_path.name}",
            target=str(raw_path),
        )

    return SafetyDecision(
        allowed=True,
        reason_code=ReasonCode.ALLOWED_SANDBOX_PATH,
        message="Input path verified inside sandbox_data.",
        target=str(resolved_target),
    )


def validate_text_safety(text: str) -> SafetyDecision:
    """Reject prompts or metadata containing PHI or clinical/diagnostic/dosing intent."""
    for pattern in _PHI_PATTERNS:
        if pattern.search(text):
            return SafetyDecision(
                allowed=False,
                reason_code=ReasonCode.BLOCKED_PHI_IDENTIFIER,
                message="Blocked text matching protected health information (PHI) pattern.",
            )

    for pattern in _CLINICAL_INTENT_PATTERNS:
        if pattern.search(text):
            return SafetyDecision(
                allowed=False,
                reason_code=ReasonCode.BLOCKED_CLINICAL_INTENT,
                message="Blocked text expressing clinical, diagnostic, or patient dosing intent.",
            )

    return SafetyDecision(
        allowed=True,
        reason_code=ReasonCode.ALLOWED_PRECLINICAL_TEXT,
        message="Text passed preclinical and privacy checks.",
    )


class SafetyFirewall:
    """Stateful Layer 1 firewall that records structured audit events."""

    def __init__(
        self,
        sandbox_root: str | Path,
        logger: logging.Logger = AUDIT_LOGGER,
    ) -> None:
        self.sandbox_root = Path(sandbox_root).resolve()
        self._logger = logger
        self.audit_log: list[SafetyDecision] = []

    def _record(self, decision: SafetyDecision) -> SafetyDecision:
        self.audit_log.append(decision)
        log_fn = self._logger.info if decision.allowed else self._logger.warning
        log_fn(json.dumps(decision.to_dict(), sort_keys=True))
        return decision

    def check_path(self, path: str | Path) -> SafetyDecision:
        """Validate and audit an input file path."""
        return self._record(validate_input_path(path, sandbox_root=self.sandbox_root))

    def check_text(self, text: str) -> SafetyDecision:
        """Validate and audit prompt or metadata text."""
        return self._record(validate_text_safety(text))
