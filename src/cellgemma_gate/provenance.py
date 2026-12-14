"""Layer 4: Governed provenance schema, SHA256 helpers, and GateReport serialization."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION: str = "1.0.0"
DEFAULT_MODEL_ID: str = "google/cellgemma-e4b"

GateCategory = Literal["safety", "contract", "tokenizer", "biology", "decoder", "eval"]
GateStatus = Literal["PASS", "WARN", "FAIL"]


def sha256_bytes(data: bytes) -> str:
    """Compute hex SHA256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA256 digest of a file in fixed chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    """Governed provenance metadata required for every CellGemma gate report or cache entry."""

    _generated: bool = True
    model_id: str = DEFAULT_MODEL_ID
    revision: str = "unverified-offline"
    runtime: str = "cpu-offline"
    quantization: str = "none"
    decoder: str = "tahoe"
    seed: int = 42
    temperature: float = 0.7
    top_k: int = 64
    top_p: float = 0.95
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )
    asset_sha256: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self._generated is not True:
            raise ValueError("ProvenanceRecord requires _generated=True.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize with explicit _generated=true key."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GateCheckItem:
    """Single check entry inside a GateReport."""

    id: str
    category: GateCategory
    status: GateStatus
    measured: Any
    threshold: Any
    remediation: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize check item to primitive dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GateSummary:
    """Aggregated counts and overall pass/fail verdict."""

    passed: int
    warned: int
    failed: int
    overall_status: Literal["PASS", "FAIL"]

    @classmethod
    def from_gates(cls, gates: Sequence[GateCheckItem]) -> GateSummary:
        """Compute summary counts from gate items."""
        passed = sum(1 for g in gates if g.status == "PASS")
        warned = sum(1 for g in gates if g.status == "WARN")
        failed = sum(1 for g in gates if g.status == "FAIL")
        return cls(
            passed=passed,
            warned=warned,
            failed=failed,
            overall_status="FAIL" if failed > 0 else "PASS",
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to primitive dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GateReport:
    """Machine-readable evaluation gate output schema (Section 4.2)."""

    provenance: ProvenanceRecord
    gates: list[GateCheckItem]
    summary: GateSummary
    baseline_comparison: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete GateReport to JSON-safe dictionary."""
        return {
            "schema_version": self.schema_version,
            "provenance": self.provenance.to_dict(),
            "gates": [gate.to_dict() for gate in self.gates],
            "summary": self.summary.to_dict(),
            "baseline_comparison": self.baseline_comparison,
        }

    def to_json(self, *, compact: bool = True) -> str:
        """Render GateReport as JSON string."""
        if compact:
            return json.dumps(self.to_dict(), separators=(",", ":"), sort_keys=False)
        return json.dumps(self.to_dict(), indent=2)


def build_gate_report(
    provenance: ProvenanceRecord,
    gates: Sequence[GateCheckItem],
    baseline_comparison: Mapping[str, Any] | None = None,
) -> GateReport:
    """Construct a GateReport with derived summary counts."""
    gate_list = list(gates)
    return GateReport(
        provenance=provenance,
        gates=gate_list,
        summary=GateSummary.from_gates(gate_list),
        baseline_comparison=dict(baseline_comparison or {}),
    )


def validate_gate_report_payload(payload: Mapping[str, Any]) -> list[str]:
    """Validate an untrusted GateReport JSON payload; return list of schema errors."""
    errors: list[str] = []

    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"Expected schema_version {SCHEMA_VERSION!r}.")

    prov = payload.get("provenance")
    if not isinstance(prov, Mapping):
        errors.append("Missing or non-object 'provenance'.")
    else:
        if prov.get("_generated") is not True:
            errors.append("provenance._generated must be boolean true.")
        for key in (
            "model_id",
            "revision",
            "runtime",
            "quantization",
            "decoder",
            "seed",
            "temperature",
            "timestamp_utc",
        ):
            if key not in prov:
                errors.append(f"provenance missing required key {key!r}.")

    gates = payload.get("gates")
    if not isinstance(gates, list):
        errors.append("Missing or non-list 'gates'.")
        gates = []

    valid_statuses = {"PASS", "WARN", "FAIL"}
    counted = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for idx, gate in enumerate(gates):
        if not isinstance(gate, Mapping):
            errors.append(f"gates[{idx}] must be an object.")
            continue
        status = gate.get("status")
        if status not in valid_statuses:
            errors.append(f"gates[{idx}].status {status!r} invalid.")
        else:
            counted[str(status)] += 1

    summary = payload.get("summary")
    if not isinstance(summary, Mapping):
        errors.append("Missing or non-object 'summary'.")
    else:
        expected_overall = "FAIL" if counted["FAIL"] > 0 else "PASS"
        if summary.get("passed") != counted["PASS"]:
            errors.append("summary.passed does not match gates count.")
        if summary.get("warned") != counted["WARN"]:
            errors.append("summary.warned does not match gates count.")
        if summary.get("failed") != counted["FAIL"]:
            errors.append("summary.failed does not match gates count.")
        if summary.get("overall_status") != expected_overall:
            errors.append("summary.overall_status does not match failed count.")

    baseline = payload.get("baseline_comparison")
    if not isinstance(baseline, Mapping):
        errors.append("Missing or non-object 'baseline_comparison'.")

    return errors
