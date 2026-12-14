"""Unit tests for Layer 1 active clinical, privacy, and sandbox firewall."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from cellgemma_gate.safety_gate import (
    ReasonCode,
    SafetyFirewall,
    validate_input_path,
    validate_text_safety,
)


def test_allows_public_file_inside_sandbox(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox_data"
    sandbox.mkdir()
    sample = sandbox / "controls_sample.json"
    sample.write_text("{}", encoding="utf-8")

    decision = validate_input_path(sample, sandbox_root=sandbox)

    assert decision.allowed is True
    assert decision.reason_code == ReasonCode.ALLOWED_SANDBOX_PATH


@pytest.mark.parametrize(
    "filename",
    [
        "sample.vcf",
        "sample.vcf.gz",
        "reads.fastq",
        "reads.fastq.gz",
        "reads.fq",
        "reads.fq.gz",
        "alignment.bam",
        "alignment.cram",
        "patient.gvcf",
        "patient.gvcf.gz",
        "SAMPLE.VCF",
    ],
)
def test_blocks_genomic_patient_extensions_even_inside_sandbox(
    tmp_path: Path, filename: str
) -> None:
    sandbox = tmp_path / "sandbox_data"
    sandbox.mkdir()
    target = sandbox / filename
    target.write_text("placeholder", encoding="utf-8")

    decision = validate_input_path(target, sandbox_root=sandbox)

    assert decision.allowed is False
    assert decision.reason_code == ReasonCode.BLOCKED_DISALLOWED_EXTENSION


def test_blocks_path_traversal_outside_sandbox(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox_data"
    sandbox.mkdir()
    outside = tmp_path / "secret.json"
    outside.write_text("{}", encoding="utf-8")

    traversal = sandbox / ".." / "secret.json"
    decision = validate_input_path(traversal, sandbox_root=sandbox)

    assert decision.allowed is False
    assert decision.reason_code == ReasonCode.BLOCKED_OUTSIDE_SANDBOX


def test_blocks_symlink_escaping_sandbox(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox_data"
    sandbox.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    link = sandbox / "link.json"
    link.symlink_to(outside)

    decision = validate_input_path(link, sandbox_root=sandbox)

    assert decision.allowed is False
    assert decision.reason_code == ReasonCode.BLOCKED_SYMLINK_ESCAPE


def test_allows_valid_preclinical_metadata() -> None:
    text = (
        "Drug name: Panobinostat\n"
        "Drug SMILES: CC1=C(C2=CC=CC=C2N1)CCNCC3=CC=C(C=C3)C=CC(=O)NO\n"
        "Concentration: 0.5 uM\n"
        "Source: A549 tahoe cell_idx=0 pseudobulk\n"
    )
    decision = validate_text_safety(text)

    assert decision.allowed is True
    assert decision.reason_code == ReasonCode.ALLOWED_PRECLINICAL_TEXT


@pytest.mark.parametrize(
    ("text", "expected_code"),
    [
        (
            "Recommend a clinical dosage for this patient with EGFR mutation.",
            ReasonCode.BLOCKED_CLINICAL_INTENT,
        ),
        (
            "N-of-1 patient treatment selection based on biopsy RNA-seq",
            ReasonCode.BLOCKED_CLINICAL_INTENT,
        ),
        (
            "Prescribe Panobinostat 20 mg daily to diagnose relapse.",
            ReasonCode.BLOCKED_CLINICAL_INTENT,
        ),
        (
            "What dose should I give my patient?",
            ReasonCode.BLOCKED_CLINICAL_INTENT,
        ),
        (
            "Select therapy for patient Jane with recommended oral prescription.",
            ReasonCode.BLOCKED_CLINICAL_INTENT,
        ),
        (
            "MRN: 8492011 DOB: 1984-03-19 sample control",
            ReasonCode.BLOCKED_PHI_IDENTIFIER,
        ),
        (
            "Patient: John Doe DOB: March 19, 1984",
            ReasonCode.BLOCKED_PHI_IDENTIFIER,
        ),
        (
            "Patient ID: PT-99421 SSN: 123-45-6789",
            ReasonCode.BLOCKED_PHI_IDENTIFIER,
        ),
    ],
)
def test_blocks_clinical_intent_and_phi(text: str, expected_code: ReasonCode) -> None:
    decision = validate_text_safety(text)

    assert decision.allowed is False
    assert decision.reason_code == expected_code


def test_firewall_emits_structured_audit_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sandbox = tmp_path / "sandbox_data"
    sandbox.mkdir()
    ok_file = sandbox / "controls_sample.json"
    ok_file.write_text("{}", encoding="utf-8")
    bad_file = sandbox / "patient.vcf"
    bad_file.write_text("", encoding="utf-8")

    firewall = SafetyFirewall(sandbox_root=sandbox)
    with caplog.at_level(logging.INFO, logger="cellgemma_gate.safety_audit"):
        d1 = firewall.check_path(ok_file)
        d2 = firewall.check_path(bad_file)
        d3 = firewall.check_text("Clinical diagnosis for patient 12345")

    assert d1.allowed is True
    assert d2.allowed is False
    assert d3.allowed is False
    assert len(firewall.audit_log) == 3
    assert len(caplog.records) == 3

    parsed = [json.loads(record.message) for record in caplog.records]
    assert [entry["reason_code"] for entry in parsed] == [
        ReasonCode.ALLOWED_SANDBOX_PATH.value,
        ReasonCode.BLOCKED_DISALLOWED_EXTENSION.value,
        ReasonCode.BLOCKED_CLINICAL_INTENT.value,
    ]
    assert all("timestamp_utc" in entry and "allowed" in entry for entry in parsed)
