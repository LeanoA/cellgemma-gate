"""Unit and CLI smoke tests for provenance.py and cli.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from cellgemma_gate.contract_guard import build_cellgemma_prompt, build_tahoe_perturbation
from cellgemma_gate.provenance import (
    GateCheckItem,
    ProvenanceRecord,
    build_gate_report,
    sha256_bytes,
    sha256_file,
    validate_gate_report_payload,
)


def test_provenance_enforces_generated_true_and_sha256(tmp_path: Path) -> None:
    sample = tmp_path / "asset.txt"
    sample.write_bytes(b"cellgemma")
    assert sha256_file(sample) == sha256_bytes(b"cellgemma")

    with pytest.raises(ValueError, match="_generated"):
        ProvenanceRecord(_generated=False)  # type: ignore[arg-type]

    prov = ProvenanceRecord(
        revision="6212145e",
        runtime="cpu-offline",
        quantization="bf16",
        decoder="tahoe",
        seed=42,
        asset_sha256={"asset.txt": sha256_file(sample)},
    )
    report = build_gate_report(
        provenance=prov,
        gates=[
            GateCheckItem(
                id="safety.sandbox",
                category="safety",
                status="PASS",
                measured="sandbox_data/controls_sample.json",
                threshold="inside sandbox_data",
                remediation="",
            )
        ],
        baseline_comparison={"mean_delta_global_present": True, "pearson_r_vs_mean_delta": 0.8},
    )
    payload = json.loads(report.to_json())
    assert payload["schema_version"] == "1.0.0"
    assert payload["provenance"]["_generated"] is True
    assert payload["summary"] == {"passed": 1, "warned": 0, "failed": 0, "overall_status": "PASS"}
    assert validate_gate_report_payload(payload) == []

    # Mutating _generated=False must fail schema validation
    payload["provenance"]["_generated"] = False
    assert validate_gate_report_payload(payload)


def _run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "cellgemma_gate.cli", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_check_prompt_pass_and_fail(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox_data"
    sandbox.mkdir()
    pert = build_tahoe_perturbation("Panobinostat", "CCO", "0.5 uM")
    prompt = build_cellgemma_prompt(pert, ["GAPDH", "ACTB"], [3.0, 2.0], [3.1, 1.9])

    valid_file = sandbox / "valid_prompt.txt"
    valid_file.write_text(prompt, encoding="utf-8")

    ok = _run_cli(
        ["check-prompt", "--input", str(valid_file), "--sandbox-root", str(sandbox), "--json"],
        cwd=tmp_path,
    )
    assert ok.returncode == 0
    ok_json = json.loads(ok.stdout)
    assert ok_json["summary"]["overall_status"] == "PASS"
    assert ok_json["provenance"]["_generated"] is True

    # Clinical prompt inside sandbox must fail with non-zero exit code
    bad_file = sandbox / "clinical_prompt.txt"
    bad_file.write_text("Recommend clinical dosage for my patient.", encoding="utf-8")
    fail = _run_cli(
        ["check-prompt", "--input", str(bad_file), "--sandbox-root", str(sandbox), "--json"],
        cwd=tmp_path,
    )
    assert fail.returncode != 0
    fail_json = json.loads(fail.stdout)
    assert fail_json["summary"]["overall_status"] == "FAIL"


def test_cli_check_target_and_audit_tokenizer_and_run_gate(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox_data"
    sandbox.mkdir()

    # 1. check-target catching EGFR rank #1,835 outside Top-1,000
    genes = [f"GENE{i:04d}" for i in range(1, 2001)]
    genes[1834] = "EGFR"
    genes[98] = "NF1"
    expr = [float(2001 - i) for i in range(1, 2001)]
    cell_file = sandbox / "tahoe_cell0.json"
    cell_file.write_text(json.dumps({"genes": genes, "expression": expr}), encoding="utf-8")

    egfr_res = _run_cli(
        [
            "check-target",
            "--target",
            "EGFR",
            "--input",
            str(cell_file),
            "--sandbox-root",
            str(sandbox),
            "--json",
        ],
        cwd=tmp_path,
    )
    assert egfr_res.returncode != 0
    assert json.loads(egfr_res.stdout)["summary"]["overall_status"] == "FAIL"

    nf1_res = _run_cli(
        [
            "check-target",
            "--target",
            "NF1",
            "--input",
            str(cell_file),
            "--sandbox-root",
            str(sandbox),
            "--json",
        ],
        cwd=tmp_path,
    )
    assert nf1_res.returncode == 0
    assert json.loads(nf1_res.stdout)["summary"]["overall_status"] == "PASS"

    # 2. audit-tokenizer detecting stock NORMAL token vs patched USER_DEFINED
    tok_file = sandbox / "tokenizer.json"
    tok_file.write_text(
        json.dumps({"added_tokens": [{"id": 262145, "content": "MYC", "special": False}]}),
        encoding="utf-8",
    )
    types_bad = sandbox / "types_bad.json"
    types_bad.write_text(json.dumps({"262145": 1}), encoding="utf-8")
    tok_fail = _run_cli(
        [
            "audit-tokenizer",
            "--tokenizer-json",
            str(tok_file),
            "--token-types-json",
            str(types_bad),
            "--sandbox-root",
            str(sandbox),
            "--json",
        ],
        cwd=tmp_path,
    )
    assert tok_fail.returncode != 0

    # 3. audit-decoder mismatch vs match
    dec_fail = _run_cli(
        ["audit-decoder", "--dataset", "tahoe", "--decoder", "k562", "--json"],
        cwd=tmp_path,
    )
    assert dec_fail.returncode != 0
    dec_ok = _run_cli(
        ["audit-decoder", "--dataset", "tahoe", "--decoder", "tahoe", "--json"],
        cwd=tmp_path,
    )
    assert dec_ok.returncode == 0

    # 4. run-gate end-to-end CPU payload
    pert = build_tahoe_perturbation("Panobinostat", "CCO", "0.5 uM")
    case_genes = ["MYC", "GAPDH", "ACTB"]
    ctrl = [2.0, 4.0, 3.0]
    md = {"MYC": -0.2, "GAPDH": 0.05, "ACTB": -0.1}
    baseline = [max(0.0, c + md[g]) for g, c in zip(case_genes, ctrl, strict=True)]
    pred = [1.7, 4.1, 2.85]
    prompt = build_cellgemma_prompt(pert, case_genes, ctrl, baseline)
    run_file = sandbox / "gate_case.json"
    run_file.write_text(
        json.dumps(
            {
                "dataset": "tahoe",
                "decoder": "tahoe",
                "assay_type": "single_cell_pseudobulk",
                "quantization": "bf16",
                "runtime": "transformers",
                "endpoint": "transformers.generate",
                "add_special_tokens": False,
                "prompt": prompt,
                "genes": case_genes,
                "ctrl_expr": ctrl,
                "pred_expr": pred,
                "mean_delta_global": md,
                "target_gene": "MYC",
            }
        ),
        encoding="utf-8",
    )
    gate_ok = _run_cli(
        ["run-gate", "--input", str(run_file), "--sandbox-root", str(sandbox), "--json"],
        cwd=tmp_path,
    )
    assert gate_ok.returncode == 0
    gate_payload = json.loads(gate_ok.stdout)
    assert gate_payload["summary"]["overall_status"] == "PASS"
    assert validate_gate_report_payload(gate_payload) == []
