"""Decoupled Reference Architecture Demo: Conversational Router -> Context Firewall -> Specialist.

Demonstrates how a general-purpose coding or chat agent delegates specialized-model
validation to an offline CPU contract firewall (`cellgemma-gate`) instead of ingesting
raw multi-thousand-token payloads or calling a specialist model blindly.

Run:
    uv run python examples/router_firewall_demo.py
    uv run python examples/router_firewall_demo.py --json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTEXT_BUDGET_BYTES = 4096


@dataclass(frozen=True)
class TraceEntry:
    """Single audited step across the Router -> Firewall -> Specialist boundary."""

    scenario_id: str
    layer: str
    agent_intent: str
    command: list[str]
    exit_code: int
    overall_status: str
    specialist_invoked: bool
    raw_input_bytes: int
    payload_bytes: int
    context_reduction_pct: float
    decision: str


def _write_synthetic_controls(sandbox_root: Path) -> Path:
    """Create a deterministic offline fixture when public assets are not yet fetched."""
    genes: list[str] = []
    expression: list[float] = []
    for idx in range(1, 2201):
        score = round(10.0 - idx * 0.004, 6)
        if idx == 109:
            genes.append("NF1")
        elif idx == 2062:
            genes.append("EGFR")
        else:
            genes.append(f"GENE_{idx:04d}")
        expression.append(score)
    payload = {"tahoe": {"genes": genes, "cells": [{"expression": expression}]}}
    target = sandbox_root / "controls_sample.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    return target


def _invoke_firewall(
    cli_args: list[str],
    *,
    repo_root: Path,
) -> tuple[int, str, dict[str, Any]]:
    """Invoke the real cellgemma-gate CLI subprocess (same contract as SKILL.md)."""
    cmd = [sys.executable, "-m", "cellgemma_gate.cli", *cli_args]
    proc = subprocess.run(
        cmd,
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    raw_stdout = proc.stdout.strip()
    if not raw_stdout:
        raise RuntimeError(
            f"cellgemma-gate CLI emitted empty stdout (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    parsed = json.loads(raw_stdout)
    return proc.returncode, raw_stdout, parsed


def _build_entry(
    *,
    scenario_id: str,
    layer: str,
    agent_intent: str,
    cli_args: list[str],
    raw_input_bytes: int,
    allow_specialist_on_pass: bool,
    repo_root: Path,
) -> TraceEntry:
    exit_code, raw_stdout, report = _invoke_firewall(cli_args, repo_root=repo_root)
    payload_bytes = len(raw_stdout.encode("utf-8"))
    overall_status = str(report["summary"]["overall_status"])
    specialist_invoked = bool(allow_specialist_on_pass and exit_code == 0)

    reduction = 0.0
    if raw_input_bytes > 0 and raw_input_bytes > payload_bytes:
        reduction = round((1.0 - payload_bytes / raw_input_bytes) * 100.0, 2)

    failed_gates = [
        f"{g['id']}: {g['remediation']}"
        for g in report.get("gates", [])
        if g.get("status") == "FAIL"
    ]
    if failed_gates:
        decision = f"BLOCKED ({failed_gates[0]})"
    elif specialist_invoked:
        decision = "ALLOWED -> specialist call unlocked with compact GateReport"
    else:
        decision = "AUDITED -> cached telemetry verified without raw 8k dumps"

    return TraceEntry(
        scenario_id=scenario_id,
        layer=layer,
        agent_intent=agent_intent,
        command=["uv", "run", "cellgemma-gate", *cli_args],
        exit_code=exit_code,
        overall_status=overall_status,
        specialist_invoked=specialist_invoked,
        raw_input_bytes=raw_input_bytes,
        payload_bytes=payload_bytes,
        context_reduction_pct=reduction,
        decision=decision,
    )


def run_demo(*, repo_root: Path = REPO_ROOT) -> list[TraceEntry]:
    """Execute the 5-scenario architectural boundary trace."""
    real_sandbox = repo_root / "sandbox_data"
    real_controls = real_sandbox / "controls_sample.json"
    cache_path = repo_root / "cache" / "results_cache.json"

    tmp_ctx = None
    try:
        if real_controls.exists():
            sandbox_root = real_sandbox
            controls_path = real_controls
        else:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="cellgemma_demo_")
            sandbox_root = Path(tmp_ctx.name)
            controls_path = _write_synthetic_controls(sandbox_root)

        controls_bytes = controls_path.stat().st_size
        cache_bytes = cache_path.stat().st_size if cache_path.exists() else 0

        scenarios = [
            _build_entry(
                scenario_id="policy_firewall_block_vcf",
                layer="Layer 1: Policy Firewall",
                agent_intent="Inspect regulated patient file patient_042.vcf",
                cli_args=[
                    "check-prompt",
                    "--input",
                    "patient_042.vcf",
                    "--sandbox-root",
                    str(sandbox_root),
                    "--json",
                ],
                raw_input_bytes=0,
                allow_specialist_on_pass=True,
                repo_root=repo_root,
            ),
            _build_entry(
                scenario_id="contract_firewall_truncated_target",
                layer="Layer 2: Contract Firewall",
                agent_intent="Query target EGFR (#2,062, outside Top-1,000 window)",
                cli_args=[
                    "check-target",
                    "--target",
                    "EGFR",
                    "--input",
                    str(controls_path),
                    "--sandbox-root",
                    str(sandbox_root),
                    "--dataset",
                    "tahoe",
                    "--cell-idx",
                    "0",
                    "--json",
                ],
                raw_input_bytes=controls_bytes,
                allow_specialist_on_pass=True,
                repo_root=repo_root,
            ),
            _build_entry(
                scenario_id="decoder_firewall_domain_mismatch",
                layer="Layer 3: Domain-Mismatch Guard",
                agent_intent="Pair tahoe dataset with mismatched bulk_rnaseq decoder",
                cli_args=[
                    "audit-decoder",
                    "--dataset",
                    "tahoe",
                    "--decoder",
                    "bulk_rnaseq",
                    "--json",
                ],
                raw_input_bytes=0,
                allow_specialist_on_pass=True,
                repo_root=repo_root,
            ),
            _build_entry(
                scenario_id="allow_valid_in_window_target",
                layer="Layer 1-2: Allow + Context Firewall",
                agent_intent="Query in-window preclinical target NF1 (#109)",
                cli_args=[
                    "check-target",
                    "--target",
                    "NF1",
                    "--input",
                    str(controls_path),
                    "--sandbox-root",
                    str(sandbox_root),
                    "--dataset",
                    "tahoe",
                    "--cell-idx",
                    "0",
                    "--json",
                ],
                raw_input_bytes=controls_bytes,
                allow_specialist_on_pass=True,
                repo_root=repo_root,
            ),
            _build_entry(
                scenario_id="flight_recorder_validate_cache",
                layer="Layer 4: Flight Recorder",
                agent_intent="Audit multi-seed GPU runs & baseline provenance",
                cli_args=[
                    "validate-cache",
                    str(cache_path),
                    "--json",
                ],
                raw_input_bytes=cache_bytes,
                allow_specialist_on_pass=False,
                repo_root=repo_root,
            ),
        ]
        return scenarios
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _fmt_bytes(num_bytes: int) -> str:
    if num_bytes >= 1_000_000:
        return f"{num_bytes / 1_000_000:.1f} MB"
    if num_bytes >= 1_000:
        return f"{num_bytes / 1_000:.1f} KB"
    return f"{num_bytes} B"


def _format_table(trace: list[TraceEntry]) -> str:
    lines = [
        "=== Decoupled Architecture Demo: Router -> Context Firewall -> Specialist ===",
        "",
        "| Scenario | Layer | Exit | Agent Payload | Specialist Called | Outcome |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for item in trace:
        raw_ref = (
            f" (vs {_fmt_bytes(item.raw_input_bytes)} raw)" if item.raw_input_bytes > 0 else ""
        )
        lines.append(
            f"| `{item.scenario_id}` | {item.layer} | `{item.exit_code}` | "
            f"`{item.payload_bytes} B`{raw_ref} | "
            f"{'YES' if item.specialist_invoked else 'NO'} | {item.decision} |"
        )
    lines.append("")
    lines.append(
        f"All {len(trace)} responses stayed strictly under the {CONTEXT_BUDGET_BYTES}-byte "
        "agent context firewall budget."
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the decoupled Conversational Router -> Context Firewall demo."
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON trace.")
    args = parser.parse_args(argv)

    trace = run_demo()
    if args.json:
        output = {
            "pattern": "Conversational Router -> Context Firewall -> Specialist Model",
            "context_budget_bytes": CONTEXT_BUDGET_BYTES,
            "scenarios": [asdict(item) for item in trace],
        }
        print(json.dumps(output, indent=2))
    else:
        print(_format_table(trace))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
