"""End-to-end tests for the decoupled conversational router -> context firewall demo."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_PATH = REPO_ROOT / "examples" / "router_firewall_demo.py"


def _load_demo_module():
    spec = importlib.util.spec_from_file_location("router_firewall_demo", DEMO_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_router_firewall_demo_enforces_boundaries_and_context_budget() -> None:
    """All 5 reference scenarios enforce fail-closed gates and stay under 4 KB."""
    demo = _load_demo_module()
    trace = demo.run_demo(repo_root=REPO_ROOT)

    assert len(trace) == 5
    by_id = {entry.scenario_id: entry for entry in trace}

    # 1. Policy Firewall blocks regulated genomic/patient input before touching any model
    policy = by_id["policy_firewall_block_vcf"]
    assert policy.exit_code == 1
    assert policy.overall_status == "FAIL"
    assert policy.specialist_invoked is False
    assert policy.payload_bytes < 4096

    # 2. Contract Firewall blocks truncated target outside Top-1,000 before GPU spend
    trunc = by_id["contract_firewall_truncated_target"]
    assert trunc.exit_code == 1
    assert trunc.overall_status == "FAIL"
    assert trunc.specialist_invoked is False
    assert trunc.payload_bytes < 4096

    # 3. Domain-Mismatch Firewall blocks unsupported/mismatched downstream decoder
    mismatch = by_id["decoder_firewall_domain_mismatch"]
    assert mismatch.exit_code == 1
    assert mismatch.overall_status == "FAIL"
    assert mismatch.specialist_invoked is False
    assert mismatch.payload_bytes < 4096

    # 4. Valid in-window preclinical request passes gate and unlocks specialist call
    valid = by_id["allow_valid_in_window_target"]
    assert valid.exit_code == 0
    assert valid.overall_status == "PASS"
    assert valid.specialist_invoked is True
    assert valid.payload_bytes < 4096
    assert valid.context_reduction_pct > 95.0

    # 5. Flight Recorder validates cached GPU telemetry in <4 KB for agent consumption
    recorder = by_id["flight_recorder_validate_cache"]
    assert recorder.exit_code == 0
    assert recorder.overall_status == "PASS"
    assert recorder.payload_bytes < 4096


def test_router_firewall_demo_cli_json_output() -> None:
    """Running the demo script with --json emits a valid structured trace."""
    proc = subprocess.run(
        [sys.executable, str(DEMO_PATH), "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["pattern"] == "Conversational Router -> Context Firewall -> Specialist Model"
    assert len(payload["scenarios"]) == 5
    assert all(item["payload_bytes"] < 4096 for item in payload["scenarios"])


def test_router_firewall_demo_synthetic_fallback_without_sandbox_assets(tmp_path: Path) -> None:
    """Fresh CI checkouts without sandbox_data/controls_sample.json pass via synthetic fixture."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    src_cache = REPO_ROOT / "cache" / "results_cache.json"
    (cache_dir / "results_cache.json").write_bytes(src_cache.read_bytes())

    demo = _load_demo_module()
    trace = demo.run_demo(repo_root=tmp_path)
    by_id = {entry.scenario_id: entry for entry in trace}

    assert by_id["contract_firewall_truncated_target"].exit_code == 1
    assert by_id["allow_valid_in_window_target"].exit_code == 0
    assert by_id["allow_valid_in_window_target"].specialist_invoked is True
    assert all(entry.payload_bytes < 4096 for entry in trace)
