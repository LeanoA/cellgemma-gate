"""Integration tests for Agent Skill compliance and <4 KB context-firewall budget."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from cellgemma_gate.contract_guard import build_cellgemma_prompt, build_tahoe_perturbation
from cellgemma_gate.provenance import validate_gate_report_payload

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_PATH = REPO_ROOT / ".agents" / "skills" / "cellgemma-gate" / "SKILL.md"
CONTEXT_FIREWALL_MAX_BYTES = 4096


def _parse_frontmatter(markdown: str) -> dict[str, str]:
    match = re.match(r"^---\n(.*?)\n---\n", markdown, re.DOTALL)
    assert match is not None, "SKILL.md must begin with YAML frontmatter delimited by ---"
    parsed: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line and not line.startswith(" "):
            key, value = line.split(":", 1)
            parsed[key.strip()] = value.strip().strip('"').strip("'")
    return parsed


def test_skill_frontmatter_and_required_sections() -> None:
    assert SKILL_PATH.exists(), f"Missing skill file at {SKILL_PATH}"
    content = SKILL_PATH.read_text(encoding="utf-8")
    fm = _parse_frontmatter(content)

    assert fm["name"] == "cellgemma-gate"
    assert re.fullmatch(r"[a-z0-9-]{1,64}", fm["name"]) is not None
    assert fm["description"].startswith("Trigger:")
    assert "\n" not in fm["description"]
    assert len(fm["description"]) <= 250
    assert fm.get("license") == "Apache-2.0"

    for section in (
        "## Activation Contract",
        "## Hard Rules",
        "## Decision Gates",
        "## Execution Steps",
        "## Output Contract",
        "## References",
    ):
        assert section in content

    for subcommand in (
        "check-prompt",
        "check-target",
        "audit-tokenizer",
        "audit-decoder",
        "run-gate",
    ):
        assert subcommand in content

    assert "preclinical" in content.lower()
    assert "fda" in content.lower()


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "cellgemma_gate.cli", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_outputs_stay_under_4kb_context_firewall_for_20k_gene_payloads(
    tmp_path: Path,
) -> None:
    sandbox = tmp_path / "sandbox_data"
    sandbox.mkdir()

    # 1. 20,000-gene expression matrix (>250 KB raw input)
    n_genes = 20_000
    genes = [f"GENE{i:05d}" for i in range(n_genes)]
    genes[98] = "NF1"
    genes[1834] = "EGFR"
    ctrl_expr = [float(n_genes - i) / 1000.0 for i in range(n_genes)]
    mean_delta = {g: (0.05 if i % 2 == 0 else -0.05) for i, g in enumerate(genes)}
    baseline_expr = [max(0.0, c + mean_delta[g]) for g, c in zip(genes, ctrl_expr, strict=True)]
    pred_expr = [max(0.0, b + (0.02 if i % 3 == 0 else -0.01)) for i, b in enumerate(baseline_expr)]

    expr_file = sandbox / "tahoe_20k.json"
    expr_file.write_text(json.dumps({"genes": genes, "expression": ctrl_expr}), encoding="utf-8")
    assert expr_file.stat().st_size > 250_000

    res_target = _run_cli(
        [
            "check-target",
            "--target",
            "EGFR",
            "--input",
            str(expr_file),
            "--sandbox-root",
            str(sandbox),
            "--json",
        ]
    )
    assert res_target.returncode != 0
    assert len(res_target.stdout.encode("utf-8")) < CONTEXT_FIREWALL_MAX_BYTES
    assert validate_gate_report_payload(json.loads(res_target.stdout)) == []

    # 2. 20,000 broken added_tokens in tokenizer.json (>1 MB raw input)
    added_tokens = [
        {"id": 262_000 + i, "content": genes[i], "special": False} for i in range(n_genes)
    ]
    token_types = {str(262_000 + i): 1 for i in range(n_genes)}
    tok_file = sandbox / "tokenizer_20k.json"
    tok_file.write_text(json.dumps({"added_tokens": added_tokens}), encoding="utf-8")
    types_file = sandbox / "types_20k.json"
    types_file.write_text(json.dumps(token_types), encoding="utf-8")
    assert tok_file.stat().st_size > 1_000_000

    res_tok = _run_cli(
        [
            "audit-tokenizer",
            "--tokenizer-json",
            str(tok_file),
            "--token-types-json",
            str(types_file),
            "--sandbox-root",
            str(sandbox),
            "--json",
        ]
    )
    assert res_tok.returncode != 0
    assert len(res_tok.stdout.encode("utf-8")) < CONTEXT_FIREWALL_MAX_BYTES
    tok_payload = json.loads(res_tok.stdout)
    assert validate_gate_report_payload(tok_payload) == []
    assert tok_payload["gates"][-1]["measured"]["mismatched"] == n_genes

    # 3. Full run-gate with 1,000-gene prompt + 20,000-gene baseline + 500 emissions
    pert = build_tahoe_perturbation(
        "Panobinostat",
        "CC1=C(C2=CC=CC=C2N1)CCNCC3=CC=C(C=C3)C=CC(=O)NO",
        "0.5 uM",
    )
    prompt = build_cellgemma_prompt(pert, genes, ctrl_expr, baseline_expr, top_k=1000)
    predicted_deltas = [
        {"gene": genes[i], "sign": 1 if i % 2 == 0 else -1, "rank": i, "delta": 0.05}
        for i in range(500)
    ]
    run_file = sandbox / "run_20k.json"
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
                "genes": genes,
                "ctrl_expr": ctrl_expr,
                "pred_expr": pred_expr,
                "mean_delta_global": mean_delta,
                "target_gene": "NF1",
                "predicted_deltas": predicted_deltas,
                "list_length": 500,
            }
        ),
        encoding="utf-8",
    )
    assert run_file.stat().st_size > 500_000

    res_gate = _run_cli(
        [
            "run-gate",
            "--input",
            str(run_file),
            "--sandbox-root",
            str(sandbox),
            "--json",
        ]
    )
    assert res_gate.returncode == 0
    assert len(res_gate.stdout.encode("utf-8")) < CONTEXT_FIREWALL_MAX_BYTES
    gate_payload = json.loads(res_gate.stdout)
    assert validate_gate_report_payload(gate_payload) == []
    assert gate_payload["summary"]["overall_status"] == "PASS"
