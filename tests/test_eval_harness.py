"""Unit tests for Layer 4 multi-seed eval harness and cache validation (CPU-only)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from cellgemma_gate.eval_harness import (
    EvalScenario,
    InferenceOutput,
    LlamaCppCompletionBackend,
    SamplingConfig,
    build_curated_scenarios,
    build_sensitivity_scenarios,
    compare_sensitivity_pairs,
    evaluate_scenario,
    parse_residual_output,
    run_eval_suite,
    validate_results_cache_payload,
)


def test_parse_residual_output_extracts_signed_genes_and_validity() -> None:
    valid_genes = {"MYC", "GAPDH", "ACTB", "B2M"}
    raw = "+MYC -GAPDH +ACTB +MYC -UNKNOWN +B2M<turn|>"
    parsed = parse_residual_output(raw, valid_genes=valid_genes)

    assert parsed.up_genes == ["MYC", "ACTB", "B2M"]
    assert parsed.down_genes == ["GAPDH"]
    assert parsed.invalid_tokens == ["UNKNOWN"]
    # 5 valid prefixed tokens (including duplicate +MYC) out of 6 prefixed tokens
    assert parsed.syntactic_validity_pct == pytest.approx(83.33, abs=0.05)


def test_llamacpp_backend_uses_raw_completion_and_rejects_chat_endpoint() -> None:
    with pytest.raises(ValueError, match="chat"):
        LlamaCppCompletionBackend("http://127.0.0.1:8080/v1/chat/completions")

    captured: dict[str, object] = {}

    def fake_http_post(url: str, payload: dict[str, object]) -> dict[str, object]:
        captured["url"] = url
        captured["payload"] = payload
        return {"content": "+H1-0 -GAPDH", "tokens_predicted": 4}

    backend = LlamaCppCompletionBackend(
        "http://127.0.0.1:8080",
        quantization="Q8_0",
        http_post=fake_http_post,
    )
    out = backend.generate(
        "<|turn>user\nhello\nTarget: <turn|>\n<|turn>model\n",
        seed=42,
        sampling=SamplingConfig(),
    )

    assert captured["url"] == "http://127.0.0.1:8080/completion"
    sent_payload = captured["payload"]
    assert isinstance(sent_payload, dict)
    assert sent_payload["temperature"] == 0.7
    assert sent_payload["stop"] == ["<turn|>"]
    assert sent_payload["add_special"] is True
    assert out.raw_text == "+H1-0 -GAPDH"
    assert out.tokens_generated == 4


def test_evaluate_scenario_multi_seed_and_validate_results_cache(tmp_path: Path) -> None:
    genes = ["MYC", "GAPDH", "ACTB", "EGFR"]
    controls_sample = {
        "tahoe": {
            "genes": genes,
            "cells": [{"cell_id": "c0", "expression": [3.5, 4.0, 2.5, 0.2]}],
        },
        "k562": {
            "genes": genes,
            "cells": [{"cell_id": "k0", "expression": [3.0, 4.2, 2.8, 0.0]}],
        },
    }
    kg_sentences = {"MYC": "MYC\nMYC encodes a nuclear phosphoprotein."}
    mean_deltas = {
        "tahoe": {"MYC": -0.2, "GAPDH": 0.05, "ACTB": -0.1, "EGFR": 0.01},
        "k562": {"MYC": -0.4, "GAPDH": 0.02, "ACTB": -0.05, "EGFR": 0.0},
    }

    scenarios = build_curated_scenarios(
        controls_sample=controls_sample,
        kg_sentences=kg_sentences,
        mean_deltas=mean_deltas,
        top_k_genes=3,  # puts EGFR (0.2, rank #4) outside Top-3 window
    )
    assert len(scenarios) == 2
    assert scenarios[0].dataset == "tahoe"
    assert scenarios[1].dataset == "k562"

    class StubRealLikeBackend:
        runtime_name = "llamacpp-completion"
        quantization = "Q8_0"
        revision = "test-rev"

        def generate(
            self,
            wrapped_prompt: str,
            *,
            seed: int,
            sampling: SamplingConfig,
        ) -> InferenceOutput:
            assert sampling.temperature == 0.7
            text = "+MYC -GAPDH +ACTB" if seed != 44 else "+MYC -ACTB +GAPDH"
            return InferenceOutput(
                raw_text=text,
                latency_ms=120.0 + seed,
                peak_vram_mb=8200.0,
                tokens_generated=6,
                runtime=self.runtime_name,
                quantization=self.quantization,
                revision=self.revision,
            )

    backend = StubRealLikeBackend()
    run_res = evaluate_scenario(
        scenarios[0],
        backend=backend,
        seeds=(42, 43, 44),
        top_k_genes=3,
    )
    assert run_res["provenance"]["_generated"] is True
    assert run_res["stability"]["seed_count"] == 3
    assert 0.0 <= run_res["stability"]["pairwise_jaccard_mean"] <= 1.0
    assert run_res["baseline_comparison"]["mean_delta_global_present"] is True

    cache_payload = run_eval_suite(
        scenarios,
        backend=backend,
        seeds=(42, 43, 44),
        top_k_genes=3,
    )
    assert validate_results_cache_payload(cache_payload) == []

    # Reject synthetic/mock runtime tags in production cache validation
    bad_payload = json.loads(json.dumps(cache_payload))
    bad_payload["runs"][0]["provenance"]["runtime"] = "mock"
    errors = validate_results_cache_payload(bad_payload)
    assert any("runtime" in err.lower() for err in errors)

    # Reject missing _generated=true
    bad_gen = json.loads(json.dumps(cache_payload))
    bad_gen["provenance"]["_generated"] = False
    assert validate_results_cache_payload(bad_gen)


def test_eval_scenario_accepts_custom_stage2_decoder_metrics() -> None:
    scenario = EvalScenario(
        scenario_id="tahoe_panobinostat",
        dataset="tahoe",
        decoder="tahoe",
        perturbation_text="Drug name: Panobinostat\nDrug SMILES: CCO\nConcentration: 0.5 uM",
        genes=["MYC", "GAPDH", "ACTB"],
        ctrl_expr=[3.0, 4.0, 2.0],
        mean_delta_global={"MYC": -0.2, "GAPDH": 0.05, "ACTB": -0.1},
        target_gene="MYC",
    )

    class SimpleBackend:
        runtime_name = "transformers-bf16"
        quantization = "bf16"
        revision = "6212145e"

        def generate(
            self,
            wrapped_prompt: str,
            *,
            seed: int,
            sampling: SamplingConfig,
        ) -> InferenceOutput:
            assert wrapped_prompt.startswith("<bos><|turn>user\n")
            return InferenceOutput(
                raw_text="+MYC -GAPDH",
                latency_ms=250.0,
                peak_vram_mb=15100.0,
                tokens_generated=4,
                runtime=self.runtime_name,
                quantization=self.quantization,
                revision=self.revision,
            )

    def fake_stage2_pred(up: list[str], down: list[str]) -> list[float]:
        assert up == ["MYC"]
        assert down == ["GAPDH"]
        return [2.7, 4.1, 1.9]

    res = evaluate_scenario(
        scenario,
        backend=SimpleBackend(),
        seeds=(42,),
        stage2_predict=fake_stage2_pred,
    )
    assert res["baseline_comparison"]["gene_count"] == 3
    assert "pearson_r_vs_mean_delta" in res["baseline_comparison"]


def test_cli_validate_cache_accepts_valid_fixture_and_rejects_broken(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    fixture = repo_root / "tests" / "fixtures" / "sample_results_cache.json"

    ok = subprocess.run(
        [sys.executable, "-m", "cellgemma_gate.cli", "validate-cache", str(fixture), "--json"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0
    assert json.loads(ok.stdout)["summary"]["overall_status"] == "PASS"

    broken = tmp_path / "broken_cache.json"
    broken.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "provenance": {"_generated": False, "runtime": "mock"},
                "runs": [],
                "baseline_comparison": {},
            }
        ),
        encoding="utf-8",
    )
    bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "cellgemma_gate.cli",
            "validate-cache",
            str(broken),
            "--allowed-root",
            str(tmp_path),
            "--json",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
    assert json.loads(bad.stdout)["summary"]["overall_status"] == "FAIL"


def test_sensitivity_scenarios_and_stage2_suite_comparison(tmp_path: Path) -> None:
    from tests.test_decoder_audit import _write_synthetic_decoder

    dec_root = tmp_path / "decoders"
    _write_synthetic_decoder(dec_root / "tahoe")
    _write_synthetic_decoder(dec_root / "k562")

    genes = ["MYC", "GAPDH", "ACTB", "NF1", "EGFR"]
    controls_sample = {
        "tahoe": {
            "genes": genes,
            "cells": [{"cell_id": "c0", "expression": [3.5, 4.0, 2.5, 5.0, 0.2]}],
        },
        "k562": {
            "genes": genes,
            "cells": [{"cell_id": "k0", "expression": [1.0, 4.2, 2.8, 0.5, 0.0]}],
        },
    }
    kg_sentences = {
        "MYC": "MYC\nMYC encodes a nuclear phosphoprotein.",
        "GAPDH": "GAPDH\nGAPDH encodes glyceraldehyde-3-phosphate dehydrogenase.",
    }
    mean_deltas = {
        "tahoe": {"MYC": -0.2, "GAPDH": 0.05, "ACTB": -0.1, "NF1": 0.03, "EGFR": 0.01},
        "k562": {"MYC": -0.4, "GAPDH": 0.02, "ACTB": -0.05, "NF1": 0.0, "EGFR": 0.0},
    }

    scenarios = build_sensitivity_scenarios(
        controls_sample=controls_sample,
        kg_sentences=kg_sentences,
        mean_deltas=mean_deltas,
        top_k_genes=3,
    )
    ids = {s.scenario_id for s in scenarios}
    assert "tahoe_panobinostat_0.5uM_cell0" in ids
    assert "tahoe_panobinostat_0.5uM_smiles_aromatic_cell0" in ids
    assert "tahoe_panobinostat_5.0uM_cell0" in ids
    assert "tahoe_trametinib_0.5uM_cell0" in ids
    assert "k562_myc_knockdown_cell0" in ids
    assert "k562_gapdh_knockdown_cell0" in ids

    class PromptResponsiveBackend:
        runtime_name = "transformers-bf16"
        quantization = "bf16"
        revision = "test-rev"

        def generate(
            self,
            wrapped_prompt: str,
            *,
            seed: int,
            sampling: SamplingConfig,
        ) -> InferenceOutput:
            del seed, sampling
            if "Trametinib" in wrapped_prompt:
                text = "+NF1 -ACTB"
            elif "5.0 uM" in wrapped_prompt:
                text = "+NF1 +ACTB -GAPDH"
            elif "Cc1[nH]c2ccccc2c1" in wrapped_prompt:
                # Simulate SMILES non-invariance drift on aromatic form
                text = "-MYC +ACTB"
            elif "Gene knockdown: GAPDH" in wrapped_prompt:
                text = "-GAPDH +NF1"
            else:
                text = "+MYC -GAPDH"
            return InferenceOutput(
                raw_text=text,
                latency_ms=100.0,
                peak_vram_mb=9000.0,
                tokens_generated=4,
                runtime=self.runtime_name,
                quantization=self.quantization,
                revision=self.revision,
            )

    payload = run_eval_suite(
        scenarios,
        backend=PromptResponsiveBackend(),
        seeds=(42, 43),
        top_k_genes=3,
        decoders_root=dec_root,
    )
    assert validate_results_cache_payload(payload) == []
    assert payload["baseline_comparison"]["stage2_numeric_runs"] == len(scenarios)

    first_run = payload["runs"][0]
    assert first_run["baseline_comparison"]["stage2_numeric_available"] is True
    assert first_run["baseline_comparison"]["prior_vs_residual"]["prior_only_pct"] > 0.0
    assert "up_genes" in first_run["seeds"][0]
    assert "hit_max_tokens" in first_run["seeds"][0]

    pairs = payload["sensitivity_comparisons"]
    assert len(pairs) == 4
    by_group = {p["pair_group"]: p for p in pairs}
    assert by_group["smiles_invariance"]["status"] == "WARN"
    assert by_group["drug_contrast"]["status"] == "PASS"
    assert by_group["dose_contrast"]["status"] == "PASS"
    assert by_group["gene_contrast"]["status"] == "PASS"
    assert isinstance(compare_sensitivity_pairs(payload["runs"]), list)
