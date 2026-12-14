"""Unit tests for Layer 3 Stage 2 ExpressionDecoder integrity and baseline comparison."""

from __future__ import annotations

import pytest

from cellgemma_gate.decoder_audit import (
    audit_quantization_safety,
    compare_with_mean_delta_baseline,
    detect_sign_flip_sensitivity,
    validate_decoder_match,
    validate_truncated_prefix_guard,
)


def test_allows_matching_v1_decoders_and_blocks_mismatches() -> None:
    assert validate_decoder_match("tahoe", "tahoe", assay_type="single_cell_pseudobulk").passed
    assert validate_decoder_match("k562", "k562", assay_type="crispri_pseudobulk").passed

    # Cross-dataset mismatch (tahoe vs k562)
    mismatch = validate_decoder_match("tahoe", "k562")
    assert mismatch.passed is False
    assert mismatch.status == "FAIL"

    # Bulk RNA-seq is incompatible with single-cell pseudobulk Stage 2 decoders
    bulk_mismatch = validate_decoder_match("tahoe", "tahoe", assay_type="bulk_rna_seq")
    assert bulk_mismatch.passed is False
    assert bulk_mismatch.status == "FAIL"

    # Out-of-scope v1.0 decoders, including SciPlex 1-index shift warning
    sciplex = validate_decoder_match("sciplex", "sciplex")
    assert sciplex.passed is False
    assert sciplex.status == "FAIL"
    assert any("1-index" in msg.lower() or "shifted" in msg.lower() for msg in sciplex.violations)


def test_blocks_truncated_prefix_without_total_up_down_counts() -> None:
    blocked = validate_truncated_prefix_guard(
        emitted_up_count=100,
        emitted_down_count=100,
        total_up_count=None,
        total_down_count=None,
        is_truncated=True,
    )
    assert blocked.passed is False
    assert blocked.status == "FAIL"

    inconsistent = validate_truncated_prefix_guard(
        emitted_up_count=150,
        emitted_down_count=100,
        total_up_count=120,
        total_down_count=100,
        is_truncated=True,
    )
    assert inconsistent.passed is False
    assert inconsistent.status == "FAIL"

    allowed = validate_truncated_prefix_guard(
        emitted_up_count=100,
        emitted_down_count=100,
        total_up_count=960,
        total_down_count=625,
        is_truncated=True,
    )
    assert allowed.passed is True
    assert allowed.status == "PASS"


def test_detects_tail_sign_flip_sensitivity_and_sign_violations() -> None:
    # A clean head emission in tahoe (<167) with matching signs and healthy delta magnitude
    clean = detect_sign_flip_sensitivity(
        "tahoe",
        [
            {"gene": "H1-0", "sign": 1, "rank": 0, "delta": 0.45},
            {"gene": "GAPDH", "sign": -1, "rank": 0, "delta": -0.32},
        ],
        list_length=256,
    )
    assert clean.passed is True
    assert clean.status == "PASS"
    assert clean.warnings == []

    # Unclamped forward() sign violation (-B2M -> +0.003) and tail rank (>167 in tahoe)
    tail_and_flip = detect_sign_flip_sensitivity(
        "tahoe",
        [
            {"gene": "B2M", "sign": -1, "rank": 170, "delta": 0.003},
            {"gene": "MYC", "sign": 1, "rank": 200, "delta": 0.0004},
        ],
        list_length=256,
    )
    assert tail_and_flip.passed is True
    assert tail_and_flip.status == "WARN"
    assert len(tail_and_flip.warnings) >= 2


def test_quantization_safety_flags_ple_and_unbenchmarked_4bit() -> None:
    ple_bad = audit_quantization_safety("mlx-8bit", quantize_ple=True)
    assert ple_bad.passed is False
    assert ple_bad.status == "FAIL"

    bnb_warn = audit_quantization_safety("bnb-4bit")
    assert bnb_warn.passed is True
    assert bnb_warn.status == "WARN"

    q4km_warn = audit_quantization_safety("Q4_K_M")
    assert q4km_warn.passed is True
    assert q4km_warn.status == "WARN"
    assert any("-10.50" in w for w in q4km_warn.warnings)

    q8_ok = audit_quantization_safety("Q8_0")
    assert q8_ok.passed is True
    assert q8_ok.status == "PASS"


def test_compare_with_mean_delta_baseline_computes_paired_metrics() -> None:
    genes = ["MYC", "EGFR", "GAPDH", "ACTB"]
    ctrl_expr = [2.0, 1.0, 4.0, 3.0]
    mean_delta = {"MYC": -0.2, "EGFR": 0.1, "GAPDH": 0.05, "ACTB": -0.1}
    # baseline = [1.8, 1.1, 4.05, 2.9]; pred_expr shifts further in same direction
    pred_expr = [1.6, 1.3, 4.10, 2.8]

    metrics = compare_with_mean_delta_baseline(
        genes=genes,
        ctrl_expr=ctrl_expr,
        pred_expr=pred_expr,
        mean_delta_global=mean_delta,
    )

    assert metrics["gene_count"] == 4
    assert metrics["sign_agreement_pct"] == pytest.approx(100.0)
    assert metrics["pearson_r_vs_mean_delta"] == pytest.approx(0.992774, abs=1e-4)
    assert metrics["l2_ratio_vs_mean_delta"] > 1.0
    assert metrics["residual_l2_norm"] > 0.0
    assert metrics["nonzero_residual_genes"] == 4
