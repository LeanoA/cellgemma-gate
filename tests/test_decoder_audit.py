"""Unit tests for Layer 3 Stage 2 ExpressionDecoder integrity and baseline comparison."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from cellgemma_gate.decoder_audit import (
    audit_prior_vs_residual,
    audit_quantization_safety,
    compare_with_mean_delta_baseline,
    detect_sign_flip_sensitivity,
    load_expression_decoder,
    reconstruct_stage2_expression,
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


def _write_synthetic_decoder(decoder_dir: Path) -> None:
    decoder_dir.mkdir(parents=True, exist_ok=True)
    (decoder_dir / "config.json").write_text(
        json.dumps({"input_dim": 12, "hidden_dims": [4, 4]}), encoding="utf-8"
    )
    tensors: dict[str, tuple[str, list[int], list[float] | list[int]]] = {
        "mlp.0.weight": ("F32", [13], [1.0] * 13),
        "mlp.0.bias": ("F32", [13], [0.0] * 13),
        "mlp.0.running_mean": ("F32", [13], [0.0] * 13),
        "mlp.0.running_var": ("F32", [13], [1.0] * 13),
        "mlp.1.weight": ("F32", [4, 13], [0.05] * (4 * 13)),
        "mlp.1.bias": ("F32", [4], [0.1] * 4),
        "mlp.3.weight": ("F32", [4, 4], [0.1] * 16),
        "mlp.3.bias": ("F32", [4], [0.0] * 4),
        "mlp.5.weight": ("F32", [1, 4], [0.25, -0.1, 0.05, 0.1]),
        "mlp.5.bias": ("F32", [1], [0.15]),
    }
    header: dict[str, object] = {}
    body = bytearray()
    for name, (dtype, shape, vals) in tensors.items():
        start = len(body)
        fmt = f"<{len(vals)}f" if dtype == "F32" else f"<{len(vals)}q"
        body.extend(struct.pack(fmt, *vals))
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(body)]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    (decoder_dir / "model.safetensors").write_bytes(
        struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body)
    )


def test_pure_python_expression_decoder_and_reconstruct(tmp_path: Path) -> None:
    dec_dir = tmp_path / "tahoe"
    _write_synthetic_decoder(dec_dir)

    decoder = load_expression_decoder(dec_dir)
    genes = ["MYC", "GAPDH", "EGFR"]
    ctrl_expr = [2.0, 4.0, 0.3]
    mean_delta = {"MYC": -0.2, "GAPDH": 0.05, "EGFR": 0.02}

    res = reconstruct_stage2_expression(
        up_genes=["MYC"],
        down_genes=["GAPDH"],
        genes=genes,
        ctrl_expr=ctrl_expr,
        mean_delta_global=mean_delta,
        decoder=decoder,
    )
    assert len(res.pred_expr) == 3
    # EGFR was not emitted by Stage 1 so residual stays 0 -> equals clipped baseline
    assert res.residual_raw[2] == pytest.approx(0.0)
    assert res.pred_expr[2] == pytest.approx(0.32)
    # Emitted genes receive non-zero decoder deltas
    assert res.residual_raw[0] != 0.0
    assert res.residual_raw[1] != 0.0


def test_audit_prior_vs_residual_separates_prior_abstention_from_signal() -> None:
    genes = ["NF1", "GAPDH", "EGFR", "TP53"]
    ctrl_expr = [3.0, 4.0, 0.2, 1.5]
    mean_delta = {"NF1": 0.1, "GAPDH": -0.05, "EGFR": 0.02, "TP53": 0.0}
    # baseline = [3.1, 3.95, 0.22, 1.5]
    # Only NF1 and GAPDH shifted by Stage 2 residual; EGFR & TP53 stay pure prior
    pred_expr = [3.45, 3.70, 0.22, 1.5]

    audit = audit_prior_vs_residual(
        genes=genes,
        ctrl_expr=ctrl_expr,
        pred_expr=pred_expr,
        mean_delta_global=mean_delta,
        up_genes=["NF1"],
        down_genes=["GAPDH"],
        target_gene="EGFR",
        target_rank=2062,
    )
    assert audit["gene_count"] == 4
    assert audit["named_gene_count"] == 2
    assert audit["prior_only_gene_count"] == 2
    assert audit["prior_only_pct"] == pytest.approx(50.0)
    assert audit["residual_active_gene_count"] == 2
    assert audit["residual_to_baseline_l2_ratio"] > 0.0
    assert audit["target_gene_audit"]["target_gene"] == "EGFR"
    assert audit["target_gene_audit"]["named_in_stage1"] is False
    assert audit["target_gene_audit"]["verdict"] == "PRIOR_ONLY_ABSTAIN"
    assert audit["target_gene_audit"]["specific_residual_b"] == pytest.approx(0.0)
    assert audit["target_gene_audit"]["source_window_rank"] == 2062
