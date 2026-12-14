"""Layer 3: Stage 2 ExpressionDecoder integrity and baseline comparison."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

SUPPORTED_DECODERS: frozenset[str] = frozenset({"tahoe", "k562"})

# Verified <5% cumulative sign-inversion rank cuts (within 256-gene lists).
KNOWN_SIGN_FLIP_RANK_THRESHOLDS: dict[str, int] = {
    "tahoe": 167,
    "k562": 62,
}

# Measured accuracy deltas / unbenchmarked warning profiles.
UNBENCHMARKED_QUANTIZATIONS: frozenset[str] = frozenset(
    {"bnb-4bit", "bnb_4bit", "4bit", "nf4", "int4", "q4_0"}
)
SAFE_QUANTIZATIONS: frozenset[str] = frozenset(
    {"bf16", "fp16", "q8_0", "mlx-8bit", "mlx-8bit-ple-safe"}
)


@dataclass(frozen=True, slots=True)
class DecoderAuditResult:
    """Result of a Layer 3 Stage 2 decoder or quantization check."""

    passed: bool
    status: Literal["PASS", "WARN", "FAIL"]
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    baseline_metrics: dict[str, float | int | None] = field(default_factory=dict)


def validate_decoder_match(
    dataset_name: str,
    decoder_name: str,
    assay_type: str | None = None,
) -> DecoderAuditResult:
    """Enforce v1.0 dataset <-> decoder compatibility and block bulk RNA-seq transfer."""
    ds = dataset_name.strip().lower()
    dec = decoder_name.strip().lower()
    violations: list[str] = []

    if ds == "sciplex" or dec == "sciplex":
        violations.append(
            "SciPlex decoder is out of v1.0 scope and carries a known 1-index gene shift "
            "(genes shifted by one position during training)."
        )
    if dec not in SUPPORTED_DECODERS:
        violations.append(
            f"Unsupported decoder {decoder_name!r}; "
            f"v1.0 scope allows only {sorted(SUPPORTED_DECODERS)}."
        )
    if ds not in SUPPORTED_DECODERS:
        violations.append(
            f"Unsupported dataset {dataset_name!r}; "
            f"v1.0 scope allows only {sorted(SUPPORTED_DECODERS)}."
        )
    if ds != dec:
        violations.append(
            f"Dataset {dataset_name!r} does not match decoder {decoder_name!r}; "
            "Stage 2 decoders do not transfer across datasets."
        )

    if assay_type is not None:
        assay_tokens = set(re.split(r"[\s_\-/]+", assay_type.strip().lower()))
        if assay_tokens & {"bulk", "microarray", "clinical"}:
            violations.append(
                f"Incompatible assay {assay_type!r}; Stage 2 decoders require single-cell "
                "pseudobulk normalization and do not transfer to bulk RNA-seq."
            )

    if violations:
        return DecoderAuditResult(passed=False, status="FAIL", violations=violations)
    return DecoderAuditResult(passed=True, status="PASS")


def validate_truncated_prefix_guard(
    emitted_up_count: int,
    emitted_down_count: int,
    total_up_count: int | None,
    total_down_count: int | None,
    *,
    is_truncated: bool,
) -> DecoderAuditResult:
    """Block truncated-prefix Stage 2 decoding unless original full up/down counts are preserved."""
    if not is_truncated:
        return DecoderAuditResult(passed=True, status="PASS")

    violations: list[str] = []
    if total_up_count is None or total_down_count is None:
        violations.append(
            "Truncated gene list passed to Stage 2 ExpressionDecoder without original "
            "total_up_count and total_down_count; relative rank scaling will distort magnitudes."
        )
    else:
        if total_up_count < emitted_up_count:
            violations.append(
                f"total_up_count ({total_up_count}) cannot be less than emitted_up_count "
                f"({emitted_up_count})."
            )
        if total_down_count < emitted_down_count:
            violations.append(
                f"total_down_count ({total_down_count}) cannot be less than emitted_down_count "
                f"({emitted_down_count})."
            )

    if violations:
        return DecoderAuditResult(passed=False, status="FAIL", violations=violations)
    return DecoderAuditResult(passed=True, status="PASS")


def detect_sign_flip_sensitivity(
    decoder_name: str,
    predicted_deltas: Sequence[Mapping[str, Any]],
    *,
    list_length: int | None = None,
) -> DecoderAuditResult:
    """Detect unclamped Stage 2 sign inversions, tail rank risk, and near-zero noise."""
    dec = decoder_name.strip().lower()
    rank_cut = KNOWN_SIGN_FLIP_RANK_THRESHOLDS.get(dec)
    effective_tail_cut = int(0.6 * list_length) if list_length and list_length > 0 else None
    if rank_cut is not None and effective_tail_cut is not None:
        tail_threshold = min(rank_cut, effective_tail_cut)
    else:
        tail_threshold = rank_cut if rank_cut is not None else effective_tail_cut

    sign_flip_genes: list[str] = []
    tail_genes: list[str] = []
    near_zero_genes: list[str] = []

    for item in predicted_deltas:
        gene = str(item["gene"]).strip().upper()
        sign = int(item["sign"])
        rank = int(item["rank"])
        delta = float(item["delta"])

        if (sign > 0 and delta < 0.0) or (sign < 0 and delta > 0.0):
            sign_flip_genes.append(gene)
        if tail_threshold is not None and rank >= tail_threshold:
            tail_genes.append(gene)
        if abs(delta) < 0.001:
            near_zero_genes.append(gene)

    warnings: list[str] = []
    if sign_flip_genes:
        sample = ", ".join(sign_flip_genes[:5])
        warnings.append(
            f"{len(sign_flip_genes)} emission(s) exhibit Stage 2 sign inversion against "
            f"emitted +/- prefix (examples: {sample})."
        )
    if tail_genes:
        sample = ", ".join(tail_genes[:5])
        warnings.append(
            f"{len(tail_genes)} emission(s) lie at or past the reliable tail threshold "
            f"(rank >= {tail_threshold} for {dec}; examples: {sample})."
        )
    if near_zero_genes:
        sample = ", ".join(near_zero_genes[:5])
        warnings.append(
            f"{len(near_zero_genes)} emission(s) have |delta| < 0.001 where baseline "
            f"near-zero numerical noise yields 2-5% sign agreement (examples: {sample})."
        )

    status: Literal["PASS", "WARN"] = "WARN" if warnings else "PASS"
    return DecoderAuditResult(passed=True, status=status, warnings=warnings)


def audit_quantization_safety(
    quantization: str,
    *,
    quantize_ple: bool = False,
) -> DecoderAuditResult:
    """Audit runtime quantization for Gemma 4 PLE hazards and measured quality drops."""
    if quantize_ple:
        return DecoderAuditResult(
            passed=False,
            status="FAIL",
            violations=[
                "Quantizing Gemma 4 per_layer_* (PLE) or embed* tensors is forbidden; "
                "keep PLE and embeddings in bf16 to avoid garbage outputs."
            ],
        )

    quant_norm = quantization.strip().lower()
    if quant_norm == "q4_k_m":
        return DecoderAuditResult(
            passed=True,
            status="WARN",
            warnings=[
                "Q4_K_M quantization reduces disk size by 56.1% but loses -10.50 percentage "
                "points in measured accuracy relative to BF16."
            ],
        )
    if quant_norm in UNBENCHMARKED_QUANTIZATIONS:
        return DecoderAuditResult(
            passed=True,
            status="WARN",
            warnings=[
                f"Quantization {quantization!r} is unbenchmarked against BF16 reference; "
                "record seed stability and mean_delta_global baseline margin carefully."
            ],
        )
    if quant_norm in SAFE_QUANTIZATIONS:
        return DecoderAuditResult(passed=True, status="PASS")

    return DecoderAuditResult(
        passed=True,
        status="WARN",
        warnings=[f"Unknown quantization profile {quantization!r}; treat as unbenchmarked."],
    )


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x == 0.0 or den_y == 0.0:
        return None
    return num / (den_x * den_y)


def _cosine(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    den_x = math.sqrt(sum(x * x for x in xs))
    den_y = math.sqrt(sum(y * y for y in ys))
    if den_x == 0.0 or den_y == 0.0:
        return None
    return sum(x * y for x, y in zip(xs, ys, strict=True)) / (den_x * den_y)


def compare_with_mean_delta_baseline(
    genes: Sequence[str],
    ctrl_expr: Sequence[float],
    pred_expr: Sequence[float],
    mean_delta_global: Mapping[str, float],
) -> dict[str, float | int | None]:
    """Compute side-by-side comparison metrics against clipped mean_delta_global baseline."""
    if not (len(genes) == len(ctrl_expr) == len(pred_expr)):
        raise ValueError("genes, ctrl_expr, and pred_expr must have equal length.")
    if not genes:
        raise ValueError("genes must be non-empty for baseline comparison.")

    md_upper = {k.strip().upper(): float(v) for k, v in mean_delta_global.items()}
    pred_lfc: list[float] = []
    mean_lfc: list[float] = []
    residual_lfc: list[float] = []

    for gene, ctrl, pred in zip(genes, ctrl_expr, pred_expr, strict=True):
        delta_g = md_upper.get(gene.strip().upper(), 0.0)
        baseline = max(0.0, float(ctrl) + delta_g)
        pred_f = float(pred)
        ctrl_f = float(ctrl)
        pred_lfc.append(pred_f - ctrl_f)
        mean_lfc.append(baseline - ctrl_f)
        residual_lfc.append(pred_f - baseline)

    l2_pred = math.sqrt(sum(v * v for v in pred_lfc))
    l2_mean = math.sqrt(sum(v * v for v in mean_lfc))
    l2_residual = math.sqrt(sum(v * v for v in residual_lfc))

    nonzero_pairs = [
        (p, m) for p, m in zip(pred_lfc, mean_lfc, strict=True) if p != 0.0 and m != 0.0
    ]
    sign_agreement_pct = (
        100.0 * sum(1 for p, m in nonzero_pairs if (p > 0) == (m > 0)) / len(nonzero_pairs)
        if nonzero_pairs
        else 0.0
    )

    pearson = _pearson(pred_lfc, mean_lfc)
    cosine = _cosine(pred_lfc, mean_lfc)

    return {
        "gene_count": len(genes),
        "pearson_r_vs_mean_delta": round(pearson, 6) if pearson is not None else None,
        "cosine_vs_mean_delta": round(cosine, 6) if cosine is not None else None,
        "l2_norm_pred_lfc": round(l2_pred, 6),
        "l2_norm_mean_delta": round(l2_mean, 6),
        "l2_ratio_vs_mean_delta": round(l2_pred / l2_mean, 6) if l2_mean > 0.0 else None,
        "sign_agreement_pct": round(sign_agreement_pct, 2),
        "residual_l2_norm": round(l2_residual, 6),
        "nonzero_residual_genes": sum(1 for r in residual_lfc if abs(r) > 1e-6),
    }
