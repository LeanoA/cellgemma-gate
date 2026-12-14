"""Layer 3: Stage 2 ExpressionDecoder integrity and baseline comparison."""

from __future__ import annotations

import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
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


DEFAULT_TASK_ONE_HOT: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True, slots=True)
class _BatchNorm1dParams:
    weight: list[float]
    bias: list[float]
    running_mean: list[float]
    running_var: list[float]
    eps: float = 1e-5

    def apply(self, vec: Sequence[float]) -> list[float]:
        out: list[float] = []
        for val, w, b, mean, var in zip(
            vec, self.weight, self.bias, self.running_mean, self.running_var, strict=True
        ):
            inv_std = 1.0 / math.sqrt(var + self.eps)
            out.append(((val - mean) * inv_std) * w + b)
        return out


@dataclass(frozen=True, slots=True)
class _LinearParams:
    weight: list[list[float]]  # shape [out_dim, in_dim]
    bias: list[float]

    def apply(self, vec: Sequence[float], *, relu: bool) -> list[float]:
        out: list[float] = []
        for row, b in zip(self.weight, self.bias, strict=True):
            acc = b + sum(w * x for w, x in zip(row, vec, strict=True))
            if relu and acc < 0.0:
                acc = 0.0
            out.append(acc)
        return out


@dataclass(frozen=True, slots=True)
class Stage2Reconstruction:
    """Result of pure-Python Stage 2 ExpressionDecoder reconstruction."""

    pred_expr: list[float]
    baseline_expr: list[float]
    residual_raw: list[float]
    sign_flip_items: list[dict[str, Any]]


def _read_safetensors_f32(path: Path) -> dict[str, tuple[list[int], list[float]]]:
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid safetensors file {path}: smaller than 8-byte header length.")
    header_len = struct.unpack("<Q", raw[:8])[0]
    if 8 + header_len > len(raw):
        raise ValueError(f"Invalid safetensors header length in {path}.")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    body = raw[8 + header_len :]

    tensors: dict[str, tuple[list[int], list[float]]] = {}
    for name, info in header.items():
        if name == "__metadata__" or not isinstance(info, Mapping):
            continue
        if info.get("dtype") != "F32":
            continue
        start, end = info["data_offsets"]
        count = (end - start) // 4
        vals = list(struct.unpack(f"<{count}f", body[start:end]))
        tensors[name] = ([int(d) for d in info["shape"]], vals)
    return tensors


class ExpressionDecoderModel:
    """Pure-Python inference wrapper matching CellGemma Stage 2 ExpressionDecoder."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dims: Sequence[int],
        bn: _BatchNorm1dParams,
        linears: Sequence[_LinearParams],
        max_exp_arg: float = 88.0,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims)
        self._bn = bn
        self._linears = list(linears)
        self.max_exp_arg = max_exp_arg

    def predict_delta(self, features: Sequence[float], baseline_val: float) -> float:
        """Predict one gene's raw expression delta given 12-dim features and baseline."""
        if len(features) != self.input_dim:
            raise ValueError(f"Expected {self.input_dim} decoder features, got {len(features)}.")
        vec = self._bn.apply([*features, float(baseline_val)])
        for idx, layer in enumerate(self._linears):
            vec = layer.apply(vec, relu=(idx < len(self._linears) - 1))
        x = vec[0]
        eps = 1e-6
        if x > 0.0:
            return x + eps
        ctrl_safe = float(baseline_val) - (eps if x >= 0.0 else -eps)
        exp_term = min(x / ctrl_safe, self.max_exp_arg)
        neg_delta = ctrl_safe * (math.exp(exp_term) - 1.0)
        return neg_delta + eps


def load_expression_decoder(decoder_dir: str | Path) -> ExpressionDecoderModel:
    """Load CellGemma Stage 2 ExpressionDecoder from config.json + model.safetensors."""
    root = Path(decoder_dir)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    input_dim = int(cfg["input_dim"])
    hidden_dims = [int(h) for h in cfg["hidden_dims"]]
    tensors = _read_safetensors_f32(root / "model.safetensors")

    bn_prefix = "mlp.0" if "mlp.0.weight" in tensors else "bn0"
    bn = _BatchNorm1dParams(
        weight=tensors[f"{bn_prefix}.weight"][1],
        bias=tensors[f"{bn_prefix}.bias"][1],
        running_mean=tensors[f"{bn_prefix}.running_mean"][1],
        running_var=tensors[f"{bn_prefix}.running_var"][1],
    )

    linears: list[_LinearParams] = []
    # mlp.0 is BatchNorm1d, then [Linear, ReLU] pairs at odd indices 1, 3, ..., plus final Linear.
    for layer_pos in range(len(hidden_dims) + 1):
        tensor_idx = 1 + 2 * layer_pos
        w_key = f"mlp.{tensor_idx}.weight"
        b_key = f"mlp.{tensor_idx}.bias"
        if w_key not in tensors or b_key not in tensors:
            raise ValueError(f"Missing expected Stage 2 decoder weights {w_key!r} in {root}.")
        shape, flat_w = tensors[w_key]
        out_dim, in_dim = shape
        rows = [flat_w[r * in_dim : (r + 1) * in_dim] for r in range(out_dim)]
        linears.append(_LinearParams(weight=rows, bias=tensors[b_key][1]))

    return ExpressionDecoderModel(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        bn=bn,
        linears=linears,
    )


def reconstruct_stage2_expression(
    *,
    up_genes: Sequence[str],
    down_genes: Sequence[str],
    genes: Sequence[str],
    ctrl_expr: Sequence[float],
    mean_delta_global: Mapping[str, float],
    decoder: ExpressionDecoderModel,
    task_one_hot: Sequence[float] = DEFAULT_TASK_ONE_HOT,
) -> Stage2Reconstruction:
    """Reconstruct full transcriptome expression from Stage 1 +/- genes and Stage 2 MLP."""
    if len(genes) != len(ctrl_expr):
        raise ValueError("genes and ctrl_expr must have equal length.")

    md_upper = {str(k).strip().upper(): float(v) for k, v in mean_delta_global.items()}
    gene_to_idx: dict[str, int] = {}
    baseline_expr: list[float] = []
    for idx, (gene, ctrl) in enumerate(zip(genes, ctrl_expr, strict=True)):
        g_up = str(gene).strip().upper()
        gene_to_idx[g_up] = idx
        baseline_expr.append(max(0.0, float(ctrl) + md_upper.get(g_up, 0.0)))

    residual_raw = [0.0] * len(genes)
    sign_flip_items: list[dict[str, Any]] = []
    up_clean = [str(g).strip().upper() for g in up_genes if str(g).strip().upper() in gene_to_idx]
    down_clean = [
        str(g).strip().upper() for g in down_genes if str(g).strip().upper() in gene_to_idx
    ]
    n_up = float(len(up_clean))
    n_down = float(len(down_clean))
    task_tail = [float(v) for v in task_one_hot]

    for is_up, sign_int, g_list in ((1.0, 1, up_clean), (0.0, -1, down_clean)):
        for rank, gene in enumerate(g_list):
            idx = gene_to_idx[gene]
            feats = [is_up, float(rank), n_up, n_down, *task_tail]
            delta = decoder.predict_delta(feats, baseline_expr[idx])
            residual_raw[idx] = delta
            sign_flip_items.append({"gene": gene, "sign": sign_int, "rank": rank, "delta": delta})

    pred_expr = [
        max(0.0, base + res) for base, res in zip(baseline_expr, residual_raw, strict=True)
    ]
    return Stage2Reconstruction(
        pred_expr=pred_expr,
        baseline_expr=baseline_expr,
        residual_raw=residual_raw,
        sign_flip_items=sign_flip_items,
    )


def audit_prior_vs_residual(
    *,
    genes: Sequence[str],
    ctrl_expr: Sequence[float],
    pred_expr: Sequence[float],
    mean_delta_global: Mapping[str, float],
    up_genes: Sequence[str],
    down_genes: Sequence[str],
    target_gene: str | None = None,
    target_rank: int | None = None,
) -> dict[str, Any]:
    """Quantify static mean_delta_global prior abstention vs. Stage 1-driven residual signal."""
    if not (len(genes) == len(ctrl_expr) == len(pred_expr)):
        raise ValueError("genes, ctrl_expr, and pred_expr must have equal length.")
    if not genes:
        raise ValueError("genes must be non-empty.")

    md_upper = {str(k).strip().upper(): float(v) for k, v in mean_delta_global.items()}
    named_set = {str(g).strip().upper() for g in up_genes} | {
        str(g).strip().upper() for g in down_genes
    }

    baseline_lfc: list[float] = []
    residual_b: list[float] = []
    gene_index: dict[str, int] = {}

    for idx, (gene, ctrl, pred) in enumerate(zip(genes, ctrl_expr, pred_expr, strict=True)):
        g_up = str(gene).strip().upper()
        gene_index[g_up] = idx
        ctrl_f = float(ctrl)
        pred_f = float(pred)
        base_f = max(0.0, ctrl_f + md_upper.get(g_up, 0.0))
        baseline_lfc.append(base_f - ctrl_f)
        residual_b.append(pred_f - base_f)

    total_genes = len(genes)
    prior_only_count = sum(1 for b in residual_b if abs(b) <= 1e-6)
    residual_active = total_genes - prior_only_count
    l2_base = math.sqrt(sum(v * v for v in baseline_lfc))
    l2_res = math.sqrt(sum(v * v for v in residual_b))

    target_audit: dict[str, Any] | None = None
    if target_gene:
        tgt = target_gene.strip().upper()
        t_idx = gene_index.get(tgt)
        named_in_stage1 = tgt in named_set
        specific_b = residual_b[t_idx] if t_idx is not None else 0.0
        pred_lfc = (
            (float(pred_expr[t_idx]) - float(ctrl_expr[t_idx])) if t_idx is not None else None
        )
        verdict = (
            "RESIDUAL_ACTIVE" if named_in_stage1 or abs(specific_b) > 1e-6 else "PRIOR_ONLY_ABSTAIN"
        )
        target_audit = {
            "target_gene": tgt,
            "named_in_stage1": named_in_stage1,
            "prior_mean_delta": round(md_upper.get(tgt, 0.0), 6),
            "predicted_lfc": round(pred_lfc, 6) if pred_lfc is not None else None,
            "specific_residual_b": round(specific_b, 6),
            "verdict": verdict,
            "source_window_rank": target_rank,
        }

    return {
        "gene_count": total_genes,
        "named_gene_count": len(named_set),
        "prior_only_gene_count": prior_only_count,
        "prior_only_pct": round(100.0 * prior_only_count / total_genes, 2),
        "residual_active_gene_count": residual_active,
        "baseline_l2_norm": round(l2_base, 6),
        "residual_l2_norm": round(l2_res, 6),
        "residual_to_baseline_l2_ratio": round(l2_res / l2_base, 6) if l2_base > 0.0 else None,
        "target_gene_audit": target_audit,
    }
