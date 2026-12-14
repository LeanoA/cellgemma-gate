"""Layer 2: Offline CellGemma prompt, serving, tokenizer parity, and Top-1000 contract guard."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

CELLGEMMA_PREAMBLE: str = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

DEFAULT_TOP_K_GENES: int = 1000
GEMMA4_STOP_TOKEN: str = "<turn|>"
GGUF_TOKEN_TYPE_USER_DEFINED: int = 4

_HF_TURN_PREFIX = "<bos><|turn>user\n"
_CPP_TURN_PREFIX = "<|turn>user\n"
_TURN_SUFFIX = "<turn|>\n<|turn>model\n"

_BODY_PATTERN = re.compile(
    r"^(?P<perturbation>.+?)\n\n"
    r"Source: (?P<source>[^\n]+)\n\n"
    r"Mean Global prediction: (?P<mean>[^\n]+)\n"
    r"Target: \Z",
    re.DOTALL,
)


@dataclass(frozen=True, slots=True)
class ContractCheckResult:
    """Outcome of a prompt or serving contract validation."""

    passed: bool
    violations: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TokenParityResult:
    """Outcome of a BPE vs USER_DEFINED tokenization parity audit."""

    passed: bool
    checked_count: int
    mismatched_count: int
    fragmented_symbols: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TargetVisibilityResult:
    """Visibility check for a therapeutic or biological target within Top-K input genes."""

    target_gene: str
    expressed: bool
    rank: int | None
    total_expressed: int
    top_k: int
    visible_in_top_k: bool


def rank_top_genes(
    genes: Sequence[str],
    expression: Sequence[float],
    top_k: int = DEFAULT_TOP_K_GENES,
) -> list[str]:
    """Return up to top_k uppercase gene symbols with expression > 0, sorted descending."""
    if len(genes) != len(expression):
        raise ValueError(
            f"genes length ({len(genes)}) must match expression length ({len(expression)})."
        )
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")

    positive = [
        (gene.strip().upper(), float(val))
        for gene, val in zip(genes, expression, strict=True)
        if math.isfinite(float(val)) and float(val) > 0.0
    ]
    positive.sort(key=lambda item: -item[1])
    return [gene for gene, _ in positive[:top_k]]


def build_tahoe_perturbation(drug_name: str, smiles: str, concentration: str) -> str:
    """Build the immutable small-molecule perturbation block for tahoe runs."""
    name = drug_name.strip()
    smiles_clean = smiles.strip()
    conc = concentration.strip()
    if not name or not smiles_clean or not conc:
        raise ValueError("drug_name, smiles, and concentration must all be non-empty.")
    return f"Drug name: {name}\nDrug SMILES: {smiles_clean}\nConcentration: {conc}"


def build_k562_perturbation(kg_sentence: str) -> str:
    """Build the CRISPRi perturbation block from a kg_sentences.json entry."""
    sentence = kg_sentence.strip()
    if not sentence:
        raise ValueError("kg_sentence must be non-empty.")
    return f"Gene knockdown: {sentence}"


def build_cellgemma_prompt(
    perturbation_text: str,
    genes: Sequence[str],
    ctrl_expr: Sequence[float],
    baseline_expr: Sequence[float],
    top_k: int = DEFAULT_TOP_K_GENES,
) -> str:
    """Assemble the exact 5-part CellGemma residual prediction prompt."""
    pert_clean = perturbation_text.strip()
    if not pert_clean:
        raise ValueError("perturbation_text must be non-empty.")

    src_genes = rank_top_genes(genes, ctrl_expr, top_k=top_k)
    mean_genes = rank_top_genes(genes, baseline_expr, top_k=top_k)
    if not src_genes:
        raise ValueError("Source expression must contain at least one gene with expression > 0.")
    if not mean_genes:
        raise ValueError(
            "Mean Global prediction must contain at least one gene with expression > 0."
        )

    return (
        f"{CELLGEMMA_PREAMBLE}\n\n"
        f"{pert_clean}\n\n"
        f"Source: {' '.join(src_genes)}\n\n"
        f"Mean Global prediction: {' '.join(mean_genes)}\n"
        "Target: "
    )


def wrap_gemma4_turn(
    prompt: str,
    runtime: Literal["transformers", "llamacpp"] = "transformers",
) -> str:
    """Wrap a CellGemma prompt in the official Gemma 4 single-turn template."""
    if runtime == "transformers":
        return f"{_HF_TURN_PREFIX}{prompt}{_TURN_SUFFIX}"
    if runtime == "llamacpp":
        # llama.cpp /completion with add_special=true prepends <bos> automatically.
        return f"{_CPP_TURN_PREFIX}{prompt}{_TURN_SUFFIX}"
    raise ValueError(f"Unsupported runtime for turn wrapping: {runtime!r}")


def _unwrap_turn_if_present(
    text: str,
    wrapped_runtime: Literal["transformers", "llamacpp"] | None,
) -> tuple[str, list[str]]:
    """Strip and validate the Gemma 4 turn wrapper when present or required."""
    violations: list[str] = []
    if wrapped_runtime == "transformers":
        if not text.startswith(_HF_TURN_PREFIX) or not text.endswith(_TURN_SUFFIX):
            violations.append(
                "Transformers prompt must be wrapped as "
                "'<bos><|turn>user\\n{prompt}<turn|>\\n<|turn>model\\n'."
            )
            return text, violations
        return text[len(_HF_TURN_PREFIX) : -len(_TURN_SUFFIX)], violations

    if wrapped_runtime == "llamacpp":
        if text.startswith("<bos>"):
            violations.append(
                "llama.cpp /completion prompt must omit literal '<bos>' when add_special=true."
            )
        if not text.startswith(_CPP_TURN_PREFIX) or not text.endswith(_TURN_SUFFIX):
            violations.append(
                "llama.cpp prompt must be wrapped as "
                "'<|turn>user\\n{prompt}<turn|>\\n<|turn>model\\n'."
            )
            return text, violations
        return text[len(_CPP_TURN_PREFIX) : -len(_TURN_SUFFIX)], violations

    if text.startswith(_HF_TURN_PREFIX) and text.endswith(_TURN_SUFFIX):
        return text[len(_HF_TURN_PREFIX) : -len(_TURN_SUFFIX)], violations
    if text.startswith(_CPP_TURN_PREFIX) and text.endswith(_TURN_SUFFIX):
        return text[len(_CPP_TURN_PREFIX) : -len(_TURN_SUFFIX)], violations
    if "<|turn>" in text or "<turn|>" in text:
        violations.append("Malformed Gemma 4 turn wrapper.")
    return text, violations


def _is_valid_perturbation_block(block: str) -> bool:
    """Verify the perturbation metadata matches tahoe or k562 contract fields."""
    if block.startswith("Gene knockdown: "):
        return bool(block.removeprefix("Gene knockdown: ").strip())
    lines = block.splitlines()
    return (
        len(lines) == 3
        and lines[0].startswith("Drug name: ")
        and bool(lines[0].removeprefix("Drug name: ").strip())
        and lines[1].startswith("Drug SMILES: ")
        and bool(lines[1].removeprefix("Drug SMILES: ").strip())
        and lines[2].startswith("Concentration: ")
        and bool(lines[2].removeprefix("Concentration: ").strip())
    )


def validate_prompt_contract(
    raw_or_wrapped_prompt: str,
    *,
    wrapped_runtime: Literal["transformers", "llamacpp"] | None = None,
    top_k: int = DEFAULT_TOP_K_GENES,
) -> ContractCheckResult:
    """Validate Gemma 4 turn markers, verbatim preamble, section order, and delimiters."""
    violations: list[str] = []

    if "<|think|>" in raw_or_wrapped_prompt:
        violations.append("Forbidden '<|think|>' marker detected.")
    if "<|turn>system" in raw_or_wrapped_prompt:
        violations.append("Forbidden system prompt turn detected.")

    body, wrapper_violations = _unwrap_turn_if_present(raw_or_wrapped_prompt, wrapped_runtime)
    violations.extend(wrapper_violations)

    if "<|turn>" in body or "<turn|>" in body:
        violations.append("Forbidden embedded Gemma 4 turn marker detected inside prompt body.")

    expected_prefix = f"{CELLGEMMA_PREAMBLE}\n\n"
    if not body.startswith(expected_prefix):
        violations.append("Prompt does not start with the verbatim official CellGemma preamble.")
        return ContractCheckResult(passed=False, violations=violations)

    rest = body[len(expected_prefix) :]
    match = _BODY_PATTERN.match(rest)
    if match is None:
        violations.append(
            "Prompt must follow exact order and delimiters: "
            "'{preamble}\\n\\n{perturbation}\\n\\nSource: ...\\n\\n"
            "Mean Global prediction: ...\\nTarget: '."
        )
        return ContractCheckResult(passed=False, violations=violations)

    perturbation = match.group("perturbation")
    if not _is_valid_perturbation_block(perturbation):
        violations.append(
            "Perturbation block must contain tahoe (Drug name/SMILES/Concentration) "
            "or k562 (Gene knockdown)."
        )

    source_genes = match.group("source").split()
    mean_genes = match.group("mean").split()
    if not (1 <= len(source_genes) <= top_k):
        violations.append(f"Source gene count ({len(source_genes)}) exceeds 1..{top_k}.")
    if not (1 <= len(mean_genes) <= top_k):
        violations.append(
            f"Mean Global prediction gene count ({len(mean_genes)}) exceeds 1..{top_k}."
        )

    return ContractCheckResult(passed=not violations, violations=violations)


def validate_serving_request(
    endpoint: str,
    *,
    runtime: Literal["transformers", "llamacpp"],
    add_special_tokens: bool | None = None,
    system_prompt: str | None = None,
    thinking: bool = False,
) -> ContractCheckResult:
    """Enforce non-conversational serving rules (no /v1/chat, no system prompt, no thinking)."""
    violations: list[str] = []
    endpoint_norm = endpoint.strip().lower()

    if "/chat/completions" in endpoint_norm or "/v1/chat" in endpoint_norm:
        violations.append(
            f"Forbidden conversational endpoint {endpoint!r}; "
            "CellGemma requires raw '/completion' or direct transformers."
        )

    if system_prompt is not None and system_prompt.strip():
        violations.append("System prompts are forbidden for CellGemma.")

    if thinking:
        violations.append("Thinking mode (<|think|>) is forbidden for CellGemma.")

    if runtime == "llamacpp":
        if not endpoint_norm.endswith("/completion"):
            violations.append(f"llama.cpp serving must target '/completion', got {endpoint!r}.")
    elif runtime == "transformers":
        if add_special_tokens is not False:
            violations.append(
                "transformers tokenization must set add_special_tokens=False "
                "when using wrapped turns."
            )
    else:
        violations.append(f"Unsupported runtime {runtime!r}.")

    return ContractCheckResult(passed=not violations, violations=violations)


def check_added_tokens_user_defined(
    added_tokens: Sequence[Mapping[str, Any]],
    gguf_token_types: Mapping[int, int | str],
    *,
    sample_limit: int = 10,
) -> TokenParityResult:
    """Verify non-special added gene tokens are marked USER_DEFINED (4) rather than NORMAL (1)."""
    non_special = [tok for tok in added_tokens if not tok.get("special", False)]
    if not non_special:
        return TokenParityResult(
            passed=False,
            checked_count=0,
            mismatched_count=0,
            violations=["No non-special added tokens were provided to verify."],
        )

    bad_symbols: list[str] = []
    mismatched_count = 0

    for tok in non_special:
        tok_id = int(tok["id"])
        tok_type = gguf_token_types.get(tok_id)
        is_user_defined = tok_type == GGUF_TOKEN_TYPE_USER_DEFINED or (
            isinstance(tok_type, str) and tok_type.upper() == "USER_DEFINED"
        )
        if not is_user_defined:
            mismatched_count += 1
            if len(bad_symbols) < sample_limit:
                bad_symbols.append(str(tok.get("content", tok_id)))

    violations: list[str] = []
    if mismatched_count:
        violations.append(
            f"{mismatched_count} non-special added tokens are not typed as USER_DEFINED (4); "
            "stock GGUF conversion will fragment gene symbols via BPE."
        )

    return TokenParityResult(
        passed=mismatched_count == 0,
        checked_count=len(non_special),
        mismatched_count=mismatched_count,
        fragmented_symbols=bad_symbols,
        violations=violations,
    )


def audit_tokenizer_parity(
    gene_symbols: Sequence[str],
    hf_tokenize: Callable[[str], Sequence[int]],
    runtime_tokenize: Callable[[str], Sequence[int]],
    *,
    sample_limit: int = 10,
) -> TokenParityResult:
    """Compare HF AutoTokenizer gene token IDs against a local runtime tokenizer."""
    if not gene_symbols:
        return TokenParityResult(
            passed=False,
            checked_count=0,
            mismatched_count=0,
            violations=["No gene symbols were provided for tokenizer parity verification."],
        )

    fragmented: list[str] = []
    mismatched_count = 0

    for symbol in gene_symbols:
        hf_ids = list(hf_tokenize(symbol))
        rt_ids = list(runtime_tokenize(symbol))
        if rt_ids != hf_ids or len(rt_ids) > len(hf_ids):
            mismatched_count += 1
            if len(fragmented) < sample_limit:
                fragmented.append(symbol)

    violations: list[str] = []
    if mismatched_count:
        violations.append(
            f"{mismatched_count} gene symbols failed HF vs runtime tokenization parity "
            f"(examples: {', '.join(fragmented)})."
        )

    return TokenParityResult(
        passed=mismatched_count == 0,
        checked_count=len(gene_symbols),
        mismatched_count=mismatched_count,
        fragmented_symbols=fragmented,
        violations=violations,
    )


def check_target_rank(
    target_gene: str,
    genes: Sequence[str],
    expression: Sequence[float],
    *,
    top_k: int = DEFAULT_TOP_K_GENES,
) -> TargetVisibilityResult:
    """Check whether target_gene falls inside the Top-K expressed genes included in Source:."""
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")
    normalized_target = target_gene.strip().upper()
    ranked = rank_top_genes(genes, expression, top_k=max(1, len(genes)))
    total_expressed = len(ranked)

    try:
        rank = ranked.index(normalized_target) + 1
    except ValueError:
        return TargetVisibilityResult(
            target_gene=normalized_target,
            expressed=False,
            rank=None,
            total_expressed=total_expressed,
            top_k=top_k,
            visible_in_top_k=False,
        )

    return TargetVisibilityResult(
        target_gene=normalized_target,
        expressed=True,
        rank=rank,
        total_expressed=total_expressed,
        top_k=top_k,
        visible_in_top_k=rank <= top_k,
    )
