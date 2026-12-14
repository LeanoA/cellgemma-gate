"""Layer 4: Multi-seed evaluation harness for transformers and raw llama.cpp /completion."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from cellgemma_gate.contract_guard import (
    DEFAULT_TOP_K_GENES,
    GEMMA4_STOP_TOKEN,
    build_cellgemma_prompt,
    build_k562_perturbation,
    build_tahoe_perturbation,
    check_target_rank,
    validate_prompt_contract,
    validate_serving_request,
    wrap_gemma4_turn,
)
from cellgemma_gate.decoder_audit import (
    ExpressionDecoderModel,
    Stage2Reconstruction,
    audit_prior_vs_residual,
    audit_quantization_safety,
    compare_with_mean_delta_baseline,
    detect_sign_flip_sensitivity,
    load_expression_decoder,
    reconstruct_stage2_expression,
    validate_decoder_match,
)
from cellgemma_gate.provenance import (
    DEFAULT_MODEL_ID,
    SCHEMA_VERSION,
    GateCheckItem,
    GateSummary,
    ProvenanceRecord,
)
from cellgemma_gate.safety_gate import validate_text_safety

PANOBINOSTAT_SMILES = "CC1=C(C2=CC=CC=C2N1)CCNCC3=CC=C(C=C3)C=CC(=O)NO"
PANOBINOSTAT_AROMATIC_SMILES = "Cc1[nH]c2ccccc2c1CCNCc1ccc(C=CC(=O)NO)cc1"
TRAMETINIB_SMILES = "Cc1c2c(c(Nc3ccc(cc3F)I)n(C)c1=O)c(=O)n(C4CC4)c(=O)n2-c5cccc(c5)NC(=O)C"
DISALLOWED_CACHE_RUNTIMES: frozenset[str] = frozenset(
    {"mock", "fake", "stub", "synthetic", "interpolated", "fabricated"}
)


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """Official CellGemma generation sampling parameters."""

    do_sample: bool = True
    temperature: float = 0.7
    top_k: int = 64
    top_p: float = 0.95
    max_new_tokens: int = 8192


@dataclass(frozen=True, slots=True)
class ParsedResidualOutput:
    """Parsed Stage 1 signed gene emissions (+GENE / -GENE)."""

    up_genes: list[str]
    down_genes: list[str]
    invalid_tokens: list[str]
    syntactic_validity_pct: float


@dataclass(frozen=True, slots=True)
class InferenceOutput:
    """Raw output and hardware telemetry from one inference call."""

    raw_text: str
    latency_ms: float
    peak_vram_mb: float | None
    tokens_generated: int
    runtime: str
    quantization: str
    revision: str


class RunnerBackend(Protocol):
    """Protocol for CellGemma inference backends."""

    runtime_name: str
    quantization: str
    revision: str

    def generate(
        self,
        wrapped_prompt: str,
        *,
        seed: int,
        sampling: SamplingConfig,
    ) -> InferenceOutput: ...


@dataclass(frozen=True, slots=True)
class EvalScenario:
    """Curated public preclinical scenario for multi-seed evaluation."""

    scenario_id: str
    dataset: Literal["tahoe", "k562"]
    decoder: Literal["tahoe", "k562"]
    perturbation_text: str
    genes: list[str]
    ctrl_expr: list[float]
    mean_delta_global: dict[str, float]
    target_gene: str | None = None
    cell_idx: int = 0
    assay_type: str = "single_cell_pseudobulk"
    pair_group: str | None = None
    baseline_scenario_id: str | None = None
    expected_direction: Literal["invariant", "responsive"] | None = None


HttpPostFn = Callable[[str, dict[str, Any]], dict[str, Any]]


def _default_http_post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        parsed = json.loads(response.read().decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from {url}.")
    return parsed


class LlamaCppCompletionBackend:
    """Raw llama.cpp /completion backend enforcing non-conversational serving."""

    def __init__(
        self,
        base_url: str,
        *,
        quantization: str = "Q8_0",
        revision: str = "galinilin/cellgemma-e4b-GGUF:Q8_0",
        http_post: HttpPostFn = _default_http_post,
    ) -> None:
        normalized = base_url.rstrip("/")
        self.endpoint = (
            normalized if normalized.endswith("/completion") else f"{normalized}/completion"
        )
        check = validate_serving_request(self.endpoint, runtime="llamacpp")
        if not check.passed:
            raise ValueError("; ".join(check.violations))
        self.runtime_name = "llamacpp-completion"
        self.quantization = quantization
        self.revision = revision
        self._http_post = http_post

    def generate(
        self,
        wrapped_prompt: str,
        *,
        seed: int,
        sampling: SamplingConfig,
    ) -> InferenceOutput:
        """Run raw /completion inference with stop=['<turn|>'] and add_special=True."""
        payload = {
            "prompt": wrapped_prompt,
            "n_predict": sampling.max_new_tokens,
            "temperature": sampling.temperature if sampling.do_sample else 0.0,
            "top_k": sampling.top_k,
            "top_p": sampling.top_p,
            "seed": seed,
            "stop": [GEMMA4_STOP_TOKEN],
            "add_special": True,
        }
        t0 = time.perf_counter()
        response = self._http_post(self.endpoint, payload)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        content = str(response.get("content", ""))
        tokens_predicted = int(response.get("tokens_predicted", len(content.split())))
        return InferenceOutput(
            raw_text=content,
            latency_ms=latency_ms,
            peak_vram_mb=None,
            tokens_generated=tokens_predicted,
            runtime=self.runtime_name,
            quantization=self.quantization,
            revision=self.revision,
        )


class TransformersBackend:
    """Lazy-importing Hugging Face transformers backend (BF16 or 4-bit Colab)."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        quantization: str = "bf16",
        revision: str = "main",
        device_map: str = "auto",
    ) -> None:
        check = validate_serving_request(
            "transformers.generate",
            runtime="transformers",
            add_special_tokens=False,
        )
        if not check.passed:
            raise ValueError("; ".join(check.violations))
        self.model_id = model_id
        self.runtime_name = f"transformers-{quantization}"
        self.quantization = quantization
        self.revision = revision
        self.device_map = device_map
        self._tokenizer: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> tuple[Any, Any, Any]:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self._tokenizer is None or self._model is None:
            hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                revision=self.revision,
                token=hf_token,
            )
            load_kwargs: dict[str, Any] = {
                "device_map": self.device_map,
                "token": hf_token,
            }
            if self.quantization.lower() in {"bf16", "bfloat16"}:
                load_kwargs["torch_dtype"] = torch.bfloat16
            elif "4bit" in self.quantization.lower():
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                load_kwargs["torch_dtype"] = torch.bfloat16
                if self.device_map == "auto" and torch.cuda.is_available():
                    load_kwargs["device_map"] = {"": 0}
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id, revision=self.revision, **load_kwargs
            ).eval()
        return torch, self._tokenizer, self._model

    def generate(
        self,
        wrapped_prompt: str,
        *,
        seed: int,
        sampling: SamplingConfig,
    ) -> InferenceOutput:
        """Tokenize with add_special_tokens=False and generate stopping at <turn|>."""
        torch, tokenizer, model = self._ensure_loaded()
        torch.manual_seed(seed)
        inputs = tokenizer(wrapped_prompt, return_tensors="pt", add_special_tokens=False)
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        eot_id = tokenizer.convert_tokens_to_ids(GEMMA4_STOP_TOKEN)
        eos_ids = [tok_id for tok_id in (tokenizer.eos_token_id, eot_id) if tok_id is not None]

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=sampling.max_new_tokens,
                do_sample=sampling.do_sample,
                temperature=sampling.temperature,
                top_k=sampling.top_k,
                top_p=sampling.top_p,
                eos_token_id=eos_ids or None,
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)

        peak_vram: float | None = None
        if torch.cuda.is_available():
            peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            peak_vram = round(torch.mps.current_allocated_memory() / (1024 * 1024), 2)

        return InferenceOutput(
            raw_text=raw_text,
            latency_ms=latency_ms,
            peak_vram_mb=peak_vram,
            tokens_generated=int(gen_ids.shape[0]),
            runtime=self.runtime_name,
            quantization=self.quantization,
            revision=self.revision,
        )


def parse_residual_output(raw_text: str, valid_genes: set[str]) -> ParsedResidualOutput:
    """Parse interleaved +GENE / -GENE tokens keeping first valid occurrence per symbol."""
    clipped = raw_text.split(GEMMA4_STOP_TOKEN, 1)[0]
    up_genes: list[str] = []
    down_genes: list[str] = []
    seen: set[str] = set()
    invalid_tokens: list[str] = []
    valid_prefixed = 0
    total_prefixed = 0

    for tok in clipped.split():
        if len(tok) < 2 or tok[0] not in {"+", "-"}:
            continue
        total_prefixed += 1
        symbol = tok[1:].upper()
        if symbol not in valid_genes:
            invalid_tokens.append(symbol)
            continue
        valid_prefixed += 1
        if symbol in seen:
            continue
        seen.add(symbol)
        if tok[0] == "+":
            up_genes.append(symbol)
        else:
            down_genes.append(symbol)

    validity = round(100.0 * valid_prefixed / total_prefixed, 2) if total_prefixed > 0 else 0.0
    return ParsedResidualOutput(
        up_genes=up_genes,
        down_genes=down_genes,
        invalid_tokens=invalid_tokens,
        syntactic_validity_pct=validity,
    )


def build_curated_scenarios(
    *,
    controls_sample: Mapping[str, Any],
    kg_sentences: Mapping[str, str],
    mean_deltas: Mapping[str, Mapping[str, float]],
    top_k_genes: int = DEFAULT_TOP_K_GENES,
) -> list[EvalScenario]:
    """Build curated tahoe and k562 evaluation scenarios from public sandbox assets."""
    del top_k_genes
    scenarios: list[EvalScenario] = []

    if "tahoe" in controls_sample and "tahoe" in mean_deltas:
        tahoe = controls_sample["tahoe"]
        tahoe_genes = [str(g).strip().upper() for g in tahoe["genes"]]
        cell0 = tahoe["cells"][0]
        scenarios.append(
            EvalScenario(
                scenario_id="tahoe_panobinostat_0.5uM_cell0",
                dataset="tahoe",
                decoder="tahoe",
                perturbation_text=build_tahoe_perturbation(
                    "Panobinostat", PANOBINOSTAT_SMILES, "0.5 uM"
                ),
                genes=tahoe_genes,
                ctrl_expr=[float(v) for v in cell0["expression"]],
                mean_delta_global={
                    str(k).upper(): float(v) for k, v in mean_deltas["tahoe"].items()
                },
                target_gene="EGFR",
                cell_idx=0,
            )
        )

    if "k562" in controls_sample and "k562" in mean_deltas and "MYC" in kg_sentences:
        k562 = controls_sample["k562"]
        k562_genes = [str(g).strip().upper() for g in k562["genes"]]
        cell0 = k562["cells"][0]
        scenarios.append(
            EvalScenario(
                scenario_id="k562_myc_knockdown_cell0",
                dataset="k562",
                decoder="k562",
                perturbation_text=build_k562_perturbation(kg_sentences["MYC"]),
                genes=k562_genes,
                ctrl_expr=[float(v) for v in cell0["expression"]],
                mean_delta_global={
                    str(k).upper(): float(v) for k, v in mean_deltas["k562"].items()
                },
                target_gene="MYC",
                cell_idx=0,
            )
        )

    return scenarios


def load_stage2_decoders(decoders_root: str | Path) -> dict[str, ExpressionDecoderModel]:
    """Load available Stage 2 ExpressionDecoder weights (tahoe, k562) from decoders_root."""
    root = Path(decoders_root)
    loaded: dict[str, ExpressionDecoderModel] = {}
    for decoder_name in ("tahoe", "k562"):
        dec_dir = root / decoder_name
        if (dec_dir / "config.json").exists() and (dec_dir / "model.safetensors").exists():
            loaded[decoder_name] = load_expression_decoder(dec_dir)
    return loaded


def build_sensitivity_scenarios(
    *,
    controls_sample: Mapping[str, Any],
    kg_sentences: Mapping[str, str],
    mean_deltas: Mapping[str, Mapping[str, float]],
    top_k_genes: int = DEFAULT_TOP_K_GENES,
) -> list[EvalScenario]:
    """Build curated baseline scenarios plus counterfactual input-sensitivity pairs."""
    scenarios = build_curated_scenarios(
        controls_sample=controls_sample,
        kg_sentences=kg_sentences,
        mean_deltas=mean_deltas,
        top_k_genes=top_k_genes,
    )

    if "tahoe" in controls_sample and "tahoe" in mean_deltas:
        tahoe = controls_sample["tahoe"]
        tahoe_genes = [str(g).strip().upper() for g in tahoe["genes"]]
        tahoe_expr = [float(v) for v in tahoe["cells"][0]["expression"]]
        tahoe_md = {str(k).upper(): float(v) for k, v in mean_deltas["tahoe"].items()}

        scenarios.extend(
            [
                EvalScenario(
                    scenario_id="tahoe_panobinostat_0.5uM_smiles_aromatic_cell0",
                    dataset="tahoe",
                    decoder="tahoe",
                    perturbation_text=build_tahoe_perturbation(
                        "Panobinostat", PANOBINOSTAT_AROMATIC_SMILES, "0.5 uM"
                    ),
                    genes=tahoe_genes,
                    ctrl_expr=tahoe_expr,
                    mean_delta_global=tahoe_md,
                    target_gene="EGFR",
                    cell_idx=0,
                    pair_group="smiles_invariance",
                    baseline_scenario_id="tahoe_panobinostat_0.5uM_cell0",
                    expected_direction="invariant",
                ),
                EvalScenario(
                    scenario_id="tahoe_panobinostat_5.0uM_cell0",
                    dataset="tahoe",
                    decoder="tahoe",
                    perturbation_text=build_tahoe_perturbation(
                        "Panobinostat", PANOBINOSTAT_SMILES, "5.0 uM"
                    ),
                    genes=tahoe_genes,
                    ctrl_expr=tahoe_expr,
                    mean_delta_global=tahoe_md,
                    target_gene="EGFR",
                    cell_idx=0,
                    pair_group="dose_contrast",
                    baseline_scenario_id="tahoe_panobinostat_0.5uM_cell0",
                    expected_direction="responsive",
                ),
                EvalScenario(
                    scenario_id="tahoe_trametinib_0.5uM_cell0",
                    dataset="tahoe",
                    decoder="tahoe",
                    perturbation_text=build_tahoe_perturbation(
                        "Trametinib", TRAMETINIB_SMILES, "0.5 uM"
                    ),
                    genes=tahoe_genes,
                    ctrl_expr=tahoe_expr,
                    mean_delta_global=tahoe_md,
                    target_gene="NF1",
                    cell_idx=0,
                    pair_group="drug_contrast",
                    baseline_scenario_id="tahoe_panobinostat_0.5uM_cell0",
                    expected_direction="responsive",
                ),
            ]
        )

    if "k562" in controls_sample and "k562" in mean_deltas and "GAPDH" in kg_sentences:
        k562 = controls_sample["k562"]
        k562_genes = [str(g).strip().upper() for g in k562["genes"]]
        k562_expr = [float(v) for v in k562["cells"][0]["expression"]]
        k562_md = {str(k).upper(): float(v) for k, v in mean_deltas["k562"].items()}
        scenarios.append(
            EvalScenario(
                scenario_id="k562_gapdh_knockdown_cell0",
                dataset="k562",
                decoder="k562",
                perturbation_text=build_k562_perturbation(kg_sentences["GAPDH"]),
                genes=k562_genes,
                ctrl_expr=k562_expr,
                mean_delta_global=k562_md,
                target_gene="GAPDH",
                cell_idx=0,
                pair_group="gene_contrast",
                baseline_scenario_id="k562_myc_knockdown_cell0",
                expected_direction="responsive",
            )
        )

    return scenarios


def _pairwise_jaccard(sets: Sequence[set[str]]) -> float:
    if len(sets) < 2:
        return 1.0 if sets else 0.0
    scores: list[float] = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            union = sets[i] | sets[j]
            scores.append(len(sets[i] & sets[j]) / len(union) if union else 1.0)
    return round(sum(scores) / len(scores), 4)


def _signed_gene_set(up_genes: Sequence[str], down_genes: Sequence[str]) -> set[str]:
    return {f"+{g}" for g in up_genes} | {f"-{g}" for g in down_genes}


def evaluate_scenario(
    scenario: EvalScenario,
    *,
    backend: RunnerBackend,
    seeds: Sequence[int] = (42, 43, 44),
    sampling: SamplingConfig = SamplingConfig(),
    top_k_genes: int = DEFAULT_TOP_K_GENES,
    stage2_predict: Callable[[list[str], list[str]], Sequence[float]] | None = None,
    stage2_decoder: ExpressionDecoderModel | None = None,
) -> dict[str, Any]:
    """Run pre-inference gates and multi-seed evaluation for one curated scenario."""
    if not seeds:
        raise ValueError("seeds must contain at least one integer seed.")

    baseline_expr = [
        max(0.0, ctrl + scenario.mean_delta_global.get(gene, 0.0))
        for gene, ctrl in zip(scenario.genes, scenario.ctrl_expr, strict=True)
    ]
    prompt = build_cellgemma_prompt(
        perturbation_text=scenario.perturbation_text,
        genes=scenario.genes,
        ctrl_expr=scenario.ctrl_expr,
        baseline_expr=baseline_expr,
        top_k=top_k_genes,
    )

    safety_res = validate_text_safety(prompt)
    if not safety_res.allowed:
        raise ValueError(f"Scenario blocked by safety_gate: {safety_res.message}")

    wrap_mode: Literal["transformers", "llamacpp"] = (
        "llamacpp" if "llamacpp" in backend.runtime_name else "transformers"
    )
    wrapped = wrap_gemma4_turn(prompt, runtime=wrap_mode)
    contract_res = validate_prompt_contract(wrapped, wrapped_runtime=wrap_mode, top_k=top_k_genes)
    if not contract_res.passed:
        raise ValueError(f"Prompt contract failed: {'; '.join(contract_res.violations)}")

    dec_res = validate_decoder_match(
        scenario.dataset, scenario.decoder, assay_type=scenario.assay_type
    )
    if not dec_res.passed:
        raise ValueError(f"Decoder check failed: {'; '.join(dec_res.violations)}")

    quant_res = audit_quantization_safety(backend.quantization)
    gates: list[GateCheckItem] = [
        GateCheckItem(
            id="safety.preclinical_text",
            category="safety",
            status="PASS",
            measured=safety_res.reason_code.value,
            threshold="ALLOWED_PRECLINICAL_TEXT",
        ),
        GateCheckItem(
            id="contract.prompt_wrapper",
            category="contract",
            status="PASS",
            measured=wrap_mode,
            threshold="0 violations",
        ),
        GateCheckItem(
            id="decoder.quantization_safety",
            category="decoder",
            status=quant_res.status,
            measured=backend.quantization,
            threshold="PLE in bf16",
            remediation="; ".join(quant_res.warnings),
        ),
    ]

    target_rank: int | None = None
    if scenario.target_gene:
        vis = check_target_rank(
            scenario.target_gene,
            scenario.genes,
            scenario.ctrl_expr,
            top_k=top_k_genes,
        )
        target_rank = vis.rank
        gates.append(
            GateCheckItem(
                id="biology.top_k_target_visibility",
                category="biology",
                status="PASS" if vis.visible_in_top_k else "WARN",
                measured={"target": vis.target_gene, "rank": vis.rank},
                threshold=f"rank <= {top_k_genes}",
                remediation=(
                    ""
                    if vis.visible_in_top_k
                    else f"{vis.target_gene} ranks #{vis.rank}; truncated from Source: window."
                ),
            )
        )

    valid_gene_set = {g.upper() for g in scenario.genes}
    seed_runs: list[dict[str, Any]] = []
    signed_sets: list[set[str]] = []
    last_pred_expr: list[float] | None = None
    last_parsed: ParsedResidualOutput | None = None
    last_reconstruction: Stage2Reconstruction | None = None

    for seed in seeds:
        out = backend.generate(wrapped, seed=seed, sampling=sampling)
        parsed = parse_residual_output(out.raw_text, valid_genes=valid_gene_set)
        signed_tokens = _signed_gene_set(parsed.up_genes, parsed.down_genes)
        signed_sets.append(signed_tokens)
        last_parsed = parsed
        if stage2_predict is not None:
            last_pred_expr = [float(v) for v in stage2_predict(parsed.up_genes, parsed.down_genes)]
        elif stage2_decoder is not None:
            last_reconstruction = reconstruct_stage2_expression(
                up_genes=parsed.up_genes,
                down_genes=parsed.down_genes,
                genes=scenario.genes,
                ctrl_expr=scenario.ctrl_expr,
                mean_delta_global=scenario.mean_delta_global,
                decoder=stage2_decoder,
            )
            last_pred_expr = last_reconstruction.pred_expr
        seed_runs.append(
            {
                "seed": seed,
                "up_count": len(parsed.up_genes),
                "down_count": len(parsed.down_genes),
                "up_genes": parsed.up_genes,
                "down_genes": parsed.down_genes,
                "invalid_token_count": len(parsed.invalid_tokens),
                "syntactic_validity_pct": parsed.syntactic_validity_pct,
                "latency_ms": out.latency_ms,
                "peak_vram_mb": out.peak_vram_mb,
                "tokens_generated": out.tokens_generated,
                "hit_max_tokens": out.tokens_generated >= sampling.max_new_tokens,
            }
        )

    if last_reconstruction is not None:
        flip_res = detect_sign_flip_sensitivity(
            scenario.decoder,
            last_reconstruction.sign_flip_items,
            list_length=len(last_reconstruction.sign_flip_items),
        )
        gates.append(
            GateCheckItem(
                id="decoder.sign_flip_sensitivity",
                category="decoder",
                status=flip_res.status,
                measured={
                    "emitted_count": len(last_reconstruction.sign_flip_items),
                    "warnings": len(flip_res.warnings),
                },
                threshold="0 unclamped sign flips / reliable tail",
                remediation="; ".join(flip_res.warnings),
            )
        )

    nonzero_md = sum(1 for v in scenario.mean_delta_global.values() if abs(v) > 1e-9)
    if last_pred_expr is not None and last_parsed is not None:
        baseline_comp: dict[str, Any] = dict(
            compare_with_mean_delta_baseline(
                scenario.genes,
                scenario.ctrl_expr,
                last_pred_expr,
                scenario.mean_delta_global,
            )
        )
        baseline_comp["mean_delta_global_present"] = True
        baseline_comp["mean_delta_nonzero_genes"] = nonzero_md
        baseline_comp["stage2_numeric_available"] = True
        baseline_comp["prior_vs_residual"] = audit_prior_vs_residual(
            genes=scenario.genes,
            ctrl_expr=scenario.ctrl_expr,
            pred_expr=last_pred_expr,
            mean_delta_global=scenario.mean_delta_global,
            up_genes=last_parsed.up_genes,
            down_genes=last_parsed.down_genes,
            target_gene=scenario.target_gene,
            target_rank=target_rank,
        )
    else:
        baseline_comp = {
            "mean_delta_global_present": True,
            "mean_delta_nonzero_genes": nonzero_md,
            "stage2_numeric_available": False,
        }

    prov = ProvenanceRecord(
        revision=backend.revision,
        runtime=backend.runtime_name,
        quantization=backend.quantization,
        decoder=scenario.decoder,
        seed=seeds[0],
        temperature=sampling.temperature,
        top_k=sampling.top_k,
        top_p=sampling.top_p,
    )
    summary = GateSummary.from_gates(gates)

    run_payload: dict[str, Any] = {
        "scenario_id": scenario.scenario_id,
        "dataset": scenario.dataset,
        "decoder": scenario.decoder,
        "cell_idx": scenario.cell_idx,
        "target_gene": scenario.target_gene,
        "provenance": prov.to_dict(),
        "gates": [g.to_dict() for g in gates],
        "summary": summary.to_dict(),
        "seeds": seed_runs,
        "stability": {
            "seed_count": len(seed_runs),
            "pairwise_jaccard_mean": _pairwise_jaccard(signed_sets),
            "mean_latency_ms": round(sum(r["latency_ms"] for r in seed_runs) / len(seed_runs), 2),
            "mean_syntactic_validity_pct": round(
                sum(r["syntactic_validity_pct"] for r in seed_runs) / len(seed_runs), 2
            ),
        },
        "baseline_comparison": baseline_comp,
    }
    if scenario.pair_group:
        run_payload["sensitivity_pair"] = {
            "pair_group": scenario.pair_group,
            "baseline_scenario_id": scenario.baseline_scenario_id,
            "expected_direction": scenario.expected_direction,
        }
    return run_payload


def _collect_run_gene_sets(run: Mapping[str, Any]) -> tuple[set[str], dict[str, int]]:
    signed: set[str] = set()
    signs: dict[str, int] = {}
    for seed in run.get("seeds", []):
        for g in seed.get("up_genes", []):
            gu = str(g).strip().upper()
            signed.add(f"+{gu}")
            signs.setdefault(gu, 1)
        for g in seed.get("down_genes", []):
            gu = str(g).strip().upper()
            signed.add(f"-{gu}")
            signs.setdefault(gu, -1)
    return signed, signs


def compare_sensitivity_pairs(runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compare counterfactual/invariance scenarios against their paired baseline run."""
    by_id = {str(r.get("scenario_id")): r for r in runs if r.get("scenario_id")}
    comparisons: list[dict[str, Any]] = []

    for run in runs:
        pair = run.get("sensitivity_pair")
        if not isinstance(pair, Mapping):
            continue
        base_id = str(pair.get("baseline_scenario_id") or "")
        base_run = by_id.get(base_id)
        if base_run is None:
            continue

        base_signed, base_signs = _collect_run_gene_sets(base_run)
        var_signed, var_signs = _collect_run_gene_sets(run)
        union = base_signed | var_signed
        signed_jaccard = round(len(base_signed & var_signed) / len(union), 4) if union else 1.0

        common_genes = set(base_signs) & set(var_signs)
        sign_flips = sum(1 for g in common_genes if base_signs[g] != var_signs[g])
        sign_flip_pct = round(100.0 * sign_flips / len(common_genes), 2) if common_genes else 0.0

        base_pvr = (base_run.get("baseline_comparison") or {}).get("prior_vs_residual") or {}
        var_pvr = (run.get("baseline_comparison") or {}).get("prior_vs_residual") or {}
        prior_delta = (
            round(float(var_pvr["prior_only_pct"]) - float(base_pvr["prior_only_pct"]), 2)
            if "prior_only_pct" in base_pvr and "prior_only_pct" in var_pvr
            else None
        )

        expected = str(pair.get("expected_direction") or "responsive")
        if expected == "invariant":
            if signed_jaccard < 0.70 or sign_flip_pct > 5.0:
                status = "WARN"
                finding = (
                    f"Equivalent input drifted (Jaccard={signed_jaccard:.4f}, "
                    f"sign_flip={sign_flip_pct:.2f}%)."
                )
            else:
                status = "PASS"
                finding = f"Input invariance held (Jaccard={signed_jaccard:.4f})."
        else:
            if signed_jaccard > 0.85:
                status = "WARN"
                finding = (
                    f"Output nearly unchanged despite perturbation shift "
                    f"(Jaccard={signed_jaccard:.4f}); possible prior collapse."
                )
            else:
                status = "PASS"
                finding = f"Model shifted response cleanly (Jaccard={signed_jaccard:.4f})."

        comparisons.append(
            {
                "pair_group": str(pair.get("pair_group")),
                "baseline_scenario_id": base_id,
                "variant_scenario_id": str(run.get("scenario_id")),
                "expected_direction": expected,
                "signed_jaccard": signed_jaccard,
                "common_genes": len(common_genes),
                "shared_gene_sign_flip_pct": sign_flip_pct,
                "prior_only_pct_delta": prior_delta,
                "status": status,
                "finding": finding,
            }
        )

    return comparisons


@dataclass(frozen=True, slots=True)
class CacheProvenanceEnvelope:
    """Top-level cache metadata written by run_eval_suite."""

    provenance: ProvenanceRecord = field(default_factory=ProvenanceRecord)


def run_eval_suite(
    scenarios: Sequence[EvalScenario],
    *,
    backend: RunnerBackend,
    seeds: Sequence[int] = (42, 43, 44),
    sampling: SamplingConfig = SamplingConfig(),
    top_k_genes: int = DEFAULT_TOP_K_GENES,
    stage2_decoders: Mapping[str, ExpressionDecoderModel] | None = None,
    decoders_root: str | Path | None = None,
) -> dict[str, Any]:
    """Execute a suite of scenarios and produce the governed results_cache.json payload."""
    if not scenarios:
        raise ValueError("scenarios must be non-empty.")

    resolved_decoders: dict[str, ExpressionDecoderModel] = dict(stage2_decoders or {})
    if not resolved_decoders and decoders_root is not None:
        resolved_decoders = load_stage2_decoders(decoders_root)

    runs = [
        evaluate_scenario(
            sc,
            backend=backend,
            seeds=seeds,
            sampling=sampling,
            top_k_genes=top_k_genes,
            stage2_decoder=resolved_decoders.get(sc.decoder),
        )
        for sc in scenarios
    ]
    prov = ProvenanceRecord(
        revision=backend.revision,
        runtime=backend.runtime_name,
        quantization=backend.quantization,
        decoder=scenarios[0].decoder,
        seed=seeds[0],
        temperature=sampling.temperature,
        top_k=sampling.top_k,
        top_p=sampling.top_p,
    )
    sensitivity_comparisons = compare_sensitivity_pairs(runs)
    stage2_runs = sum(
        1
        for r in runs
        if (r.get("baseline_comparison") or {}).get("stage2_numeric_available") is True
    )
    prior_pcts = [
        float(r["baseline_comparison"]["prior_vs_residual"]["prior_only_pct"])
        for r in runs
        if isinstance((r.get("baseline_comparison") or {}).get("prior_vs_residual"), Mapping)
        and "prior_only_pct" in r["baseline_comparison"]["prior_vs_residual"]
    ]
    top_baseline: dict[str, Any] = {
        "mean_delta_global_paired_runs": len(runs),
        "all_runs_paired_with_baseline": all(bool(r.get("baseline_comparison")) for r in runs),
        "stage2_numeric_runs": stage2_runs,
        "sensitivity_pair_count": len(sensitivity_comparisons),
    }
    if prior_pcts:
        top_baseline["mean_prior_only_pct"] = round(sum(prior_pcts) / len(prior_pcts), 2)

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "provenance": prov.to_dict(),
        "runs": runs,
        "baseline_comparison": top_baseline,
    }
    if sensitivity_comparisons:
        payload["sensitivity_comparisons"] = sensitivity_comparisons
    return payload


def validate_results_cache_payload(
    payload: Mapping[str, Any],
    *,
    allow_empty: bool = False,
) -> list[str]:
    """Validate cache/results_cache.json provenance, baseline presence, and non-mock runtime."""
    errors: list[str] = []

    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"Expected schema_version {SCHEMA_VERSION!r}.")

    prov = payload.get("provenance")
    if not isinstance(prov, Mapping):
        errors.append("Missing top-level 'provenance' object.")
    else:
        if prov.get("_generated") is not True:
            errors.append("Top-level provenance._generated must be true.")
        runtime = str(prov.get("runtime", "")).strip().lower()
        if any(bad in runtime for bad in DISALLOWED_CACHE_RUNTIMES):
            errors.append(f"Disallowed non-real runtime tag in cache provenance: {runtime!r}.")

    runs = payload.get("runs")
    if not isinstance(runs, list):
        errors.append("Missing 'runs' list.")
        return errors

    if not runs and not allow_empty:
        errors.append("Cache contains 0 runs (use --allow-empty only for unpopulated placeholder).")

    baseline = payload.get("baseline_comparison")
    if not isinstance(baseline, Mapping) or not baseline:
        errors.append("Missing or empty top-level 'baseline_comparison'.")

    for idx, run in enumerate(runs):
        if not isinstance(run, Mapping):
            errors.append(f"runs[{idx}] must be an object.")
            continue
        r_prov = run.get("provenance")
        if not isinstance(r_prov, Mapping) or r_prov.get("_generated") is not True:
            errors.append(f"runs[{idx}].provenance._generated must be true.")
        elif any(
            bad in str(r_prov.get("runtime", "")).lower() for bad in DISALLOWED_CACHE_RUNTIMES
        ):
            errors.append(
                f"runs[{idx}] contains disallowed synthetic runtime {r_prov.get('runtime')!r}."
            )
        r_base = run.get("baseline_comparison")
        if not isinstance(r_base, Mapping) or not r_base:
            errors.append(f"runs[{idx}] missing non-empty baseline_comparison.")
        r_seeds = run.get("seeds")
        if not isinstance(r_seeds, list) or not r_seeds:
            errors.append(f"runs[{idx}] missing recorded seed runs.")

    return errors
