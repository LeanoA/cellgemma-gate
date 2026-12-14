"""Compact context-firewall CLI for cellgemma-gate."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from cellgemma_gate.contract_guard import (
    DEFAULT_TOP_K_GENES,
    check_added_tokens_user_defined,
    check_target_rank,
    validate_prompt_contract,
    validate_serving_request,
)
from cellgemma_gate.decoder_audit import (
    audit_quantization_safety,
    compare_with_mean_delta_baseline,
    detect_sign_flip_sensitivity,
    validate_decoder_match,
    validate_truncated_prefix_guard,
)
from cellgemma_gate.eval_harness import validate_results_cache_payload
from cellgemma_gate.provenance import (
    GateCheckItem,
    GateReport,
    ProvenanceRecord,
    build_gate_report,
    sha256_file,
)
from cellgemma_gate.safety_gate import (
    DISALLOWED_GENOMIC_SUFFIXES,
    validate_input_path,
    validate_text_safety,
)


def _default_sandbox_root() -> Path:
    return Path.cwd() / "sandbox_data"


def _emit_report(report: GateReport, *, as_json: bool) -> int:
    if as_json:
        print(report.to_json(compact=True))
    else:
        s = report.summary
        total = s.passed + s.warned + s.failed
        print(
            f"[{s.overall_status}] {s.passed}/{total} checks passed "
            f"(warned={s.warned}, failed={s.failed}) | decoder={report.provenance.decoder}"
        )
        for gate in report.gates:
            remediation = f" -> {gate.remediation}" if gate.remediation else ""
            print(f"  - {gate.status:<4} {gate.id} ({gate.category}): {gate.measured}{remediation}")
    return 0 if report.summary.overall_status == "PASS" else 1


def _load_sandbox_json(
    path: Path, sandbox_root: Path
) -> tuple[dict[str, Any] | None, GateCheckItem, str | None]:
    path_decision = validate_input_path(path, sandbox_root=sandbox_root)
    if not path_decision.allowed:
        return (
            None,
            GateCheckItem(
                id="safety.sandbox_path",
                category="safety",
                status="FAIL",
                measured=path_decision.reason_code.value,
                threshold="inside sandbox_data without clinical extensions",
                remediation=path_decision.message,
            ),
            None,
        )

    resolved = Path(path_decision.target or path)
    digest = sha256_file(resolved)
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {resolved}.")
    return (
        payload,
        GateCheckItem(
            id="safety.sandbox_path",
            category="safety",
            status="PASS",
            measured=path_decision.reason_code.value,
            threshold="inside sandbox_data",
        ),
        digest,
    )


def _cmd_check_prompt(args: argparse.Namespace) -> int:
    sandbox = Path(args.sandbox_root)
    input_path = Path(args.input)
    path_decision = validate_input_path(input_path, sandbox_root=sandbox)

    gates: list[GateCheckItem] = []
    asset_hashes: dict[str, str] = {}

    if not path_decision.allowed:
        gates.append(
            GateCheckItem(
                id="safety.sandbox_path",
                category="safety",
                status="FAIL",
                measured=path_decision.reason_code.value,
                threshold="inside sandbox_data",
                remediation=path_decision.message,
            )
        )
        report = build_gate_report(
            ProvenanceRecord(runtime=args.runtime or "cpu-offline"),
            gates,
            {"available": False},
        )
        return _emit_report(report, as_json=args.json)

    resolved = Path(path_decision.target or input_path)
    asset_hashes[resolved.name] = sha256_file(resolved)
    gates.append(
        GateCheckItem(
            id="safety.sandbox_path",
            category="safety",
            status="PASS",
            measured=path_decision.reason_code.value,
            threshold="inside sandbox_data",
        )
    )

    raw_text = resolved.read_text(encoding="utf-8")
    if resolved.suffix.lower() == ".json":
        obj = json.loads(raw_text)
        prompt_text = str(obj.get("prompt", ""))
    else:
        prompt_text = raw_text

    text_decision = validate_text_safety(prompt_text)
    gates.append(
        GateCheckItem(
            id="safety.text_phi_clinical",
            category="safety",
            status="PASS" if text_decision.allowed else "FAIL",
            measured=text_decision.reason_code.value,
            threshold="ALLOWED_PRECLINICAL_TEXT",
            remediation="" if text_decision.allowed else text_decision.message,
        )
    )

    runtime_arg: Literal["transformers", "llamacpp"] | None = args.runtime
    contract_res = validate_prompt_contract(prompt_text, wrapped_runtime=runtime_arg)
    gates.append(
        GateCheckItem(
            id="contract.prompt_format",
            category="contract",
            status="PASS" if contract_res.passed else "FAIL",
            measured="valid" if contract_res.passed else len(contract_res.violations),
            threshold="0 violations",
            remediation="; ".join(contract_res.violations),
        )
    )

    report = build_gate_report(
        ProvenanceRecord(
            runtime=runtime_arg or "cpu-offline",
            asset_sha256=asset_hashes,
        ),
        gates,
        {"available": False, "note": "prompt-only check"},
    )
    return _emit_report(report, as_json=args.json)


def _cmd_check_target(args: argparse.Namespace) -> int:
    sandbox = Path(args.sandbox_root)
    payload, path_gate, digest = _load_sandbox_json(Path(args.input), sandbox)
    gates: list[GateCheckItem] = [path_gate]
    asset_hashes = {Path(args.input).name: digest} if digest else {}

    if payload is None:
        report = build_gate_report(ProvenanceRecord(), gates, {"available": False})
        return _emit_report(report, as_json=args.json)

    if "genes" in payload and "expression" in payload:
        genes = payload["genes"]
        expression = payload["expression"]
        dataset_name = str(payload.get("dataset", args.dataset or "tahoe"))
    else:
        dataset_name = args.dataset or "tahoe"
        ds_block = payload.get(dataset_name)
        if not isinstance(ds_block, dict):
            raise ValueError(f"Dataset {dataset_name!r} not found in {args.input}.")
        genes = ds_block["genes"]
        expression = ds_block["cells"][args.cell_idx]["expression"]

    vis = check_target_rank(args.target, genes=genes, expression=expression, top_k=args.top_k)
    gates.append(
        GateCheckItem(
            id="biology.top_k_target_visibility",
            category="biology",
            status="PASS" if vis.visible_in_top_k else "FAIL",
            measured={"target": vis.target_gene, "rank": vis.rank, "expressed": vis.expressed},
            threshold=f"rank <= {vis.top_k}",
            remediation=(
                ""
                if vis.visible_in_top_k
                else (
                    f"Target {vis.target_gene} is outside Top-{vis.top_k} "
                    f"input window (rank={vis.rank})."
                )
            ),
        )
    )

    report = build_gate_report(
        ProvenanceRecord(decoder=dataset_name, asset_sha256=asset_hashes),
        gates,
        {"available": False, "total_expressed": vis.total_expressed},
    )
    return _emit_report(report, as_json=args.json)


def _cmd_audit_tokenizer(args: argparse.Namespace) -> int:
    sandbox = Path(args.sandbox_root)
    tok_payload, tok_gate, tok_digest = _load_sandbox_json(Path(args.tokenizer_json), sandbox)
    gates: list[GateCheckItem] = [tok_gate]
    asset_hashes: dict[str, str] = {}
    if tok_digest:
        asset_hashes[Path(args.tokenizer_json).name] = tok_digest

    types_payload: dict[str, Any] | None = None
    if args.token_types_json:
        types_payload, types_gate, types_digest = _load_sandbox_json(
            Path(args.token_types_json), sandbox
        )
        gates.append(types_gate)
        if types_digest:
            asset_hashes[Path(args.token_types_json).name] = types_digest

    if tok_payload is None or (args.token_types_json and types_payload is None):
        report = build_gate_report(ProvenanceRecord(), gates, {"available": False})
        return _emit_report(report, as_json=args.json)

    added_tokens = tok_payload.get("added_tokens", [])
    raw_types = (
        types_payload if types_payload is not None else tok_payload.get("gguf_token_types", {})
    )
    parsed_types = {int(k): v for k, v in raw_types.items()}
    parity = check_added_tokens_user_defined(added_tokens, parsed_types)

    gates.append(
        GateCheckItem(
            id="tokenizer.user_defined_parity",
            category="tokenizer",
            status="PASS" if parity.passed else "FAIL",
            measured={
                "checked": parity.checked_count,
                "mismatched": parity.mismatched_count,
                "examples": parity.fragmented_symbols,
            },
            threshold="0 mismatched non-special added tokens",
            remediation="; ".join(parity.violations),
        )
    )

    report = build_gate_report(
        ProvenanceRecord(runtime="llamacpp-gguf", asset_sha256=asset_hashes),
        gates,
        {"available": False},
    )
    return _emit_report(report, as_json=args.json)


def _cmd_audit_decoder(args: argparse.Namespace) -> int:
    gates: list[GateCheckItem] = []
    asset_hashes: dict[str, str] = {}
    baseline_metrics: dict[str, Any] = {"available": False}

    match_res = validate_decoder_match(args.dataset, args.decoder, assay_type=args.assay)
    gates.append(
        GateCheckItem(
            id="decoder.dataset_match",
            category="decoder",
            status=match_res.status,
            measured={"dataset": args.dataset, "decoder": args.decoder, "assay": args.assay},
            threshold="matching v1.0 decoder (tahoe or k562) on pseudobulk",
            remediation="; ".join(match_res.violations),
        )
    )

    quant_res = audit_quantization_safety(args.quantization, quantize_ple=args.quantize_ple)
    gates.append(
        GateCheckItem(
            id="decoder.quantization_safety",
            category="decoder",
            status=quant_res.status,
            measured={"quantization": args.quantization, "quantize_ple": args.quantize_ple},
            threshold="PLE in bf16; benchmarked profile preferred",
            remediation="; ".join([*quant_res.violations, *quant_res.warnings]),
        )
    )

    if args.input:
        sandbox = Path(args.sandbox_root)
        payload, path_gate, digest = _load_sandbox_json(Path(args.input), sandbox)
        gates.append(path_gate)
        if digest:
            asset_hashes[Path(args.input).name] = digest
        if payload is not None:
            gates.extend(_run_decoder_payload_checks(args.decoder, payload))
            if all(k in payload for k in ("genes", "ctrl_expr", "pred_expr", "mean_delta_global")):
                baseline_metrics = compare_with_mean_delta_baseline(
                    genes=payload["genes"],
                    ctrl_expr=payload["ctrl_expr"],
                    pred_expr=payload["pred_expr"],
                    mean_delta_global=payload["mean_delta_global"],
                )

    report = build_gate_report(
        ProvenanceRecord(
            decoder=args.decoder,
            quantization=args.quantization,
            asset_sha256=asset_hashes,
        ),
        gates,
        baseline_metrics,
    )
    return _emit_report(report, as_json=args.json)


def _run_decoder_payload_checks(decoder: str, payload: dict[str, Any]) -> list[GateCheckItem]:
    """Run optional prefix-truncation and sign-flip checks from a JSON payload."""
    items: list[GateCheckItem] = []

    if "is_truncated" in payload:
        prefix_res = validate_truncated_prefix_guard(
            emitted_up_count=int(payload.get("emitted_up_count", 0)),
            emitted_down_count=int(payload.get("emitted_down_count", 0)),
            total_up_count=payload.get("total_up_count"),
            total_down_count=payload.get("total_down_count"),
            is_truncated=bool(payload["is_truncated"]),
        )
        items.append(
            GateCheckItem(
                id="decoder.truncated_prefix_guard",
                category="decoder",
                status=prefix_res.status,
                measured={
                    "is_truncated": bool(payload["is_truncated"]),
                    "total_up_count": payload.get("total_up_count"),
                    "total_down_count": payload.get("total_down_count"),
                },
                threshold="full up/down counts preserved when truncated",
                remediation="; ".join(prefix_res.violations),
            )
        )

    if "predicted_deltas" in payload:
        flip_res = detect_sign_flip_sensitivity(
            decoder,
            payload["predicted_deltas"],
            list_length=payload.get("list_length"),
        )
        items.append(
            GateCheckItem(
                id="decoder.sign_flip_sensitivity",
                category="decoder",
                status=flip_res.status,
                measured={"warnings": len(flip_res.warnings)},
                threshold="0 sign inversions or tail-noise warnings",
                remediation="; ".join(flip_res.warnings),
            )
        )

    return items


def _cmd_run_gate(args: argparse.Namespace) -> int:
    sandbox = Path(args.sandbox_root)
    payload, path_gate, digest = _load_sandbox_json(Path(args.input), sandbox)
    gates: list[GateCheckItem] = [path_gate]
    asset_hashes = {Path(args.input).name: digest} if digest else {}

    if payload is None:
        report = build_gate_report(ProvenanceRecord(), gates, {"available": False})
        return _emit_report(report, as_json=args.json)

    prompt = str(payload.get("prompt", ""))
    runtime = str(payload.get("runtime", "transformers"))
    decoder = str(payload.get("decoder", "tahoe"))
    dataset = str(payload.get("dataset", decoder))
    quantization = str(payload.get("quantization", "bf16"))

    text_res = validate_text_safety(prompt)
    gates.append(
        GateCheckItem(
            id="safety.text_phi_clinical",
            category="safety",
            status="PASS" if text_res.allowed else "FAIL",
            measured=text_res.reason_code.value,
            threshold="ALLOWED_PRECLINICAL_TEXT",
            remediation="" if text_res.allowed else text_res.message,
        )
    )

    prompt_res = validate_prompt_contract(prompt)
    gates.append(
        GateCheckItem(
            id="contract.prompt_format",
            category="contract",
            status="PASS" if prompt_res.passed else "FAIL",
            measured="valid" if prompt_res.passed else len(prompt_res.violations),
            threshold="0 violations",
            remediation="; ".join(prompt_res.violations),
        )
    )

    if "endpoint" in payload and runtime in ("transformers", "llamacpp"):
        srv_res = validate_serving_request(
            str(payload["endpoint"]),
            runtime=runtime,  # type: ignore[arg-type]
            add_special_tokens=payload.get("add_special_tokens"),
            system_prompt=payload.get("system_prompt"),
            thinking=bool(payload.get("thinking", False)),
        )
        gates.append(
            GateCheckItem(
                id="contract.serving_endpoint",
                category="contract",
                status="PASS" if srv_res.passed else "FAIL",
                measured=str(payload["endpoint"]),
                threshold="non-conversational serving only",
                remediation="; ".join(srv_res.violations),
            )
        )

    if "target_gene" in payload and "genes" in payload and "ctrl_expr" in payload:
        vis = check_target_rank(
            str(payload["target_gene"]),
            genes=payload["genes"],
            expression=payload["ctrl_expr"],
            top_k=int(payload.get("top_k", DEFAULT_TOP_K_GENES)),
        )
        gates.append(
            GateCheckItem(
                id="biology.top_k_target_visibility",
                category="biology",
                status="PASS" if vis.visible_in_top_k else "FAIL",
                measured={"target": vis.target_gene, "rank": vis.rank},
                threshold=f"rank <= {vis.top_k}",
                remediation=(
                    ""
                    if vis.visible_in_top_k
                    else f"{vis.target_gene} rank #{vis.rank} falls outside Top-{vis.top_k}."
                ),
            )
        )

    match_res = validate_decoder_match(dataset, decoder, assay_type=payload.get("assay_type"))
    gates.append(
        GateCheckItem(
            id="decoder.dataset_match",
            category="decoder",
            status=match_res.status,
            measured={"dataset": dataset, "decoder": decoder},
            threshold="matching v1.0 decoder",
            remediation="; ".join(match_res.violations),
        )
    )

    quant_res = audit_quantization_safety(
        quantization, quantize_ple=bool(payload.get("quantize_ple", False))
    )
    gates.append(
        GateCheckItem(
            id="decoder.quantization_safety",
            category="decoder",
            status=quant_res.status,
            measured=quantization,
            threshold="PLE in bf16",
            remediation="; ".join([*quant_res.violations, *quant_res.warnings]),
        )
    )

    gates.extend(_run_decoder_payload_checks(decoder, payload))

    baseline_metrics: dict[str, Any] = {"available": False}
    if all(k in payload for k in ("genes", "ctrl_expr", "pred_expr", "mean_delta_global")):
        baseline_metrics = compare_with_mean_delta_baseline(
            genes=payload["genes"],
            ctrl_expr=payload["ctrl_expr"],
            pred_expr=payload["pred_expr"],
            mean_delta_global=payload["mean_delta_global"],
        )

    report = build_gate_report(
        ProvenanceRecord(
            runtime=runtime,
            quantization=quantization,
            decoder=decoder,
            seed=int(payload.get("seed", 42)),
            asset_sha256=asset_hashes,
        ),
        gates,
        baseline_metrics,
    )
    return _emit_report(report, as_json=args.json)


def _cmd_validate_cache(args: argparse.Namespace) -> int:
    cache_path = Path(args.cache_path)
    allowed_root = Path(args.allowed_root).resolve()
    resolved = cache_path.resolve()

    gates: list[GateCheckItem] = []
    if not resolved.is_relative_to(allowed_root):
        gates.append(
            GateCheckItem(
                id="safety.cache_containment",
                category="safety",
                status="FAIL",
                measured=str(cache_path),
                threshold=f"inside {allowed_root}",
                remediation="Cache path escapes allowed workspace root.",
            )
        )
        report = build_gate_report(ProvenanceRecord(), gates, {"available": False})
        return _emit_report(report, as_json=args.json)

    lower_suffixes = {s.lower() for s in (*cache_path.suffixes, *resolved.suffixes)}
    if lower_suffixes & DISALLOWED_GENOMIC_SUFFIXES:
        gates.append(
            GateCheckItem(
                id="safety.cache_extension",
                category="safety",
                status="FAIL",
                measured=cache_path.name,
                threshold="JSON results cache only",
                remediation="Clinical genomic extensions are disallowed.",
            )
        )
        report = build_gate_report(ProvenanceRecord(), gates, {"available": False})
        return _emit_report(report, as_json=args.json)

    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {resolved}.")

    errors = validate_results_cache_payload(payload, allow_empty=args.allow_empty)
    prov_raw = payload.get("provenance", {})
    runs = payload.get("runs", [])
    baseline = payload.get("baseline_comparison", {})

    gates.append(
        GateCheckItem(
            id="eval.cache_schema_provenance",
            category="eval",
            status="PASS" if not errors else "FAIL",
            measured={
                "runs": len(runs) if isinstance(runs, list) else 0,
                "_generated": prov_raw.get("_generated") if isinstance(prov_raw, dict) else None,
            },
            threshold="schema 1.0.0, _generated=true, non-mock runtime, baseline present",
            remediation="; ".join(errors),
        )
    )

    report = build_gate_report(
        ProvenanceRecord(
            runtime=str(prov_raw.get("runtime", "cached"))
            if isinstance(prov_raw, dict)
            else "cached",
            quantization=str(prov_raw.get("quantization", "unknown"))
            if isinstance(prov_raw, dict)
            else "unknown",
            decoder=str(prov_raw.get("decoder", "tahoe"))
            if isinstance(prov_raw, dict)
            else "tahoe",
            asset_sha256={resolved.name: sha256_file(resolved)},
        ),
        gates,
        baseline if isinstance(baseline, dict) else {"available": False},
    )
    return _emit_report(report, as_json=args.json)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for cellgemma-gate CLI."""
    parser = argparse.ArgumentParser(
        prog="cellgemma-gate",
        description="Preclinical EvalOps & Contract Guard CLI for google/cellgemma-e4b",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prompt = sub.add_parser("check-prompt", help="Validate sandbox safety and CellGemma prompt")
    p_prompt.add_argument(
        "--input", required=True, help="Path inside sandbox_data/ (.txt or .json)"
    )
    p_prompt.add_argument("--runtime", choices=["transformers", "llamacpp"], default=None)
    p_prompt.add_argument("--sandbox-root", default=str(_default_sandbox_root()))
    p_prompt.add_argument("--json", action="store_true")
    p_prompt.set_defaults(func=_cmd_check_prompt)

    p_target = sub.add_parser("check-target", help="Check Top-1000 target gene visibility")
    p_target.add_argument("--target", required=True, help="Target HGNC gene symbol")
    p_target.add_argument(
        "--input", required=True, help="JSON cell expression file in sandbox_data"
    )
    p_target.add_argument("--dataset", default=None)
    p_target.add_argument("--cell-idx", type=int, default=0)
    p_target.add_argument("--top-k", type=int, default=DEFAULT_TOP_K_GENES)
    p_target.add_argument("--sandbox-root", default=str(_default_sandbox_root()))
    p_target.add_argument("--json", action="store_true")
    p_target.set_defaults(func=_cmd_check_target)

    p_tok = sub.add_parser("audit-tokenizer", help="Audit added gene tokens for USER_DEFINED type")
    p_tok.add_argument("--tokenizer-json", required=True, help="tokenizer.json inside sandbox_data")
    p_tok.add_argument("--token-types-json", default=None, help="Mapping of token ID -> GGUF type")
    p_tok.add_argument("--sandbox-root", default=str(_default_sandbox_root()))
    p_tok.add_argument("--json", action="store_true")
    p_tok.set_defaults(func=_cmd_audit_tokenizer)

    p_dec = sub.add_parser("audit-decoder", help="Audit Stage 2 decoder match and quantization")
    p_dec.add_argument("--dataset", required=True)
    p_dec.add_argument("--decoder", required=True)
    p_dec.add_argument("--assay", default=None)
    p_dec.add_argument("--quantization", default="bf16")
    p_dec.add_argument("--quantize-ple", action="store_true")
    p_dec.add_argument("--input", default=None, help="Optional JSON payload inside sandbox_data")
    p_dec.add_argument("--sandbox-root", default=str(_default_sandbox_root()))
    p_dec.add_argument("--json", action="store_true")
    p_dec.set_defaults(func=_cmd_audit_decoder)

    p_run = sub.add_parser("run-gate", help="Run full Layer 1-3 gate suite on a sandbox JSON case")
    p_run.add_argument("--input", required=True, help="Case JSON payload inside sandbox_data")
    p_run.add_argument("--sandbox-root", default=str(_default_sandbox_root()))
    p_run.add_argument("--json", action="store_true")
    p_run.set_defaults(func=_cmd_run_gate)

    p_cache = sub.add_parser(
        "validate-cache",
        help="Validate results_cache.json schema, provenance (_generated=true), and baseline",
    )
    p_cache.add_argument("cache_path", help="Path to results_cache.json (or test fixture)")
    p_cache.add_argument("--allowed-root", default=str(Path.cwd()))
    p_cache.add_argument("--allow-empty", action="store_true")
    p_cache.add_argument("--json", action="store_true")
    p_cache.set_defaults(func=_cmd_validate_cache)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except (OSError, ValueError, KeyError, IndexError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
