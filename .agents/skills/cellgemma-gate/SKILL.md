---
name: cellgemma-gate
description: "Trigger: cellgemma, cellgemma-e4b, ExpressionDecoder, GGUF gene parity, Top-1000 gene check. Verify CellGemma contracts and preclinical safety via compact CLI gates."
license: Apache-2.0
metadata:
  author: "LeanoA"
  version: "1.0"
---

## Activation Contract

Use this skill whenever an agent prepares, validates, or audits inputs, prompts, tokenizers, or Stage 2 `ExpressionDecoder` outputs for `google/cellgemma-e4b`.

## Hard Rules

- **Strictly preclinical / research only (FDA Jan 2026 CDS boundary):** Never process PHI, patient identifiers, clinical/diagnostic/dosing requests, or `.vcf`/`.fastq`/`.fq`/`.bam`/`.cram`/`.gvcf`/`.sam`/`.bcf` files. All inputs must reside inside `sandbox_data/`.
- **Context firewall:** Never read raw multi-thousand-gene dumps or 8,192-token prompts directly into agent context; delegate inspection to `uv run cellgemma-gate <subcommand> --json` and consume only the compact `GateReport` JSON (`<4 KB`).
- **Non-conversational contract:** CellGemma requires the verbatim preamble, exact 5-section order, Gemma 4 `<turn|>` turn markers, `add_special_tokens=False` (`transformers`) or raw `/completion` (`llama.cpp`), and zero system prompts or `<|think|>`.
- **Stage 2 & quantization guards:** Restrict v1.0 decoders to `tahoe` and `k562`, block truncated prefixes missing total up/down counts, and never quantize Gemma 4 `per_layer_*` (PLE) or `embed*` tensors.

## Decision Gates

| Check Needed | CLI Subcommand |
| :--- | :--- |
| Validate sandbox path, PHI/clinical safety, and prompt wrapper | `uv run cellgemma-gate check-prompt --input <path> --json` |
| Verify target gene visibility within Top-1,000 `Source:` window | `uv run cellgemma-gate check-target --target <GENE> --input <path> --json` |
| Detect BPE subword fragmentation vs `USER_DEFINED` gene tokens | `uv run cellgemma-gate audit-tokenizer --tokenizer-json <path> --token-types-json <path> --json` |
| Audit `tahoe`/`k562` decoder match, quantization, and baseline margin | `uv run cellgemma-gate audit-decoder --dataset <ds> --decoder <dec> --json` |
| Run full Layer 1–3 gate suite on a preclinical case payload | `uv run cellgemma-gate run-gate --input <path> --json` |

## Execution Steps

1. Ensure all referenced files are public assets inside `sandbox_data/`.
2. Run the matching `uv run cellgemma-gate ... --json` command from `cellgemma-gate/`.
3. Check the process exit code (`0` = `PASS`, `1` = `FAIL`, `2` = bad input/arguments) and inspect `gates[].remediation` on any `FAIL` or `WARN`.
4. Do not bypass a failed `safety_gate`, `contract_guard`, or `decoder_audit` gate.

## Output Contract

Report only verified fields from the emitted `GateReport` JSON (`schema_version`, `provenance._generated`, `summary.overall_status`, failed/warned `gates[].id` and `remediation`, and `baseline_comparison` metrics). Never invent biological claims or unmeasured GPU numbers.

## References

- `ARCHITECTURE.md` — 5-layer system design, immutable prompt/decoder contracts, and regulatory scope.
- `AGENTS.md` — operational rules, prohibitions, and phase exit gates.
