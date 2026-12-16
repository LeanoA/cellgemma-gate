# Case Study: Auditing Specialized Open Models Before They Break Your Agent

**Audience:** CTOs, AI Platform Leads, and EvalOps Engineers
**Pattern:** Contract Firewall + Flight Recorder + Baseline Residual Audit
**Reference Workload:** `google/cellgemma-e4b` on Colab T4 (`transformers-bnb-4bit`) | **Live Explorer:** [leanoa.github.io/cellgemma-gate](https://leanoa.github.io/cellgemma-gate/)

---

## The Core Problem

When teams plug a specialized, non-conversational open model into generic LLM tooling, failures rarely raise a clean `400` or `500` error. Instead, the model returns syntactically valid output while quietly degrading:

- `/v1/chat/completions` wraps prompts in chat templates the model never trained on.
- Standard GGUF conversion splits domain-specific tokens into BPE subwords (`NORMAL` instead of `USER_DEFINED`).
- Fixed prompt windows drop key inputs before inference starts.
- Downstream predictions look rich on the surface while mostly repeating a static average.
- Raw 8k-token outputs flood the calling agent's context window.

`cellgemma-gate` solves this by putting a **CPU-first contract firewall and flight recorder** between the coding agent and the model runtime. You do not need to care about cell biology to reuse the architecture—CellGemma is simply a concrete, unforgiving testbed.

---

## How the Reliability Pattern Transfers

```mermaid
flowchart LR
    Silent["Silent Runtime Drift<br/>Chat wrappers, BPE split, truncation"] --> Firewall["Contract Firewall<br/>safety_gate.py + contract_guard.py"]
    Firewall -->|"Blocks bad inputs early"| Audit["Residual vs. Prior Audit<br/>decoder_audit.py"]
    Audit -->|"Separates static baseline A from delta B"| Recorder["Flight Recorder<br/>results_cache.json (_generated=true)"]
    Recorder -->|"GateReport JSON (under 4 KB)"| Agent["Agent Context Protected<br/>No raw 8k dumps"]

    classDef warn fill:#FFB6C1,stroke:#B22222,stroke-width:2px,color:#1A1A1A
    classDef gate fill:#FFE4B5,stroke:#B86B00,stroke-width:2px,color:#1A1A1A
    classDef ok fill:#90EE90,stroke:#2E7D2E,stroke-width:2px,color:#0B3B0B
    classDef info fill:#87CEEB,stroke:#2B5B84,stroke-width:2px,color:#0B2545

    class Silent warn
    class Firewall,Audit gate
    class Recorder info
    class Agent ok
```

---

## Four Silent Failures Caught on Real Hardware (Colab T4)

All numbers below are recorded in [`cache/results_cache.json`](cache/results_cache.json) across 6 baseline and counterfactual scenarios (`transformers-bnb-4bit`, `temperature=0.7`, seeds `42`/`43`) and audited offline with the pure-Python Stage 2 `ExpressionDecoder`.

| Failure Mode | What We Measured in `cellgemma-e4b` | Why Generic Eval Misses It | How `cellgemma-gate` Catches It |
| :--- | :--- | :--- | :--- |
| **1. Static Prior Masking** | **`91.07%–96.60%`** (mean `93.15%`) of output dimensions stay locked to the static baseline `mean_delta_global.json` (`B = 0.0`). | Overall output looks plausible and syntactically `99.87%` valid. | `decoder_audit.py` decomposes `Pred = Prior A + Residual B` and flags `PRIOR_ONLY_ABSTAIN`. |
| **2. Silent Window Truncation** | Target `EGFR` sits at rank **`#2,062`** (`#1,835` tie order), outside the Top-1,000 prompt window, so it silently abstains (`B = 0.0`) in both `0.5 uM` runs. | Model still runs for `~700 s` and returns 1,600+ symbols without error. | `check-target` inspects rank before GPU spend and emits `WARN` when out of window. |
| **3. Equivalent-Input Fragility** | Rewriting the same molecule from Kekulé to Aromatic SMILES drops signed Jaccard to **`0.3463`**—more drift than stochastic seed noise (`0.6183` / `0.5388`). | Single-seed benchmarks never test semantically identical rewrites. | Counterfactual pair suite flags `smiles_invariance` (`WARN`) next to dose and drug contrasts. |
| **4. Tail Sign Flip & Tokenization Drift** | **`299–534` genes** (`~29%–49%`) flip sign past Stage 2 tail cutoffs (`rank 167` in `tahoe`, `rank 62` in `k562`); `tahoe` saturates the `4096` token cap (`~700 s`, `11.1–11.4 GB` VRAM) while `k562` stops naturally. | Output parser sees valid `+`/`-` symbols and never checks downstream MLP inversion or `NORMAL` vs. `USER_DEFINED` GGUF types. | `audit-tokenizer` enforces `USER_DEFINED` parity; `audit-decoder` warns near sign-flip thresholds. |

---

## Mapping This Pattern to Enterprise AI Systems

| `cellgemma-gate` Layer | What It Guards Here | Where It Applies in Production AI |
| :--- | :--- | :--- |
| **Layer 1: `safety_gate.py`** | Blocks `.vcf`/`.bam`/`.fastq`, PHI, clinical dosing prompts, and path traversal | PII redaction, tenant sandbox boundaries, and regulated-domain kill switches before LLM calls |
| **Layer 2: `contract_guard.py`** | Verbatim preamble, raw `/completion`, `USER_DEFINED` tokens, Top-1,000 visibility | Strict tool/SQL schemas, custom vocab parity in quantized SLMs, context-window drop checks |
| **Layer 3: `decoder_audit.py`** | Separates static dataset prior `A` from model residual `B`; flags tail flips | Measuring whether a fine-tuned model actually beats a cheap heuristic or historical baseline |
| **Layer 4: `eval_harness.py`** | `_generated=true` provenance, multi-seed stability, counterfactual input pairs | CI regression gates for prompt paraphrases, schema rewrites, and quantization drift (`BF16` vs `4-bit`) |
| **Layer 5: CLI + Marimo WASM** | `<4 KB` JSON `GateReport` to agent + `$0/mo` static explorer on GitHub Pages | Keeping orchestrator context clean while giving stakeholders a zero-infra audit artifact |

---

## Verify Offline in 60 Seconds (Zero GPU Required)

```bash
uv sync --dev
uv run pytest -q
uv run python scripts/fetch_public_assets.py

# Run the 5-scenario decoupled Router -> Context Firewall demo (<2s, zero GPU)
uv run python examples/router_firewall_demo.py

# Catch out-of-window target truncation before spending GPU time
uv run cellgemma-gate check-target --target EGFR --input sandbox_data/controls_sample.json --dataset tahoe --cell-idx 0 --json

# Audit Stage 2 decoder contract and validate cached T4 runs
uv run cellgemma-gate audit-decoder --dataset tahoe --decoder tahoe --json
uv run cellgemma-gate validate-cache cache/results_cache.json --json
```

For full module details, see [`ARCHITECTURE.md`](ARCHITECTURE.md). For agent integration, see [`.agents/skills/cellgemma-gate/SKILL.md`](.agents/skills/cellgemma-gate/SKILL.md).
