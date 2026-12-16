# Architecture: cellgemma-gate

**Flight Recorder, Contract Firewall & EvalOps Reference Pattern for Specialized Open Models**
Case Study: `google/cellgemma-e4b` (Gemma Ecosystem) | License: Apache 2.0 | Regulatory Boundary: Strictly Preclinical / Research Only

---

## 1. Problem Statement & Transferable EvalOps Pattern

Specialized, non-conversational open models break silently when routed through generic LLM wrappers or AI coding agents:

- **Endpoint & template drift:** Sending prompts to `/v1/chat/completions`, adding system prompts, omitting model-specific turn markers, or injecting reasoning tokens (`<|think|>`) causes silent degradation rather than clean HTTP errors.
- **Tokenizer & quantization parity drift:** Custom vocabulary additions (such as CellGemma's 20,256 added gene symbols) fragment into BPE subwords if GGUF conversion marks them `NORMAL` instead of `USER_DEFINED`, while aggressive quantization drops downstream accuracy or corrupts sensitive embedding layers (`per_layer_*` / `embed*`).
- **Silent input truncation & downstream domain mismatch:** Fixed prompt windows drop low-ranked targets before generation begins, and downstream decoders fail silently when fed mismatched assays or truncated prefixes.
- **Agent context bloat:** Returning raw 8,192-token model dumps into an agent's context window wastes tokens and obscures deterministic pass/fail signals.

**Case Study (`google/cellgemma-e4b`):** `google/cellgemma-e4b` (Gemma 4 E4B architecture, 8B total / 4.5B effective parameters) is a strictly non-conversational model that predicts residual differentially expressed genes (`+GENE` / `-GENE`) relative to a dataset-wide mean-shift baseline. Specific failure modes documented in community audits include:

- **Chat endpoint & template breakage:** Using `/v1/chat`, omitting Gemma 4 turn markers (`<|turn>user\n...<turn|>\n<|turn>model\n`), adding a system prompt, or inserting `<|think|>` degrades predictions or causes unidirectional collapse.
- **GGUF / `llama.cpp` BPE tokenization bug:** CellGemma adds 20,256 human protein-coding gene tokens (~282,240 total vocab). 20,096 of these cannot be reached by standard BPE merges. Stock `convert_hf_to_gguf.py` marks them as normal tokens instead of `USER_DEFINED`, silently fragmenting gene symbols into subwords (e.g., inflating a 4,484-token prompt to 7,272 tokens) and producing invalid outputs.
- **Top-1,000 input truncation:** `Source:` accepts only the top 1,000 positively expressed genes. In the default `tahoe` control cell (`cell_idx=0`), therapeutic target `EGFR` ranks #1,835 (`#2,062` in official `controls_sample.json`) and is silently dropped from the prompt.
- **Stage 2 ExpressionDecoder pitfalls:** Dataset-specific MLP decoders do not transfer across assays/normalizations (e.g., bulk RNA-seq vs. single-cell pseudobulk), break when fed truncated gene lists without preserving total up/down counts, and exhibit sign-flipping sensitivity near list tails.
- **Quantization & stochastic drift:** Default evaluation uses `do_sample=True`, `temperature=0.7`, `top_k=64`, `top_p=0.95`. Compression to `Q4_K_M` reduces disk size by 56.1% (`15.48 GB -> 6.80 GB`) while keeping 100% syntactic DEG validity, yet loses `-10.50` percentage points in measured accuracy. In Apple MLX quantization, quantizing Gemma 4 Per-Layer Embeddings (`per_layer_*`) or `embed*` can produce garbage outputs unless kept in `bf16`.

**Solution:** `cellgemma-gate` packages a reusable **Flight Recorder + Contract Firewall + EvalOps Harness** (CLI + Agent Skill `SKILL.md` + `$0/month` Marimo HTML-WASM Explorer) that sits between general-purpose agents (Pi, OpenCode, Gemini) and specialized open models—starting with `google/cellgemma-e4b` for the Google Gemma community.

---

## 2. Non-Goals & Regulatory Boundary (Hard Constraints)

This project explicitly enforces the CellGemma Model Card and the FDA January 2026 Clinical Decision Support (CDS) Guidance (Section 520(o)(1)(E)):

- **NOT a clinical, diagnostic, or N-of-1 patient tool.** Patient-facing decision support and software analyzing NGS/VCF genomic patterns fall under regulated SaMD regardless of passive "Research Use Only" disclaimers.
- **Zero PHI / Zero Patient Data:** The runtime operates strictly inside a read-only `sandbox_data/` directory populated exclusively with public reference controls (`controls_sample.json`, `kg_sentences.json`) and public decoders from `google/cellgemma-e4b`.
- **No viral/restricted biomedical datasets:** External annotations, if added, must come only from open redistributable sources (HGNC CC0-1.0, NCBI PubChem SMILES, Open Targets). Exclude DrugBank, standalone ChEMBL CC-BY-SA, and MedDRA.
- **Not a game and not a chat wrapper.**

---

## 3. System Architecture (5 Layers)

```mermaid
flowchart TD
    Agent["Conversational Agent (Pi / OpenCode / Gemini)<br/>Loads SKILL.md header, never reads raw 8k dumps"] -->|"uv run cellgemma-gate ... --json"| L1

    subgraph Firewall ["Offline CPU Context Firewall (Stdlib Only)"]
        direction TB
        L1["Layer 1: safety_gate.py<br/>Sandboxed paths, blocks .vcf/.bam/.fastq &amp; PHI"]
        L2["Layer 2: contract_guard.py<br/>5-part prompt, turn tags, GGUF parity &amp; Top-1,000 check"]
        L3["Layer 3: decoder_audit.py<br/>Pure-Python Stage 2 MLP, Prior A vs. Residual B &amp; sign-flip"]
        L1 --> L2 --> L3
    end

    L3 --> L4["Layer 4: eval_harness.py + provenance.py<br/>Colab T4 / GGUF runs, counterfactual pairs &amp; _generated=true cache"]
    L4 -->|"GateReport JSON (under 4 KB)"| Agent
    L4 -.->|"Reads cache/results_cache.json only"| L5["Layer 5: app/dashboard.py<br/>Marimo HTML-WASM on GitHub Pages ($0/mo)"]

    classDef agent fill:#E6E6FA,stroke:#4B0082,stroke-width:2px,color:#1A1A1A
    classDef gate fill:#FFE4B5,stroke:#B86B00,stroke-width:2px,color:#1A1A1A
    classDef engine fill:#87CEEB,stroke:#2B5B84,stroke-width:2px,color:#0B2545
    classDef ui fill:#90EE90,stroke:#2E7D2E,stroke-width:2px,color:#0B3B0B

    class Agent agent
    class L1,L2,L3 gate
    class L4 engine
    class L5 ui
```

---

## 4. Data Contracts & Schemas

### 4.1 Immutable CellGemma Prompt Contract

1. **Preamble:** Verbatim official instruction from `google/cellgemma-e4b` model card:
   `Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions. You are given the dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression.`
2. **Perturbation metadata:**
   - Small molecule (`tahoe`): `Drug name:`, `Drug SMILES:`, `Concentration:` (explicit units, e.g., `0.5 uM`).
   - Genetic perturbation (`k562`): `Gene knockdown:` + exact target entry from `kg_sentences.json`.
3. **`Source:`** Top 1,000 genes with expression > 0, sorted descending (pseudobulked, protein-coding, library-size normalized, `log1p`, uppercase HGNC symbols).
4. **`Mean Global prediction:`** Top 1,000 genes of `max(0, control_expr + mean_delta_global)` using the matching decoder's `mean_delta_global.json`.
5. **`Target:`** Trailing label (`\nTarget: `, single newline after `Mean Global prediction:`, trailing space).

**Wrapping & Serving Rules:**
- Transformers: wrap in `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n`, tokenize with `add_special_tokens=False`, stop on `eos_token_id` and `<turn|>`.
- `llama.cpp`: send raw prompt wrapped in `<|turn>user\n{prompt}<turn|>\n<|turn>model\n` to `/completion` (NOT `/v1/chat/completions`), omit explicit `<bos>` when `add_special=true` (added by `llama.cpp`), set `"stop": ["<turn|>"]`, and require GGUF with `USER_DEFINED` gene tokens.
- Default sampling: `do_sample=True`, `temperature=0.7`, `top_k=64`, `top_p=0.95`, `max_new_tokens=8192` (or explicitly recorded cap).

### 4.2 Evaluation Gate Output Schema (`GateReport`)

Every CLI run must emit a machine-readable JSON report (and concise terminal table) containing:
- `schema_version`: `"1.0.0"`
- `provenance`: `{ "_generated": true, "model_id": "google/cellgemma-e4b", "revision": "...", "runtime": "...", "quantization": "...", "decoder": "...", "seed": ..., "temperature": 0.7, "timestamp_utc": "..." }`
- `gates`: list of `{ "id": "...", "category": "safety|contract|tokenizer|biology|decoder|eval", "status": "PASS|WARN|FAIL", "measured": ..., "threshold": ..., "remediation": "..." }`
- `summary`: `{ "passed": int, "warned": int, "failed": int, "overall_status": "PASS|FAIL" }`
- `baseline_comparison`: explicit metrics side-by-side with `mean_delta_global.json`.

### 4.3 Gate Execution & Prior-vs-Residual Audit Flow

```mermaid
sequenceDiagram
    actor Agent as Coding Agent
    participant CLI as cellgemma-gate CLI
    participant Guard as Safety & Contract Guards
    participant Stage2 as Stage 2 ExpressionDecoder

    Agent->>CLI: check-target / run-gate --json
    CLI->>Guard: Verify sandbox_data/ path, PHI & 5-part prompt
    alt Out-of-scope or malformed input
        Guard-->>CLI: FAIL (safety / contract violation)
        CLI-->>Agent: Exit 1 + compact GateReport JSON
    else Valid contract
        Guard-->>CLI: PASS / WARN (e.g., EGFR rank #2,062)
        CLI->>Stage2: Decode emissions + pair mean_delta_global.json
        Stage2-->>CLI: Prior A vs Residual B (PRIOR_ONLY_ABSTAIN or RESIDUAL_ACTIVE)
        CLI-->>Agent: Exit 0 + GateReport JSON (under 4 KB)
    end
```

---

## 5. Scope & Delivery Boundaries (v1.0)

| Area | In Scope (v1.0) | Out of Scope (Do Not Build) |
| :--- | :--- | :--- |
| **Datasets / Decoders** | Pure-Python `tahoe` (A549 drugs) and `k562` (CRISPRi) `ExpressionDecoder` (`safetensors`) | Training new decoders, bulk clinical RNA-seq ingestion |
| **Curated Cases** | 6 public baseline + counterfactual scenarios (Panobinostat Kekulé/Aromatic/5.0 uM, Trametinib, `MYC`, `GAPDH`; `EGFR` `#2,062` / `#1,835` tie order) across seeds `42`/`43` | Screening hundreds/thousands of compounds |
| **Runtimes** | Offline CPU gate suite + Colab T4 (`transformers-bnb-4bit`) reference cache + GGUF/MLX safety audits | Building custom C++ inference engines, multi-node vLLM/GKE deployment |
| **Agent Integration** | Clean CLI (`cellgemma-gate`) + portable `.agents/skills/cellgemma-gate/SKILL.md` (verified live with OpenCode 1.19.6 + `opencode/big-pickle`; compatible with Pi, Claude Code, and Gemini) | Heavy MCP server (defer to v1.1), autonomous drug-discovery loops |
| **Frontend / Hosting** | Marimo HTML-WASM static export on GitHub Pages ($0/mo) reading cached JSON + Colab notebook for Cookbook PR | Always-on paid GPU ($0.40/h T4), Docker/CPU Basic Spaces ($9/mo PRO), user auth/DB |

---

## 6. Verified Reference Links

Primary references and community audits informing each gate in this architecture:

### Official Google / CellGemma
- Model Card & Weights: `https://huggingface.co/google/cellgemma-e4b`
- Official Model Card Mirror: `https://gemma.ai/models/cellgemma/model-card/`
- Official Inference Guide (exact prompt & preprocessing): `https://gemma.ai/models/cellgemma/inference/`
- Official Launch Blog (CAR T context & scope): `https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/`
- Official Reference Space README: `https://huggingface.co/spaces/google/cellgemma/blob/main/README.md`
- Active Gemma Cookbook Repo (PR target; DO NOT use archived `google-gemini/gemma-cookbook`): `https://github.com/google-gemma/cookbook`
- Gemma Cookbook Contributing Checklist (`nbfmt`, `nblint`, CLA): `https://github.com/google-gemma/cookbook/blob/main/CONTRIBUTING.md`
- Official Gemma Agent Skills Reference (`SKILL.md` conventions): `https://github.com/google-gemma/gemma-skills`

### Community Audits & Runtime Findings (What Our Gates Catch)
- Tokenization Parity & Patched GGUF (`USER_DEFINED` tokens, `/completion`): `https://huggingface.co/galinilin/cellgemma-e4b-GGUF`
- Original `llama.cpp` GGUF Bug Report: `https://github.com/ggml-org/llama.cpp/issues/33590`
- Quantization Quality Drop Benchmark (`Q4_K_M` -10.50 pp): `https://huggingface.co/Omega-Factory/CellGemma-E4B-Turbo-GGUF`
- Apple Silicon PLE-safe MLX 8-bit Benchmark: `https://huggingface.co/pratikgx/cellgemma-e4b-MLX-8bit`
- Measurement & Decoder Audits (prompt wrapper, rank dominance, baselines): `https://huggingface.co/google/cellgemma-e4b/discussions/30` and `https://github.com/alex00010/cellgemma-measured`
- AuditCell Forensic Audit Repo (SMILES non-invariance, Stage 2 sign inversion): `https://github.com/sunpunggi1/auditcell`
- Domain-Shift Audit across 8 Decoders: `https://huggingface.co/google/cellgemma-e4b/discussions/24`
- SciPlex 1-Index Shift Issue: `https://huggingface.co/google/cellgemma-e4b/discussions/6`
- Governed Provenance Pattern (`_generated=true`, open data licenses): `https://github.com/samyama-ai/cell-kg`
- Local Desktop Reference (`llama.cpp` + Rust decoder): `https://github.com/Fazmin/cellgemma-workbench`

### Agent Skills, Static Hosting & Regulatory Boundaries
- Pi Coding Agent `SKILL.md` Specification: `https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/skills.md`
- Pi Skills Examples: `https://github.com/badlogic/pi-skills`
- Marimo HTML-WASM Export Docs: `https://docs.marimo.io/guides/exporting/webassembly_html/`
- Marimo to GitHub Pages Guide (`.nojekyll` requirement): `https://marimo.io/blog/wasm-github-pages`
- FDA Clinical Decision Support Guidance (Official PDF): `https://www.fda.gov/media/109618/download`
- FDA 2026 CDS 4-Criteria Summary: `https://about.citiprogram.org/blog/clinical-decision-support-compliance-fdas-2026-expectations/`
