# cellgemma-gate

[![CI (CPU)](https://github.com/LeanoA/cellgemma-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/LeanoA/cellgemma-gate/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LeanoA/cellgemma-gate/blob/main/notebooks/CellGemma_Evaluation_Gate.ipynb)
[![Live Explorer](https://img.shields.io/badge/Marimo_WASM-Live_Explorer-2E7D2E)](https://leanoa.github.io/cellgemma-gate/)
[![Release](https://img.shields.io/github/v/release/LeanoA/cellgemma-gate)](https://github.com/LeanoA/cellgemma-gate/releases)
[![Core Deps](https://img.shields.io/badge/Core-Python_3.12+_stdlib--only-3776AB)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Flight Recorder, Contract Firewall & EvalOps Reference Harness for Specialized Open Models & Agents**
Case Study: `google/cellgemma-e4b` (Gemma Open-Model Ecosystem) | Live Explorer: [leanoa.github.io/cellgemma-gate](https://leanoa.github.io/cellgemma-gate/) | [`CASE_STUDY.md`](CASE_STUDY.md) | [`ARCHITECTURE.md`](ARCHITECTURE.md) | [`Notebook`](notebooks/CellGemma_Evaluation_Gate.ipynb)

Specialized, non-conversational open models fail silently behind generic LLM tooling (`/v1/chat/completions`, stock GGUF BPE conversion, fixed-window input truncation, unbenchmarked quantization, and 8k-token dumps flooding agent context windows).

`cellgemma-gate` packages a reusable **EvalOps, contract-enforcement, and flight-recorder harness** for AI coding agents and open-model ecosystems. Using `google/cellgemma-e4b` as an end-to-end empirical benchmark, it measures **where model residuals beat a static dataset average—and where the pipeline silently falls back to that average**.

[![cellgemma-gate Marimo WASM Interactive Explorer](docs/assets/dashboard_preview.png)](https://leanoa.github.io/cellgemma-gate/)

---

## Transferable Architecture Pattern

```mermaid
flowchart LR
    Agent["Coding Agent (Pi / OpenCode / Gemini)"] -->|"CLI call via SKILL.md"| Gate1["Layer 1: safety_gate.py<br/>Blocks .vcf/.bam, PHI & clinical prompts"]
    Gate1 --> Gate2["Layer 2: contract_guard.py<br/>5-part prompt, turn tags & Top-1,000 check"]
    Gate2 --> Gate3["Layer 3: decoder_audit.py<br/>Prior vs. residual & sign-flip audit"]
    Gate3 --> Gate4["Layer 4: eval_harness.py<br/>Multi-seed & counterfactual cache"]
    Gate4 -->|"GateReport JSON (under 4 KB)"| Agent
    Gate4 -.->|"Static JSON only ($0/mo)"| Pages["Layer 5: Marimo WASM<br/>GitHub Pages Explorer"]

    classDef agent fill:#E6E6FA,stroke:#4B0082,stroke-width:2px,color:#1A1A1A
    classDef guard fill:#FFE4B5,stroke:#B86B00,stroke-width:2px,color:#1A1A1A
    classDef eval fill:#87CEEB,stroke:#2B5B84,stroke-width:2px,color:#0B2545
    classDef ui fill:#90EE90,stroke:#2E7D2E,stroke-width:2px,color:#0B3B0B

    class Agent agent
    class Gate1,Gate2,Gate3 guard
    class Gate4 eval
    class Pages ui
```

Although this Case Study targets `google/cellgemma-e4b`, each layer isolates a reusable reliability boundary (see [`CASE_STUDY.md`](CASE_STUDY.md) for cross-domain mapping):

| Layer | Reusable EvalOps Pattern | Case Study (`google/cellgemma-e4b`) |
| :--- | :--- | :--- |
| **Input & Policy Firewall** | Enforces sandboxed read-only paths and active regulatory/PII blocks in code (`safety_gate.py`) | Rejects `.vcf`/`.fastq`/`.bam`/`.cram`/`.gvcf`/`.sam`/`.bcf`, PHI, and clinical/dosing prompts (FDA Jan 2026 CDS boundary) |
| **I/O & Tokenizer Contract Guard** | Verifies exact non-chat prompt formatting, serving endpoint rules, BPE vs. special-token parity, and input window truncation (`contract_guard.py`) | Enforces verbatim 5-part preamble, `<turn|>` wrapping, `add_special_tokens=False` / raw `/completion`, `USER_DEFINED` gene token parity, and Top-1,000 `Source:` rank check |
| **Post-Inference & Quantization Auditor** | Runs lightweight downstream decoders, separates static priors from active residuals, and flags silent collapse (`decoder_audit.py`) | Pure-Python stdlib Stage 2 `ExpressionDecoder` (`tahoe`/`k562`), `mean_delta_global.json` prior-vs-residual audit, tail sign-flip detection, and `bnb-4bit`/PLE safety checks |
| **Flight Recorder & Context Firewall** | Persists `_generated=true` provenance, multi-seed stability, counterfactual input sensitivity pairs, and `<4 KB` CLI `GateReport` JSON (`eval_harness.py`, `provenance.py`, `cli.py`) | Records reproducible `results_cache.json` runs across 6 baseline + counterfactual scenarios and compacts telemetry for Pi, OpenCode, or Gemini agents |
| **Zero-Cost Static Explorer** | Publishes an offline/WASM inspection UI reading only cached telemetry (`app/dashboard.py`) | `$0/month` Marimo HTML-WASM explorer deployed on GitHub Pages reading `cache/results_cache.json` |

---

## Empirical Insights (Colab T4 `bnb-4bit`, Stage 2 + Counterfactual Suite)

All measurements below come directly from real Colab T4 GPU runs (`transformers-bnb-4bit`, `temperature=0.7`, `top_k=64`, `top_p=0.95`, `max_new_tokens=4096`, seeds `42`/`43`) stored in [`cache/results_cache.json`](cache/results_cache.json) and verified offline with the pure-Python Stage 2 `ExpressionDecoder` (`_generated=true`, `6/6` Stage 2 numeric runs, `4` counterfactual sensitivity pairs).

### 1. Static Prior Dominance vs. Real Residual Signal (`mean_delta_global.json`)

CellGemma predicts `Pred = Static Prior A (mean_delta_global) + Residual B (Stage 2 MLP)`. Any gene omitted by Stage 1's `+GENE`/`-GENE` stream silently retains **`B = 0`** (pure training-set average, independent of the input perturbation).

Across all 6 measured scenarios (`19,720` genes in `tahoe`, `18,238` in `k562`):
- **`91.07%–96.60%` of the transcriptome (mean `93.15%`) stays locked to `mean_delta_global.json` (`B = 0`).**
- Targets inside the Top-1,000 `Source:` window (**`NF1` `#109`** in `tahoe`, **`GAPDH` `#60`** in `k562`) pass visibility checks and produce substantial negative residuals (**`B = -0.1329`** and **`B = -0.3868`**).
- Out-of-window **`EGFR` (`#2,062`)** is truncated before inference and **silently abstains (`PRIOR_ONLY_ABSTAIN`, `B = 0.0`)** in both `0.5 uM` Panobinostat runs, surfacing only at `5.0 uM` (`B = -0.0503`).

| Scenario | Decoder | Target (`Source:` Rank) | Prior-Only % (`B=0`) | Pearson `r` vs. MeanΔ | L2 Ratio (Res L2) | Target Audit (`A` → `B`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tahoe_panobinostat_0.5uM_cell0` | `tahoe` | `EGFR` (`#2,062`, `WARN`) | `92.00%` (`1,626` named) | `0.5471` | `3.47x` (`3.524`) | `PRIOR_ONLY_ABSTAIN` (`-0.0390` → `0.0000`) |
| `tahoe_panobinostat_0.5uM_smiles_aromatic_cell0` | `tahoe` | `EGFR` (`#2,062`, `WARN`) | `91.34%` (`1,869` named) | `0.5081` | `3.95x` (`4.118`) | `PRIOR_ONLY_ABSTAIN` (`-0.0390` → `0.0000`) |
| `tahoe_panobinostat_5.0uM_cell0` | `tahoe` | `EGFR` (`#2,062`, `WARN`) | `91.07%` (`1,885` named) | `0.4888` | `3.86x` (`4.047`) | `RESIDUAL_ACTIVE` (`-0.0390` → `-0.0503`) |
| `tahoe_trametinib_0.5uM_cell0` | `tahoe` | `NF1` (`#109`, `PASS`) | `91.60%` (`1,721` named) | `0.6184` | `3.51x` (`3.482`) | `RESIDUAL_ACTIVE` (`-0.0429` → `-0.1329`) |
| `k562_myc_knockdown_cell0` | `k562` | `MYC` (`#1,267`, `WARN`) | `96.60%` (`632` named) | `0.7414` | `1.73x` (`4.292`) | `RESIDUAL_ACTIVE` (`-0.1382` → `-0.0582`) |
| `k562_gapdh_knockdown_cell0` | `k562` | `GAPDH` (`#60`, `PASS`) | `96.32%` (`687` named) | `0.6823` | `1.66x` (`4.390`) | `RESIDUAL_ACTIVE` (`-0.1528` → `-0.3868`) |

### 2. Counterfactual Input Sensitivity (Where It Responds vs. Where It Breaks)

| Pair Group | Baseline → Variant | Expected | Signed Jaccard | Sign Flip % | Prior Δ | Status | Audited Behavior |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `smiles_invariance` | Panobinostat `0.5 uM` Kekulé → Aromatic | `invariant` | **`0.3463`** | `0.52%` | `-0.66 pp` | **`WARN`** | **Non-invariant to equivalent SMILES syntax:** drifts more than stochastic seed noise (`0.6183` / `0.5388`) |
| `dose_contrast` | Panobinostat `0.5 uM` → `5.0 uM` | `responsive` | `0.2817` | `1.72%` | `-0.93 pp` | `PASS` | Concentration increase shifts emitted gene program (`987` common genes) |
| `drug_contrast` | Panobinostat `0.5 uM` → Trametinib `0.5 uM` | `responsive` | `0.1560` | **`15.70%`** | `-0.40 pp` | `PASS` | Distinct MoA induces clear separation and sign reversal across `637` common genes |
| `gene_contrast` | `MYC` knockdown → `GAPDH` knockdown | `responsive` | `0.2661` | `2.46%` | `-0.28 pp` | `PASS` | Genetic targets diverge cleanly (`448` common genes) |

### 3. Generation Budgets, Stability & Stage 2 Sign Inversions

- **`k562` natural stopping vs. `tahoe` `4096`-token saturation:** Raising `max_new_tokens` from `2048` to `4096` yielded **bit-identical** outputs on `k562_myc_knockdown_cell0` (`1,931` and `1,287` tokens; `hit_max_tokens=False`; `~288.2 s` mean; `99.87%` validity), whereas all 4 `tahoe` runs hit the `4096` cap (`hit_max_tokens=True`; `~696.6–712.0 s` mean at `~5.8 tok/s`; peak VRAM `11.12–11.44 GB`). Longer `tahoe` lists also double relative L2 expansion (`3.47x–3.95x` vs. `1.66x–1.73x`).
- **Stage 2 sign inversion past tail cutoffs (`WARN`):** Across emitted genes, **`299–534` symbols per scenario** (`~29%–49%` of the Stage 1 list, past the verified reliable tail cutoffs at rank `167` in `tahoe` and `62` in `k562`) invert sign inside `ExpressionDecoder` relative to their emitted `+`/`-` prefix.
- **Contract & quantization checks:** Stock `convert_hf_to_gguf.py` conversions that mark CellGemma's ~20K added gene tokens as `NORMAL (1)` instead of `USER_DEFINED (4)` are blocked by `audit-tokenizer`; `bnb-4bit` remains flagged `WARN` (`decoder.quantization_safety`) until benchmarked head-to-head against full `BF16` (L4/A100).

---

## Scope & Regulatory Boundary (Case Study: `google/cellgemma-e4b`)

| Dimension | In Scope (v1.0) | Out of Scope (Actively Blocked) |
| :--- | :--- | :--- |
| **Regulatory Boundary** | Strictly preclinical / research-only evaluations using public controls (`controls_sample.json`, `kg_sentences.json`) | Clinical decision support, N-of-1 patient guidance, dosing recommendations, PHI (FDA Jan 2026 CDS Guidance) |
| **Input Data** | Public `tahoe` & `k562` assets strictly inside `sandbox_data/` | `.vcf`, `.fastq`, `.fq`, `.bam`, `.cram`, `.gvcf`, `.sam`, `.bcf`, path traversal, DrugBank / ChEMBL CC-BY-SA / MedDRA |
| **Prompt & Serving** | Exact 5-part prompt, verbatim preamble, Gemma 4 `<turn|>` wrapping, `add_special_tokens=False`, raw `/completion` | `/v1/chat/completions`, system prompts, `<|think|>`, conversational chat wrappers, game mechanics |
| **Stage 2 Decoders** | Pure-Python `tahoe`/`k562` `ExpressionDecoder`, `mean_delta_global.json` prior-vs-residual audit, counterfactual sensitivity | Bulk RNA-seq transfer, truncated prefixes without total up/down counts, quantizing Gemma 4 PLE (`per_layer_*`) |
| **Hosting & CI** | CPU-only CI (`ruff` + `pytest`, zero heavy runtime deps) + `$0/month` Marimo WASM export on GitHub Pages | Paid always-on GPUs, Docker servers, user auth, fabricated cache numbers |

---

## Quickstart

```bash
# 1. Install dependencies (CPU dev tools; core package uses Python stdlib only)
uv sync --dev

# 2. Run CPU verification suite (ruff + 54 tests)
uv run ruff check .
uv run ruff format --check .
uv run pytest -q

# 3. Fetch official lightweight public assets into sandbox_data/
uv run python scripts/fetch_public_assets.py

# 4. Run the decoupled Router -> Context Firewall -> Specialist demo (5 scenarios, <2s, zero GPU)
uv run python examples/router_firewall_demo.py

# 5. Or invoke individual context-firewall CLI gates (<4 KB JSON output)
uv run cellgemma-gate check-target --target NF1 --input sandbox_data/controls_sample.json --dataset tahoe --cell-idx 0 --json
uv run cellgemma-gate audit-decoder --dataset tahoe --decoder tahoe --json
uv run cellgemma-gate validate-cache cache/results_cache.json --json
```

### Decoupled Router -> Context Firewall Pattern (Verified Offline)

Instead of letting a conversational LLM pass unvalidated files, invent domain parameters, or ingest 65 MB raw payloads, `cellgemma-gate` enforces a fail-closed CPU boundary (`examples/router_firewall_demo.py`):

```mermaid
flowchart TD
    Router["Conversational Agent / Router<br/>(OpenCode, Pi, Claude Code, Gemini)"] -->|"Structured CLI call (--json)"| L1["Layer 1: Policy Firewall<br/>Sandbox &amp; regulated-file check"]

    L1 -->|"patient_042.vcf"| Block1["EXIT 1: FAIL (643 B)<br/>Specialist NOT called"]
    L1 -->|"Allowed public asset"| L2["Layer 2: Contract &amp; Window Guard<br/>Prompt contract &amp; Top-1,000 check"]

    L2 -->|"EGFR rank #2,062"| Block2["EXIT 1: FAIL (923 B vs 65.2 MB raw)<br/>GPU spend blocked early"]
    L2 -->|"NF1 rank #109"| L3["Layer 3: Domain-Mismatch Guard<br/>Assay &amp; Stage 2 decoder match"]

    L3 -->|"bulk_rnaseq on tahoe"| Block3["EXIT 1: FAIL (1,034 B)<br/>Cross-domain drift blocked"]
    L3 -->|"Matched tahoe decoder"| Allow["EXIT 0: PASS (864 B vs 65.2 MB raw)<br/>Specialist unlocked + compact GateReport"]

    classDef agent fill:#E6E6FA,stroke:#4B0082,stroke-width:2px,color:#1A1A1A
    classDef gate fill:#FFE4B5,stroke:#B86B00,stroke-width:2px,color:#1A1A1A
    classDef block fill:#FFB6C1,stroke:#B22222,stroke-width:2px,color:#1A1A1A
    classDef pass fill:#90EE90,stroke:#2E7D2E,stroke-width:2px,color:#0B3B0B

    class Router agent
    class L1,L2,L3 gate
    class Block1,Block2,Block3 block
    class Allow pass
```

#### Example Context-Firewall Output (`check-target --target EGFR`, exit code `1`)

Instead of passing 8,000+ raw gene tokens to an agent or wasting GPU time on a truncated target, the CLI returns a compact JSON `GateReport` (`924` bytes full compact output; provenance abbreviated below for readability):

```json
{
  "schema_version": "1.0.0",
  "provenance": {
    "_generated": true,
    "model_id": "google/cellgemma-e4b",
    "runtime": "cpu-offline",
    "decoder": "tahoe"
  },
  "gates": [
    {
      "id": "safety.sandbox_path",
      "category": "safety",
      "status": "PASS",
      "measured": "ALLOWED_SANDBOX_PATH"
    },
    {
      "id": "biology.top_k_target_visibility",
      "category": "biology",
      "status": "FAIL",
      "measured": { "target": "EGFR", "rank": 2062, "expressed": true },
      "threshold": "rank <= 1000",
      "remediation": "Target EGFR is outside Top-1000 input window (rank=2062)."
    }
  ],
  "summary": { "passed": 1, "warned": 0, "failed": 1, "overall_status": "FAIL" },
  "baseline_comparison": { "available": false, "total_expressed": 7723 }
}
```

### Zero-Cost Marimo WASM Dashboard

Public explorer (GitHub Pages): [https://leanoa.github.io/cellgemma-gate/](https://leanoa.github.io/cellgemma-gate/)

```bash
uv sync --group dashboard
uv run marimo export html-wasm app/dashboard.py -o dist --mode run
touch dist/.nojekyll
```

### Portable Agent Skill

Agents supporting the Agent Skills specification (OpenCode, Pi, Claude Code, Gemini) can load [`.agents/skills/cellgemma-gate/SKILL.md`](.agents/skills/cellgemma-gate/SKILL.md) to invoke `cellgemma-gate` as a compact context firewall without ingesting raw gene dumps. See the verified live execution trace with OpenCode + `opencode/big-pickle` in [`docs/agent_trace_opencode.md`](docs/agent_trace_opencode.md).
