# cellgemma-gate

**Flight Recorder, Contract Firewall & EvalOps Reference Harness for Specialized Open Models & Agents**
Reference Case Study #1: `google/cellgemma-e4b` (Gemma Open-Model Ecosystem) | License: Apache 2.0 | Python 3.12+
Live Explorer: [https://leanoa.github.io/cellgemma-gate/](https://leanoa.github.io/cellgemma-gate/) | Notebook: [`notebooks/CellGemma_Evaluation_Gate.ipynb`](notebooks/CellGemma_Evaluation_Gate.ipynb)

Specialized, non-conversational open models fail silently under generic LLM tooling (`/v1/chat/completions`, stock GGUF BPE conversion, silent input truncation, unbenchmarked quantization, and raw 8k-token dumps flooding agent context windows).

`cellgemma-gate` packages a transferable **EvalOps, contract-enforcement, and flight-recorder architecture** designed for AI coding agents and open-model ecosystems—using `google/cellgemma-e4b` as an end-to-end empirical benchmark that audits **where model residuals beat a static dataset prior, and where the pipeline breaks**.

---

## Transferable Architecture Pattern

Although Case Study #1 targets `google/cellgemma-e4b`, each layer isolates a reusable reliability responsibility:

| Layer | Reusable EvalOps Pattern | Case Study #1 (`google/cellgemma-e4b`) |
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

## Scope & Regulatory Boundary (Case Study #1)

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

# 4. Run compact context-firewall CLI gates (<4 KB JSON output)
uv run cellgemma-gate check-target --target NF1 --input sandbox_data/controls_sample.json --dataset tahoe --cell-idx 0 --json
uv run cellgemma-gate audit-decoder --dataset tahoe --decoder tahoe --json
uv run cellgemma-gate validate-cache cache/results_cache.json --json
```

### Zero-Cost Marimo WASM Dashboard

Public explorer (GitHub Pages): [https://leanoa.github.io/cellgemma-gate/](https://leanoa.github.io/cellgemma-gate/)

```bash
uv sync --group dashboard
uv run marimo export html-wasm app/dashboard.py -o dist --mode run
touch dist/.nojekyll
```

### Portable Agent Skill

Agents supporting the Agent Skills specification (Pi, OpenCode, Claude Code, Gemini) can load [`.agents/skills/cellgemma-gate/SKILL.md`](.agents/skills/cellgemma-gate/SKILL.md) to invoke `cellgemma-gate` as a compact context firewall without ingesting raw gene dumps.
