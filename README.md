# cellgemma-gate

**Preclinical EvalOps, Contract Guard & Serverless Explorer for `google/cellgemma-e4b`**
License: Apache 2.0 | Python 3.12+ | Scope: Strictly Preclinical / Research Only
Live Explorer: [https://leanoa.github.io/cellgemma-gate/](https://leanoa.github.io/cellgemma-gate/)

`cellgemma-gate` is a lightweight CLI, portable Agent Skill (`.agents/skills/cellgemma-gate/SKILL.md`), and zero-cost Marimo HTML-WASM explorer that acts as a **context firewall and contract enforcer** around `google/cellgemma-e4b`.

---

## Scope & Non-Goals

| Dimension | In Scope (v1.0) | Out of Scope (Actively Blocked) |
| :--- | :--- | :--- |
| **Regulatory Boundary** | Strictly preclinical / research evaluations using public controls (`controls_sample.json`, `kg_sentences.json`) | Clinical decision support, N-of-1 patient guidance, dosing recommendations, PHI (FDA Jan 2026 CDS Guidance) |
| **Input Data** | Public `tahoe` & `k562` assets strictly inside `sandbox_data/` | `.vcf`, `.fastq`, `.fq`, `.bam`, `.cram`, `.gvcf`, `.sam`, `.bcf`, path traversal, DrugBank / ChEMBL CC-BY-SA / MedDRA |
| **Prompt & Serving** | Exact 5-part prompt, verbatim preamble, Gemma 4 `<turn|>` wrapping, `add_special_tokens=False`, raw `/completion` | `/v1/chat/completions`, system prompts, `<|think|>`, conversational chat wrappers, game mechanics |
| **Stage 2 Decoders** | `tahoe` and `k562` pseudobulk `ExpressionDecoder` checks + `mean_delta_global.json` baseline pairing | Bulk RNA-seq transfer, truncated prefixes without total up/down counts, quantizing Gemma 4 PLE (`per_layer_*`) |
| **Hosting & CI** | CPU-only CI (`ruff` + `pytest`) + `$0/month` Marimo WASM export on GitHub Pages | Paid always-on GPUs, Docker servers, user auth, fabricated cache numbers |

---

## Verified Findings (Measured & Reference)

- **Official `controls_sample.json` Top-1,000 Truncation (`tahoe cell_idx=0`):** Verified locally with `cellgemma-gate check-target` against the downloaded `google/cellgemma-e4b` asset (`sha256: 3b8508d7...`, `7,723` expressed genes):
  - `NF1` ranks **`#109`** (`PASS`, visible in `Source:`).
  - `EGFR` ranks **`#2,062`** (`FAIL`, silently dropped from the Top-1,000 `Source:` window; `#1,835` under `cellgemma-measured` tie order).
- **Contract & Tokenizer Traps Prevented:**
  - Enforces `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n` (`transformers`, `add_special_tokens=False`) and raw `/completion` (`llama.cpp`, `stop: ["<turn|>"]`).
  - Flags stock `convert_hf_to_gguf.py` conversions that mark CellGemma's ~20K added gene tokens as `NORMAL (1)` instead of `USER_DEFINED (4)`.
  - Blocks Stage 2 `ExpressionDecoder` execution on dataset mismatches, bulk RNA-seq assays, and truncated prefixes missing original `total_up_count` / `total_down_count`, while warning on tail sign-flipping thresholds (`tahoe` rank `167`, `k562` rank `62`).
- **Measured Colab GPU Runs (`cache/results_cache.json`, `transformers-bnb-4bit`, `temperature=0.7`, `top_k=64`, `top_p=0.95`, 3 seeds `42/43/44`):** Validated via `uv run cellgemma-gate validate-cache cache/results_cache.json` (`_generated=true`, paired with `mean_delta_global.json`):

  | Scenario | Decoder | Target Visibility (`<=1,000`) | Syntactic Validity | Pairwise Jaccard | Mean Latency | Peak VRAM |
  | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
  | `tahoe_panobinostat_0.5uM_cell0` | `tahoe` | `EGFR` rank `#2,062` (`WARN`) | `100.0%` (`0` invalid) | `0.6137` | `352.4 s` | `11,126.39 MB` |
  | `k562_myc_knockdown_cell0` | `k562` | `MYC` rank `#1,267` (`WARN`) | `99.87%` (`1` invalid/seed) | `0.4831` | `267.1 s` | `11,410.77 MB` |

  Note: `transformers-bnb-4bit` is flagged `WARN` (`decoder.quantization_safety`) until paired against a full `BF16` L4/A100 reference run (`stage2_numeric_available: false` in Stage 1 token runs). Reproduce or re-run in [`notebooks/CellGemma_Evaluation_Gate.ipynb`](notebooks/CellGemma_Evaluation_Gate.ipynb).

---

## Quickstart

```bash
# 1. Install dependencies (CPU dev tools)
uv sync --dev

# 2. Run CPU verification suite
uv run ruff check .
uv run ruff format --check .
uv run pytest -q

# 3. Fetch official lightweight public assets into sandbox_data/
uv run python scripts/fetch_public_assets.py

# 4. Run compact context-firewall CLI gates (<4 KB JSON output)
uv run cellgemma-gate check-target --target NF1 --input sandbox_data/controls_sample.json --dataset tahoe --cell-idx 0 --json
uv run cellgemma-gate audit-decoder --dataset tahoe --decoder tahoe --json
```

### Zero-Cost Marimo WASM Dashboard

Public explorer (GitHub Pages): [https://leanoa.github.io/cellgemma-gate/](https://leanoa.github.io/cellgemma-gate/)

```bash
uv sync --group dashboard
uv run marimo export html-wasm app/dashboard.py -o dist --mode run
touch dist/.nojekyll
```

### Portable Agent Skill

Agents supporting the Agent Skills specification (Pi, OpenCode, Claude Code) can load `.agents/skills/cellgemma-gate/SKILL.md` to invoke `cellgemma-gate` as a compact context firewall without ingesting raw 8,192-token gene dumps.
