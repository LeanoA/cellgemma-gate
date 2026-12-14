# AGENTS.md — Operational Guide for `cellgemma-gate`

Read `ARCHITECTURE.md` before making any structural decision. This repository is a **Preclinical EvalOps & Contract Verification Harness** for `google/cellgemma-e4b`, built as a clean, Apache-2.0 portfolio project demonstrating Forward Deployed Engineer (FDE) rigor.

---

## 1. Environment & Repository Hygiene

- **Python tooling:** Use `uv` for dependency management, `ruff` for lint/format, and `pytest` for testing. Target Python 3.12+.
- **Workspace boundary:** If `../temp/refs/` exists in the parent workspace, treat it strictly as **read-only reference material**. NEVER import from `../temp/`, NEVER hardcode absolute local paths, and NEVER commit model weights (`*.safetensors`, `*.gguf`, `*.bin`) or large raw data files (`>5 MB`) into Git.
- **CI guarantee:** Every module in `src/cellgemma_gate/` and every test in `tests/` MUST run cleanly on CPU-only CI without GPU and without downloading 15 GB weights. Use tiny deterministic fixtures derived from official public schemas for unit tests.

---

## 2. MUSTs (Non-Negotiable Engineering Rules)

1. **MUST enforce clinical & privacy boundaries in code (`safety_gate.py`):**
   - Reject `.vcf`, `.fastq`, `.fq`, `.bam`, `.cram`, `.gvcf`, and any input file outside the configured read-only `sandbox_data/` directory.
   - Reject prompts or metadata containing clinical/diagnostic/dosing intent or patient-identifiable phrasing.
   - Never rely on passive disclaimers alone; every rejection must be unit-tested and logged with a structured reason code.
2. **MUST preserve the exact CellGemma prompt contract (`contract_guard.py`):**
   - Keep the official preamble verbatim (do not paraphrase or summarize it).
   - Keep section order exact: `preamble` -> `perturbation` -> `Source:` -> `Mean Global prediction:` -> `Target: ` (with `\n\n` separators, except a single `\n` before `Target: `).
   - Enforce Gemma 4 turn wrapping (`<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n` for HF `transformers` with `add_special_tokens=False`; `<|turn>user\n{prompt}<turn|>\n<|turn>model\n` for `llama.cpp /completion` when `add_special=true`, with stop `<turn|>`).
   - Reject `/v1/chat/completions` endpoints for CellGemma; only allow raw `/completion` (for `llama.cpp`) or direct `transformers` generation.
3. **MUST catch silent runtime & biological-contract bugs:**
   - Implement a tokenization parity check detecting BPE subword fragmentation of CellGemma's ~20K added gene symbols (flagging stock GGUF conversions missing `USER_DEFINED` tokens).
   - Implement a Top-1,000 target visibility check (`check_target_rank`) before inference, explicitly tested against the known `tahoe cell_idx=0` case where `EGFR` ranks #1,835.
   - Block Stage 2 `ExpressionDecoder` execution if the input dataset does not match the decoder name (`tahoe` or `k562`) or if a truncated gene prefix is passed without original total up/down counts.
   - Emit explicit warnings for Stage 2 tail sign-flipping sensitivity and unbenchmarked quantizations (e.g., 4-bit `bitsandbytes`).
4. **MUST enforce governed provenance (`provenance.py`):**
   - Every cached prediction or evaluation output MUST include `"_generated": true`, model ID/revision, runtime, quantization, decoder name, seed, sampling params (`temperature=0.7`, `top_k=64`, `top_p=0.95`), and side-by-side metrics against `mean_delta_global.json`.
   - Never fabricate, interpolate, or mock GPU benchmark numbers in `cache/results_cache.json`. If GPU runs have not been executed yet, mark fixture files explicitly as `tests/fixtures/` and leave production cache empty or strictly populated from real logged runs.
5. **MUST keep agent surface minimal and portable:**
   - Expose functionality as a crisp CLI (`uv run cellgemma-gate <subcommand> --json`) returning compact JSON (acting as a context firewall so parent agents never ingest raw 8,192-token gene dumps).
   - Ship `.agents/skills/cellgemma-gate/SKILL.md` following the Agent Skills spec (`name` lowercase hyphenated `<=64` chars, routing `description <=1024` chars, concise body pointing to CLI commands).
6. **MUST keep the public dashboard $0/month and Pyodide-safe:**
   - `app/dashboard.py` (Marimo) MUST only use Pyodide-compatible libraries (e.g., `json`, `pandas`, `altair`/`plotly`, `marimo`) and MUST NOT import `torch`, `transformers`, or `bitsandbytes`.
   - Export via `marimo export html-wasm app/dashboard.py -o dist --mode run` and always include an empty `dist/.nojekyll` file for GitHub Pages.

---

## 3. MUSTN'Ts (Strict Prohibitions)

- **MUST NOT** build a conversational chat UI or game mechanics (Plague Inc. style) around CellGemma.
- **MUST NOT** allow system prompts, `<|think|>` tokens, or free-form Q&A prompts to be sent to CellGemma.
- **MUST NOT** claim clinical efficacy, recommend drugs, or make biological claims beyond verifying computational contracts and reporting official/measured metrics.
- **MUST NOT** import or bundle restricted/viral biomedical databases (DrugBank, standalone ChEMBL CC-BY-SA, MedDRA).
- **MUST NOT** quantize Gemma 4 `embed*`, `per_layer_*` (PLE), or layer norms if adding MLX conversion helpers.
- **MUST NOT** add heavy MCP server scaffolding, Docker GPU servers, auth layers, or databases in v1.0—keep scope razor-sharp for a 48-hour delivery.
- **MUST NOT** commit secrets, Hugging Face tokens, `.env` files, or files from `../temp/`.
- **MUST NOT** touch `google-gemini/gemma-cookbook` (archived May 11, 2026); all notebook PR formatting targets `google-gemma/cookbook`.

---

## 4. Exact Execution Order (Build Sequence)

Work strictly in this order. Do not advance to Phase N+1 until Phase N passes all verification commands.

### Phase 1: Scaffold & Offline Safety/Contract Core (CPU)
1. Initialize `pyproject.toml` (`uv`), `ruff` config, `.gitignore`, and `src/cellgemma_gate/` package layout.
2. Inspect `../temp/refs/gemma-skills` and `../temp/refs/cellgemma-measured` (read-only) to confirm exact prompt preamble, turn format, and decoder input conventions.
3. Implement `safety_gate.py` + `tests/test_safety_gate.py` (path sandbox containment, VCF/FASTQ/BAM rejection, clinical query rejection).
4. Implement `contract_guard.py` + `tests/test_contract_guard.py` (prompt builder/validator, `/v1/chat` rejection, BPE vs `USER_DEFINED` token parity checker, Top-1,000 target rank detector).

**Phase 1 Exit Gate:** `uv run ruff check . && uv run pytest tests/test_safety_gate.py tests/test_contract_guard.py` -> 100% green.

### Phase 2: Stage 2 Decoder Audit, Provenance & CLI (CPU)
1. Implement `decoder_audit.py` + `tests/test_decoder_audit.py` (assay/decoder match enforcement for `tahoe`/`k562`, truncated-prefix guard, sign-flip sensitivity detector, `mean_delta_global.json` baseline comparator).
2. Implement `provenance.py` (`GateReport` Pydantic/dataclass schema with `_generated=true` and SHA256 helpers).
3. Implement `cli.py` (`uv run cellgemma-gate check-prompt`, `check-target`, `audit-tokenizer`, `audit-decoder`, `run-gate --json`).

**Phase 2 Exit Gate:** `uv run ruff check . && uv run pytest` + CLI smoke tests return valid JSON with exit code `0` on `PASS` and non-zero on `FAIL`.

### Phase 3: Portable Agent Skill & Context Firewall Integration
1. Create `.agents/skills/cellgemma-gate/SKILL.md` following Pi/Agent Skills spec (concise routing header + explicit CLI commands + strict no-clinical-use rule).
2. Write an integration test verifying that CLI JSON outputs stay compact (context-firewall budget check, e.g., `<4 KB` summary output even for large raw gene lists).

**Phase 3 Exit Gate:** Validate `SKILL.md` frontmatter and test invocation via CLI / Pi or OpenCode locally.

### Phase 4: Real GPU EvalOps Runs & Cache Generation (Colab or Local GPU)
1. Download official lightweight assets (`tokenizer.json`, `controls_sample.json`, `kg_sentences.json`, `decoders/tahoe/`, `decoders/k562/`) into `sandbox_data/` via a reproducible download script (`scripts/fetch_public_assets.py`).
2. Implement `eval_harness.py` supporting `transformers` (BF16 or 4-bit Colab T4) and raw `llama.cpp /completion` (`galinilin/cellgemma-e4b-GGUF:Q8_0`).
3. Run 6–10 curated public scenarios (including Panobinostat 0.5 uM on A549, `MYC` knockdown on K562, and `tahoe cell_idx=0` `EGFR` check) across 3–5 seeds (`temperature=0.7`) and save real measured outputs into `cache/results_cache.json`.

**Phase 4 Exit Gate:** `uv run cellgemma-gate validate-cache cache/results_cache.json` passes schema, provenance (`_generated=true`), and baseline-presence checks.

### Phase 5: Zero-Cost Dashboard, Cookbook Notebook & CI/CD
1. Build `app/dashboard.py` in Marimo reading ONLY `cache/results_cache.json` with 3 views:
   - View A: Mean-Shift Baseline vs. Residual Shifts
   - View B: Stochastic Seed Stability (`temperature=0.7`) & Quantization/Tokenizer Gate Results
   - View C: Limitations & Scope Card (Top-1,000 truncation demo, Model Card limits, FDA 2026 boundary)
2. Add `.github/workflows/ci.yml` (CPU `ruff` + `pytest`) and `.github/workflows/pages.yml` (`marimo export html-wasm` + `.nojekyll`).
3. Create `notebooks/CellGemma_Evaluation_Gate.ipynb` following `google-gemma/cookbook/CONTRIBUTING.md` (byline, Colab self-link, GPU instructions, HF token setup, `nbfmt`/`nblint`).
4. Write `README.md` opening with a crisp Scope & Non-Goals table, real measured findings, and quickstart.

**Phase 5 Exit Gate:** Local `marimo export html-wasm` builds cleanly without errors, all CI checks pass, and `git status` confirms zero large files or `temp/` leaks.

---

## 5. How to Iterate (Mandatory Agent Loop)

Follow this exact cycle for every task or bugfix:

1. **Plan small (1 module or 1 gate at a time):** State which phase/file you are changing and which acceptance test proves it works.
2. **Verify against ground truth first:** Before coding any CellGemma detail (prompt string, JSON key, tensor shape), inspect the official model card or `../temp/refs/`—never guess field names.
3. **Write failing test -> implement -> run gate:**
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run pytest -q
   ```
4. **Keep diffs surgical:** Do not refactor unrelated modules during a feature step.
5. **Document findings honestly:** If a real GPU run shows higher variance, slower throughput, or weaker baseline margin than expected, record the exact measured numbers in `README.md` and `cache/results_cache.json`. Honest empirical reporting is a core FDE requirement.
6. **Commit checkpoint per phase:** Create one clean, descriptive commit after each Phase Exit Gate passes.
