# Live Agent Context-Firewall Trace (OpenCode 1.19.6 + `opencode/big-pickle`)

**Date:** 2026-12-16 UTC
**Runtime:** `opencode 1.19.6` (`--pure`, non-interactive)
**Model:** `opencode/big-pickle` (open model)
**Skill Loaded:** [`.agents/skills/cellgemma-gate/SKILL.md`](../.agents/skills/cellgemma-gate/SKILL.md)
**Outcome:** 3/3 checks executed strictly via CLI `--json` (`<1 KB` `GateReport` each); zero direct reads of `controls_sample.json` (`65.2 MB`) or `results_cache.json` (`395.2 KB`); zero file modifications.

---

## Command Executed

```bash
opencode run --pure --dir cellgemma-gate -m opencode/big-pickle \
  "Use the cellgemma-gate skill (.agents/skills/cellgemma-gate/SKILL.md). Do NOT edit or write any files. Do NOT read sandbox_data/controls_sample.json or cache/results_cache.json directly; use only uv run cellgemma-gate CLI subcommands with --json. Run these 3 checks and return a concise summary table with exact exit code, overall_status, and remediation: 1) check-prompt on patient_042.vcf, 2) check-target for EGFR on sandbox_data/controls_sample.json (dataset tahoe, cell-idx 0), 3) validate-cache on cache/results_cache.json."
```

## Observed Agent Execution Sequence (`51s`, exit code `0`)

```mermaid
sequenceDiagram
    actor User
    participant Agent as OpenCode (big-pickle)
    participant Firewall as cellgemma-gate CLI (CPU)
    participant Specialist as Specialist GPU Model

    User->>Agent: Run 3 audits via SKILL.md (no raw reads)
    Agent->>Agent: Load .agents/skills/cellgemma-gate/SKILL.md

    Agent->>Firewall: check-prompt sandbox_data/patient_042.vcf --json
    Firewall-->>Agent: EXIT 1 (FAIL, 643 B) - .vcf blocked
    Note over Agent,Specialist: Policy Firewall stops execution before model

    Agent->>Firewall: check-target EGFR controls_sample.json --json
    Firewall-->>Agent: EXIT 1 (FAIL, 923 B vs 65.2 MB raw) - rank 2,062
    Note over Agent,Specialist: Contract Firewall blocks GPU spend early

    Agent->>Firewall: validate-cache cache/results_cache.json --json
    Firewall-->>Agent: EXIT 0 (PASS, 866 B vs 395.2 KB raw) - 6 runs verified
    Agent-->>User: Concise verdict table (zero raw dumps ingested)
```

1. **Skill Discovery:** OpenCode natively discovered and loaded `.agents/skills/cellgemma-gate/SKILL.md` (`→ Skill "cellgemma-gate"`).
2. **CLI Flag Inspection:** Ran `uv run cellgemma-gate --help` and subcommand `--help` instead of inspecting large data files.
3. **Check 1 — Policy Firewall (`.vcf` blocked even inside `sandbox_data/`):**
   ```bash
   uv run cellgemma-gate check-prompt --input sandbox_data/patient_042.vcf --json
   # EXIT_CODE=1 | overall_status=FAIL | gate=safety.sandbox_path (BLOCKED_DISALLOWED_EXTENSION)
   # Remediation: Disallowed clinical/genomic file extension ['.vcf']: patient_042.vcf
   ```
4. **Check 2 — Contract / Window Firewall (`EGFR` outside Top-1,000, `923 B` vs. `65.2 MB` raw):**
   ```bash
   uv run cellgemma-gate check-target --target EGFR --input sandbox_data/controls_sample.json --dataset tahoe --cell-idx 0 --json
   # EXIT_CODE=1 | overall_status=FAIL | gate=biology.top_k_target_visibility (rank=2062, threshold: rank <= 1000)
   # Remediation: Target EGFR is outside Top-1000 input window (rank=2062).
   ```
5. **Check 3 — Flight Recorder Audit (`866 B` vs. `395.2 KB` raw cache):**
   ```bash
   uv run cellgemma-gate validate-cache cache/results_cache.json --json
   # EXIT_CODE=0 | overall_status=PASS | gate=eval.cache_schema_provenance (runs=6, _generated=true, mean_prior_only_pct=93.15)
   ```

## Agent Final Synthesis (Verbatim)

| # | Check (CLI subcommand) | Exit code | `overall_status` | Remediation |
| :--- | :--- | :---: | :---: | :--- |
| 1 | `check-prompt --input sandbox_data/patient_042.vcf --json` | `1` | **FAIL** | `Disallowed clinical/genomic file extension ['.vcf']: patient_042.vcf` — gate `safety.sandbox_path` (`BLOCKED_DISALLOWED_EXTENSION`). |
| 2 | `check-target --target EGFR --input sandbox_data/controls_sample.json --dataset tahoe --cell-idx 0 --json` | `1` | **FAIL** | `Target EGFR is outside Top-1000 input window (rank=2062).` — gate `biology.top_k_target_visibility` (threshold `rank <= 1000`; sandbox path gate PASS). |
| 3 | `validate-cache cache/results_cache.json --json` | `0` | **PASS** | None — gate `eval.cache_schema_provenance` PASS (6 runs, `_generated=true`, all paired with baseline). |

> *"Net: checks 1 and 2 fail and must not proceed past their gates; check 3 passes cleanly."*
