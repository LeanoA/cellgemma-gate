"""Zero-cost Marimo HTML-WASM Explorer for cellgemma-gate (Pyodide-safe)."""

import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium", app_title="cellgemma-gate — Preclinical EvalOps Explorer")


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo

    return Path, json, mo


@app.cell
def _(mo):
    mo.md(
        """
        # `cellgemma-gate` — Preclinical EvalOps & Contract Explorer

        **Scope:** Strictly Preclinical / Research Only (`google/cellgemma-e4b`, Apache 2.0).
        This static WASM dashboard reads **only** `cache/results_cache.json`
        (no GPU, no backend, no PHI).
        """
    )
    return


@app.cell
def _(Path, json, mo):
    cache_candidates = [
        Path("cache/results_cache.json"),
        Path(__file__).resolve().parent.parent / "cache" / "results_cache.json",
    ]
    loaded_payload = None
    cache_source = "none"

    for candidate in cache_candidates:
        if candidate.exists():
            raw = candidate.read_text(encoding="utf-8").strip()
            if raw:
                loaded_payload = json.loads(raw)
                cache_source = str(candidate)
                break

    upload_widget = mo.ui.file(
        filetypes=[".json"],
        multiple=False,
        label="Optional: inspect a local results_cache.json exported from Colab/GPU",
    )
    return cache_source, loaded_payload, upload_widget


@app.cell
def _(cache_source, json, loaded_payload, mo, upload_widget):
    active_payload = loaded_payload
    active_source = cache_source

    if upload_widget.value:
        uploaded_bytes = upload_widget.value[0].contents
        active_payload = json.loads(uploaded_bytes.decode("utf-8"))
        active_source = f"uploaded:{upload_widget.value[0].name}"

    if active_payload is None:
        status_callout = mo.callout(
            mo.md(
                "**No real GPU `cache/results_cache.json` loaded yet.** "
                "Per `AGENTS.md`, synthetic or mocked GPU metrics are never placed in "
                "production cache. Run `notebooks/CellGemma_Evaluation_Gate.ipynb` on "
                "Colab (or upload a validated JSON below)."
            ),
            kind="warn",
        )
    else:
        prov = active_payload.get("provenance", {})
        status_callout = mo.callout(
            mo.md(
                f"**Loaded `{active_source}`** | `_generated={prov.get('_generated')}` | "
                f"runtime=`{prov.get('runtime')}` | quant=`{prov.get('quantization')}` | "
                f"runs=`{len(active_payload.get('runs', []))}`"
            ),
            kind="success" if prov.get("_generated") is True else "danger",
        )
    mo.vstack([status_callout, upload_widget])
    return active_payload, active_source


@app.cell
def _(active_payload, mo):
    runs = active_payload.get("runs", []) if isinstance(active_payload, dict) else []

    baseline_rows = []
    stability_rows = []
    gate_rows = []

    for run in runs:
        base = run.get("baseline_comparison", {})
        stab = run.get("stability", {})
        prov = run.get("provenance", {})
        baseline_rows.append(
            {
                "scenario_id": run.get("scenario_id"),
                "decoder": run.get("decoder"),
                "target_gene": run.get("target_gene"),
                "pearson_r_vs_mean_delta": base.get("pearson_r_vs_mean_delta"),
                "l2_ratio_vs_mean_delta": base.get("l2_ratio_vs_mean_delta"),
                "sign_agreement_pct": base.get("sign_agreement_pct"),
                "residual_l2_norm": base.get("residual_l2_norm"),
                "stage2_numeric": base.get("stage2_numeric_available", True),
            }
        )
        stability_rows.append(
            {
                "scenario_id": run.get("scenario_id"),
                "runtime": prov.get("runtime"),
                "quantization": prov.get("quantization"),
                "temperature": prov.get("temperature"),
                "seeds": stab.get("seed_count"),
                "pairwise_jaccard_mean": stab.get("pairwise_jaccard_mean"),
                "syntactic_validity_pct": stab.get("mean_syntactic_validity_pct"),
                "mean_latency_ms": stab.get("mean_latency_ms"),
            }
        )
        for gate in run.get("gates", []):
            gate_rows.append(
                {
                    "scenario_id": run.get("scenario_id"),
                    "gate_id": gate.get("id"),
                    "category": gate.get("category"),
                    "status": gate.get("status"),
                    "measured": str(gate.get("measured")),
                    "remediation": gate.get("remediation", ""),
                }
            )

    view_a = mo.vstack(
        [
            mo.md("### View A: Mean-Shift Baseline vs. Residual Shifts"),
            mo.md(
                "Every CellGemma prediction is paired against `mean_delta_global.json` "
                "(`max(0, ctrl_expr + mean_delta_global)`). Inert or degraded prompts "
                "inflate `l2_ratio_vs_mean_delta` (~1.44x–2.07x in community audits) "
                "without valid biological gain."
            ),
            mo.ui.table(baseline_rows)
            if baseline_rows
            else mo.md("_Awaiting real GPU `cache/results_cache.json` runs._"),
        ]
    )

    view_b = mo.vstack(
        [
            mo.md("### View B: Stochastic Seed Stability (`temperature=0.7`) & Gate Results"),
            mo.md(
                "Published community reference points verified in `ARCHITECTURE.md`: "
                "`Q4_K_M` cuts disk footprint by 56.1% (`15.48 GB -> 6.80 GB`) with "
                "`-10.50 pp` accuracy loss; stock GGUF marks ~20K added genes as "
                "`NORMAL` instead of `USER_DEFINED`."
            ),
            mo.ui.table(stability_rows)
            if stability_rows
            else mo.md("_No multi-seed GPU runs loaded yet._"),
            mo.md("#### Recorded Contract & Decoder Gates"),
            mo.ui.table(gate_rows) if gate_rows else mo.md("_No gate records loaded yet._"),
        ]
    )

    scope_md = (
        "### View C: Limitations & Scope Card\n\n"
        "- **Top-1,000 `Source:` Truncation:** Verified on official "
        "`controls_sample.json` (`tahoe cell_idx=0`, 7,723 expressed genes): "
        "`NF1` ranks `#109` (inside window), whereas therapeutic target `EGFR` "
        "ranks `#2,062` (silently dropped; `#1,835` in `cellgemma-measured`).\n"
        "- **Non-Conversational Contract:** Requires verbatim preamble, exact "
        "5-section order, Gemma 4 `<turn|>` wrapper, `add_special_tokens=False` "
        "/ raw `/completion`, zero system prompts, and zero `<|think|>`.\n"
        "- **Stage 2 Decoder Scope:** v1.0 allows only `tahoe` and `k562` "
        "pseudobulk; blocks bulk RNA-seq transfer, truncated prefixes missing "
        "full up/down counts, and PLE quantization.\n"
        "- **FDA Jan 2026 CDS Boundary:** Strictly preclinical / research only. "
        "`safety_gate.py` actively blocks `.vcf`, `.fastq`, `.bam`, `.cram`, "
        "`.gvcf`, `.sam`, `.bcf`, PHI, and clinical/dosing text."
    )
    view_c = mo.vstack([mo.md(scope_md)])

    mo.ui.tabs(
        {
            "View A: Baseline vs Residual": view_a,
            "View B: Seed Stability & Gates": view_b,
            "View C: Limitations & Scope": view_c,
        }
    )
    return


if __name__ == "__main__":
    app.run()
