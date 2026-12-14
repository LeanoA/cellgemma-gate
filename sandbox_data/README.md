# sandbox_data

Read-only runtime directory for public `google/cellgemma-e4b` assets only.

## Allowed Public Assets
Run from `cellgemma-gate/`:

```bash
uv run python scripts/fetch_public_assets.py
```

This fetches only lightweight public schema/decoder assets into `sandbox_data/` (no 15 GB model weights, no patient/clinical data):
- `tokenizer.json`
- `controls_sample.json`
- `kg_sentences.json`
- `decoders/tahoe/{config.json,model.safetensors,mean_delta_global.json}`
- `decoders/k562/{config.json,model.safetensors,mean_delta_global.json}`
