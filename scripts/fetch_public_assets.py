"""Reproducible downloader for public lightweight google/cellgemma-e4b assets."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cellgemma_gate.provenance import sha256_file
from cellgemma_gate.safety_gate import validate_input_path

REPO_ID: str = "google/cellgemma-e4b"

PUBLIC_ASSET_PATHS: tuple[str, ...] = (
    "tokenizer.json",
    "controls_sample.json",
    "kg_sentences.json",
    "decoders/tahoe/config.json",
    "decoders/tahoe/model.safetensors",
    "decoders/tahoe/mean_delta_global.json",
    "decoders/k562/config.json",
    "decoders/k562/model.safetensors",
    "decoders/k562/mean_delta_global.json",
)

DownloaderFn = Callable[[str, str, Path, str], None]


def _default_hf_downloader(repo_id: str, rel_path: str, dest: Path, revision: str) -> None:
    """Download one public file from Hugging Face into dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{rel_path}"
    headers = {"User-Agent": "cellgemma-gate/0.1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
        with tmp_dest.open("wb") as handle:
            while chunk := response.read(65536):
                handle.write(chunk)
        tmp_dest.replace(dest)


def fetch_public_assets(
    sandbox_root: str | Path,
    *,
    repo_id: str = REPO_ID,
    revision: str = "main",
    asset_paths: Sequence[str] = PUBLIC_ASSET_PATHS,
    downloader: DownloaderFn = _default_hf_downloader,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Fetch public CellGemma assets strictly inside sandbox_root and write manifest.json."""
    sandbox = Path(sandbox_root).resolve()
    sandbox.mkdir(parents=True, exist_ok=True)

    assets_meta: dict[str, dict[str, Any]] = {}
    for rel_path in asset_paths:
        dest = sandbox / rel_path
        decision = validate_input_path(dest, sandbox_root=sandbox)
        if not decision.allowed:
            raise ValueError(
                f"Asset destination blocked ({decision.reason_code}): {decision.message}"
            )

        if not (skip_existing and dest.exists()):
            downloader(repo_id, rel_path, dest, revision)

        assets_meta[rel_path] = {
            "sha256": sha256_file(dest),
            "bytes": dest.stat().st_size,
        }

    manifest: dict[str, Any] = {
        "repo_id": repo_id,
        "revision": revision,
        "fetched_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "assets": assets_meta,
    }
    manifest_path = sandbox / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for downloading official public sandbox_data assets."""
    parser = argparse.ArgumentParser(description="Fetch public google/cellgemma-e4b assets")
    parser.add_argument(
        "--sandbox-root",
        default=str(Path(__file__).resolve().parent.parent / "sandbox_data"),
    )
    parser.add_argument("--revision", default="main")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        manifest = fetch_public_assets(
            args.sandbox_root,
            revision=args.revision,
            skip_existing=args.skip_existing,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"Fetched {len(manifest['assets'])} public assets from "
        f"{manifest['repo_id']}@{manifest['revision']} into {args.sandbox_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
